"""Length-adaptive GAE with loss_mask-aware λ.

Extends standard PPO GAE with two improvements:
1. **loss_mask awareness**: loss_mask=0 tokens (observations/padding) are
   transparent — discount only applies across loss_mask=1 tokens, so obs
   tokens don't consume discount budget.
2. **Length-adaptive λ**: per-sample λ derived from effective length
   (number of loss_mask=1 tokens), so short and long trajectories have
   comparable gradient contribution.

Key formula (Length-Adaptive λ):
    λ = 1 - 1/(α × l)    where l = number of loss_mask=1 tokens
    Earliest token weight ≈ e^(-1/α) regardless of sequence length.

GAE with mask-aware adaptive λ:
    δ_t = r_t + γ × V(s_{t+1}) - V(s_t)     (γ fixed, only at loss_mask=1 tokens)
    A_t = δ_t + γλ × A_{t+1}                 (λ adaptive, only across loss_mask=1 tokens)
    return_t = A_t + V(s_t)

Discount modes:
    mode="fixed":    λ from --lambd (standard GAE, but still mask-aware)
    mode="adaptive": λ = 1 - 1/(α × l), per-sample from effective length

When mode="fixed" and γ=1.0, λ=0.95, degenerates to standard PPO GAE
(except for the mask-aware skipping of obs tokens).

Usage in yaml or command line:
    advantage_estimator: "gae_adaptive"
    gamma: 1.0               # fixed discount factor
    lambd: 0.95              # GAE lambda (only used when mode="fixed")
    gae_adaptive:
      mode: "adaptive"       # "fixed" or "adaptive"
      alpha: 1.0             # only used when mode="adaptive" (VAPO uses 0.05)
      min_length: 50         # below this, use λ=1.0 (uniform)
      chunked_threshold: 8192
      chunk_size: 128
"""

from __future__ import annotations

import torch

from miles.backends.training_utils.cp_utils import (
    all_gather_with_cp,
    slice_log_prob_with_cp,
)
from miles.backends.training_utils.loss_hub.math_utils import chunked_gae
from miles.backends.training_utils.parallel import get_parallel_state

# Adaptive λ is capped at ``1 - lambd_cap``; this is that ε, not the cap
# itself.  Override via ``gae_adaptive.lambd_cap``.  The default 1e-6 puts the
# cap at 0.999999, which for α=1.5 only binds past l = 666k active tokens —
# i.e. never in practice, so the adaptive formula is what actually runs.
_DEFAULT_LAMBD_CAP = 1e-6


def _compute_adaptive_lambd(
    effective_length: int,
    alpha: float,
    min_length: int,
    lambd_cap: float = _DEFAULT_LAMBD_CAP,
) -> float:
    """Compute per-sample λ from effective length using Length-Adaptive formula.

    λ = 1 - 1/(α × l)

    Properties:
        - earliest token weight ≈ e^(-1/α) regardless of sequence length
        - total weight sum ≈ α × l (proportional to length)
        - l < min_length → λ=1.0 (uniform, no decay)

    λ is upper-bounded by ``1 - lambd_cap``.  That bound binds once
    α × l > 1/lambd_cap, and while it binds the length-invariance above is
    LOST: λ is then a constant, so the earliest-token weight reverts to
    (1-lambd_cap)^l, which decays with l exactly like fixed-λ GAE.  Hence the
    1e-6 default — it pushes the bound out to l = 1/(α × 1e-6) active tokens,
    far beyond any real trajectory, so the adaptive formula governs.  float64
    is used throughout the scan, so a bound this close to 1 is numerically
    safe; note the ``min_length`` branch above already returns λ=1.0 exactly.
    """
    if effective_length < max(min_length, 2):
        return 1.0
    lam = 1.0 - 1.0 / (alpha * effective_length)
    return min(max(lam, 0.0), 1.0 - lambd_cap)


def _gae_loop(
    token_rewards: torch.Tensor,
    token_values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    lambd: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Python-loop backward GAE scan, skipping loss_mask=0 tokens.

    At loss_mask=1 tokens:
        δ_t = r_t + γ × V(next_active) - V(s_t)
        A_t = δ_t + γλ × A(next_active)
    At loss_mask=0 tokens:
        A_t = 0, return_t = 0
    """
    T = token_rewards.size(0)
    advantages = torch.zeros(T, dtype=torch.float64, device=token_rewards.device)
    returns = torch.zeros(T, dtype=torch.float64, device=token_rewards.device)

    last_gae = 0.0
    next_value = 0.0  # V(s_{T+1}) = 0

    for t in reversed(range(T)):
        if mask[t] > 0:
            delta = float(token_rewards[t]) + gamma * next_value - float(token_values[t])
            last_gae = delta + gamma * lambd * last_gae
            advantages[t] = last_gae
            returns[t] = last_gae + float(token_values[t])
            next_value = float(token_values[t])
        # mask=0: advantages[t] and returns[t] stay 0, next_value unchanged

    return advantages.to(token_rewards.dtype), returns.to(token_rewards.dtype)


def _gae_chunked(
    token_rewards: torch.Tensor,
    token_values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    lambd: float,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked parallel-scan GAE, skipping loss_mask=0 tokens.

    Compresses out loss_mask=0 positions, runs chunked_gae on the
    compressed sequence, then scatters back. Uses float64 internally.
    """
    active = mask.bool()
    n_active = active.sum().item()
    if n_active == 0:
        return torch.zeros_like(token_rewards), torch.zeros_like(token_rewards)

    L = int(n_active)

    compressed_rewards = token_rewards[active].unsqueeze(0).to(torch.float64)
    compressed_values = token_values[active].unsqueeze(0).to(torch.float64)

    adv, ret = chunked_gae(
        compressed_rewards,
        compressed_values,
        gamma=gamma,
        lambd=lambd,
        chunk_size=min(chunk_size, L),
    )

    advantages = torch.zeros_like(token_rewards)
    returns = torch.zeros_like(token_rewards)
    advantages[active] = adv.squeeze(0).to(token_rewards.dtype)
    returns[active] = ret.squeeze(0).to(token_rewards.dtype)
    return advantages, returns


_DEFAULT_CHUNKED_THRESHOLD = 8192
_DEFAULT_CHUNK_SIZE = 128


def get_gae_adaptive_advantages(
    rewards: list[float],
    kl: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    values: list[torch.Tensor],
    response_lengths: list[int],
    total_lengths: list[int],
    kl_coef: float = 0.0,
    gamma: float = 1.0,
    lambd: float = 0.95,
    mode: str = "fixed",
    alpha: float = 1.0,
    min_length: int = 50,
    chunked_threshold: int = _DEFAULT_CHUNKED_THRESHOLD,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    lambd_cap: float = _DEFAULT_LAMBD_CAP,
    qkv_format: str = "thd",
    max_seq_lens: list[int] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute GAE advantages with length-adaptive λ and loss_mask awareness.

    Args:
        rewards: Per-sample scalar rewards.
        kl: Per-token KL divergence tensors, one per sample.
        loss_masks: Per-sample loss masks (1 = model-generated token).
        values: Per-token value predictions from critic, one per sample.
        response_lengths: Length of each response.
        total_lengths: Total length of each sequence (prompt + response).
        kl_coef: Coefficient for per-token KL penalty in reward.
        gamma: Fixed discount factor for TD error δ_t = r_t + γV(s_{t+1}) - V(s_t).
        lambd: GAE λ (only used when mode="fixed").
        mode: "fixed" = use lambd as-is; "adaptive" = compute λ from length.
        alpha: Length-Adaptive α (only used when mode="adaptive").
               Controls bias-variance: 1.0 = earliest token ~37% weight,
               2.0 = ~61%, 0.5 = ~14%.
        min_length: Sequences with fewer loss_mask=1 tokens than this use
                    λ=1.0 (only used when mode="adaptive").
        chunked_threshold: Use chunked scan when active tokens >= this.
        chunk_size: Chunk size for parallel scan kernel.
        lambd_cap: ε in the λ bound ``λ <= 1 - lambd_cap`` (only used when
                   mode="adaptive"). Binds for α × l > 1/lambd_cap; while it
                   binds the length-invariance of the adaptive formula is lost.
                   See ``_compute_adaptive_lambd``.
        qkv_format: Sequence layout used to split tensors across CP ranks
                    ("thd" or "bshd").
        max_seq_lens: BSHD padded lengths per sample, or None for THD / CP=1.

    Returns:
        (advantages, returns) — both lists of tensors, one per sample.
    """
    try:
        cp_size = get_parallel_state().cp.size
    except (AssertionError, AttributeError):
        cp_size = 1

    B = len(rewards)
    if cp_size > 1 and qkv_format == "bshd":
        assert max_seq_lens is not None, "max_seq_lens is required for BSHD with CP"
        max_seq_lens_per_sample = max_seq_lens
    else:  # qkv_format == "thd" or cp_size == 1
        max_seq_lens_per_sample = [None] * B

    advantages_list = []
    returns_list = []

    for i in range(B):
        local_kl = kl[i]
        local_values = values[i]
        max_seq_len = max_seq_lens_per_sample[i]

        if cp_size > 1:
            full_kl = all_gather_with_cp(
                local_kl, total_lengths[i], response_lengths[i], qkv_format=qkv_format, max_seq_len=max_seq_len
            )
            full_values = all_gather_with_cp(
                local_values, total_lengths[i], response_lengths[i], qkv_format=qkv_format, max_seq_len=max_seq_len
            )
        else:
            full_kl = local_kl
            full_values = local_values

        full_mask = loss_masks[i]

        # Determine λ for this sample (γ is always fixed)
        effective_length = int(full_mask.sum().item())
        if mode == "adaptive":
            sample_lambd = _compute_adaptive_lambd(effective_length, alpha, min_length, lambd_cap)
        else:
            sample_lambd = lambd

        # Token-level rewards: -β × KL(t)
        token_rewards = -kl_coef * full_kl

        # Add outcome reward at the last loss_mask=1 token
        active_indices = full_mask.nonzero(as_tuple=True)[0]
        if active_indices.numel() > 0:
            last_idx = active_indices[-1]
            token_rewards[last_idx] += rewards[i]

        # Compute GAE with fixed γ and per-sample λ
        if effective_length >= chunked_threshold:
            adv, ret = _gae_chunked(token_rewards, full_values, full_mask, gamma, sample_lambd, chunk_size)
        else:
            adv, ret = _gae_loop(token_rewards, full_values, full_mask, gamma, sample_lambd)

        # Slice back for CP > 1
        if cp_size > 1:
            adv = slice_log_prob_with_cp(
                adv, total_lengths[i], response_lengths[i], qkv_format=qkv_format, max_token_len=max_seq_len
            )
            ret = slice_log_prob_with_cp(
                ret, total_lengths[i], response_lengths[i], qkv_format=qkv_format, max_token_len=max_seq_len
            )

        advantages_list.append(adv)
        returns_list.append(ret)

    return advantages_list, returns_list
