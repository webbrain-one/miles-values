# Colocate-Critic PPO

Colocate-Critic PPO lets the **actor and the critic share the same set of GPUs**, training
them alternately by time-sharing, which reduces the extra GPU cost of a PPO critic to zero.
This directory ships two single-node 8-GPU launch scripts (sync / async).

|                  | Conventional PPO             | Colocate-Critic PPO                  |
| ---------------- | ---------------------------- | ------------------------------------ |
| Critic GPUs      | A separate GPU group         | Shared with the actor                |
| GPU utilization  | Critic mostly idle           | No additional GPUs occupied          |
| `values` transfer| NCCL collective              | Ray object store (CPU tensors)       |
| Memory handling  | Independent per model        | Time-shared via `torch_memory_saver` |

---

## 1. How it works

### 1.1 Time-sharing (TMS sleep/wake_up)

The actor and the critic take turns owning the GPUs; memory is handed over through
`torch_memory_saver` (TMS) pause/resume:

```
critic wake_up → critic train → backup → critic sleep
→ actor wake_up → actor train → backup → actor sleep
→ update_weights → rollout → ...
```

- `sleep()`: TMS pause releases the GPU memory (`MegatronTrainRayActor.sleep`). **Before the
  pause**, when weights are synced over NCCL, `disconnect_rollout_engines()` first tears down
  the process group to the rollout engines — after a pause the communicator's GPU-side buffers
  are no longer valid.
- `wake_up()`: after TMS resume, weights are **restored unconditionally from the CPU backup**.
  TMS resume can hand back zeroed GPU memory (observed with the LD_PRELOAD hook mode); without
  the restore the value head is silently lost (symptom: critic loss pinned near 0, no crash).
- The critic creates its `weights_backuper` (tag `"critic"`) during init and backs up
  immediately; it backs up again after every training step before going to sleep, so training
  progress is never lost.

### 1.2 The `values` data path (Ray object store instead of NCCL)

- **sync mode (`train.py`)** relies on a Ray dependency chain for ordering:

  ```python
  value_refs = critic_model.submit_train(rollout_id, data_ref)          # not awaited; ObjectRefs
  actor_refs = actor_model.submit_train(rollout_id, data_ref,
                                        external_data=value_refs)       # refs passed to the actor
  ```

  Ray resolves the dependency automatically: **the actor task only starts (and therefore only
  wakes up) after the critic worker has fully finished, including its trailing `sleep()`**,
  which inherently prevents both models from being resident on the same GPU and OOM-ing.
- **async mode (`train_async.py`)** runs them in sequence: `await critic.train()` (returns
  per-worker values) → `await actor.train(external_data=values)`.
- On the PP last stage the critic's `train_critic()` returns `{"values": tensors_to_cpu(...)}`;
  the actor's `train_actor()` receives it, calls `tensors_to_gpu()` and writes it back into
  `rollout_data["values"]`, bypassing the NCCL path in `sync_actor_critic_data`. Both sides
  share the same DP layout, so worker *i* pairs with worker *i*.

### 1.3 Weight updates

- **sync (`--colocate`, `UpdateWeightFromTensor`)**: the source is the **CPU backup**, so the
  update works even while the actor is asleep. This is why `_enable_weight_backup` must also
  cover `colocate_critic`.
- **async (`UpdateWeightFromDistributed`)**: the source is the live GPU parameters. The actor
  has already auto-slept after training, so — gated on `_need_reconnect_rollout_engines` —
  `update_weights` performs a full round trip: **wake_up → reconnect NCCL → broadcast → sleep**.

### 1.4 Critic-only warmup (`--num-critic-only-steps N`)

For the first N rollouts only the critic is trained (actor weights stay frozen) so the value
function can converge first:

- actor training, actor checkpoint saving and eval are skipped (results would be identical to
  the previous step);
- weight sync: async skips it entirely; sync still runs the full
  `onload → update_weights → onload_kv` sequence when `--offload-rollout` is set. **This is
  required** — repeatedly onloading/offloading the engines without an intervening
  `update_weights` corrupts the CUDA graph state.

### 1.5 Files involved

| File | Responsibility |
| --- | --- |
| `train.py` / `train_async.py` | Colocate orchestration + critic-only guards |
| `miles/ray/actor_group.py` | `submit_train()` / `external_data` plumbing |
| `miles/ray/placement_group.py` | Critic reuses the actor placement group; skips the actor↔critic NCCL connect |
| `miles/backends/megatron_utils/actor.py` | Core: sleep/wake, backup/restore, train/train_critic/train_actor, save/update_weights |
| `miles/backends/megatron_utils/update_weight/.../broadcast.py` | `disconnect_rollout_engines()` |
| `miles/backends/training_utils/data.py` | `tensors_to_cpu` / `tensors_to_gpu` |

---

## 2. The two modes and their launch scripts

### sync: `run_qwen35_4b_ppo_colocate_sync_8gpu.sh`

All 8 GPUs shared (actor + critic + rollout engines all time-shared), fully synchronous:

```
rollout → critic train → actor train → weight update (IPC / CPU backup) → rollout → ...
```

Key flags: `--colocate --colocate-critic --offload` (`--colocate-critic` forces
`--offload-train`).

### async: `run_qwen35_4b_ppo_colocate_critic_async_8gpu.sh`

4 GPUs for a colocated actor/critic pair + 4 dedicated rollout GPUs (always generating, so
rollout N+1 overlaps train N):

```
[Rollout GPUs] generating continuously
[Actor GPUs]   critic train → actor train → NCCL weight update → ...
```

Key flags: `--colocate-critic --offload-train --rollout-num-gpus 4` (no `--colocate`).

### Usage

```bash
export TRAIN_FILE=/path/to/dapo-math-17k.jsonl
export EVAL_CONFIG=/path/to/eval.yaml
export EVAL_FILE=/path/to/eval_data_dir
export HF_PATH=/path/to/Qwen3.5-4B-Base             # HF checkpoint (tokenizer/config)
export MEGATRON_PATH=/path/to/Qwen3.5-4B-torch-dist # torch-dist checkpoint
# Optional: WANDB_KEY / WANDB_PROJECT / WANDB_TEAM, EXP_NAME, CKPTS_DIR, NUM_ROLLOUT, ...

bash scripts/colocate_ppo/run_qwen35_4b_ppo_colocate_sync_8gpu.sh
```

---

## 3. Configuration

### 3.1 Colocate-Critic

| Flag | Default | Description |
| --- | --- | --- |
| `--colocate-critic` | off | Enable colocation. Requires `--advantage-estimator ppo` or `gae_adaptive`; forces the critic GPU count to match the actor and turns on `--offload-train` |
| `--num-critic-only-steps` | 0 | Critic-only warmup steps (see §1.4) |
| `--num-critic-epochs` | 1 | Train the critic for K epochs per rollout (K>1 speeds up value convergence) |
| `--critic-lr` | =`--lr` | Critic learning rate |
| `--critic-lambd` | 1.0 | GAE λ used for the critic's value targets (1.0 = Monte Carlo returns, while the actor can use 0.95 for lower variance) |

> Note: set `--global-batch-size` explicitly to `rollout_batch_size × n_samples_per_prompt`
> (the scripts use 128). Leaving it unset falls back to the Megatron default and turns each
> rollout into many optimizer steps.

### 3.2 Value loss (MSE / classification)

| Flag | Default | Description |
| --- | --- | --- |
| `--value-loss-type` | `mse` | `mse`: PPO-clipped MSE. `classification`: C51-style categorical distribution (the value head emits `num_bins` logits; the scalar value is the softmax expectation) |
| `--value-num-bins` | 2 | Number of categorical support bins (≥21 recommended together with `hl_gauss`) |
| `--value-reward-range` | `0.0 1.0` | Support interval `[low, high]` |
| `--value-target-type` | `two_hot` | Target projection: `two_hot` (linear interpolation onto 2 bins) or `hl_gauss` (Gaussian-CDF smoothing, Farebrother et al., ICML 2024 — recommended) |
| `--hl-gauss-sigma-ratio` | 0.75 | HL-Gauss σ / bin-width ratio |

⚠️ The classification value head has a different output dimension (`num_bins` vs `1`), so
**critic checkpoints are not interchangeable with MSE ones**.

Classification additionally reports `value_accuracy` / `value_entropy` / `value_confidence`.

### 3.3 Explained variance (loss-mask aware)

`train/critic-value_explained_variance` is reported automatically:
`EV = 1 − Var(return − value) / Var(return)`.

- **Only `loss_mask=1` tokens are counted.** In multi-turn agent trajectories the obs/tool
  tokens have `return=0` but a non-zero predicted value; leaving them in pollutes both the
  numerator and the denominator.
- It is computed from sufficient statistics (n, Σx, Σx²) pushed through the standard loss
  aggregation pipeline, so it is mathematically correct across micro-batches / DP / CP — as
  opposed to averaging a local `.var()`.

Reading it: strongly negative at the start (the value head is randomly initialized); a healthy
run climbs monotonically towards 0 and beyond. If it is pinned at exactly 0 while
`value_loss ≈ 0.002`, the value head was zeroed by TMS (a broken backup/restore path).

### 3.4 Adaptive GAE (`--advantage-estimator gae_adaptive`)

Length-adaptive λ plus **loss-mask-aware** GAE (implementation:
`miles/backends/training_utils/loss_hub/gae_adaptive.py`):

1. **skip-loss-mask**: `loss_mask=0` tokens (observations/padding) are transparent to the
   discount — δ is only computed at `loss_mask=1` tokens and the λ discount only propagates
   across valid tokens, so observation spans do not dilute the advantage.
2. **Length-adaptive λ** (VAPO style): `λ = 1 − 1/(α × l)` where `l` is the number of valid
   tokens. The earliest token keeps a weight of ≈ e^(−1/α) independently of sequence length, so
   short and long trajectories contribute comparable gradients.
3. The critic's value targets use `--critic-lambd` (setting it forces λ into fixed mode) while
   the actor uses the adaptive λ.

Configured through the `--custom-config-path` YAML:

```yaml
gae_adaptive:
  mode: "adaptive"     # "fixed" (use --lambd) or "adaptive"
  alpha: 1.5           # bias/variance trade-off (the VAPO paper uses 0.05)
  min_length: 50       # shorter sequences use λ=1.0
  chunked_threshold: 8192
  chunk_size: 128
```

> ⚠️ Keys in that YAML **unconditionally override** the CLI flags of the same name, so prune
> inapplicable keys when copying a config.

With `mode: fixed`, γ=1 and λ=0.95 this degenerates to standard PPO GAE (while still skipping
masked tokens).

Note on `alpha`: the effective credit horizon is `α × l`. For long chain-of-thought responses
(e.g. `l ≈ 10k` tokens) `α=1.5` puts the horizon beyond the sequence itself, i.e. λ ≈ 1 and
essentially Monte-Carlo (maximum-variance) credit assignment. Lower α (the paper's 0.05 gives a
horizon of ~5% of the length) if you want a lower-variance estimator.

### 3.5 Misc

- `--observe-training-entropy`: compute and report the entropy metric even when
  `entropy_coef=0` (detached, contributes no gradient).

---

## 4. Validation

### 4.1 Equivalence across the three topologies

Qwen3.5-4B-Base + DAPO-Math-17K, 8×GPU, `gbs=128`, `warmup=20`, `critic_lr=5e-6`,
classification value loss with HL-Gauss (`num_bins=51`, `sigma_ratio=0.75`), `gae_adaptive`
(`mode=adaptive`, `α=1.5`):

| Run | Topology | Weight-sync path |
| --- | --- | --- |
| `async_separated` | 2 actor + 2 critic + 4 rollout (baseline) | NCCL broadcast, no colocation |
| `colocate_critic_async` | 4 colocated actor/critic + 4 rollout | NCCL broadcast with wake → reconnect → broadcast → sleep |
| `colocate_all_sync` | all 8 GPUs shared | CUDA IPC / CPU backup |

![Three-topology comparison](validation_three_topologies.png)

The three runs track each other closely, which is the point of the experiment — colocation
changes *where* the models live, not the optimization:

| Metric | Behaviour (all three runs) |
| --- | --- |
| `critic-value_loss` | 8.0 → ≈1.3, curves essentially on top of each other |
| `critic-value_explained_variance` | −0.2 → +0.2, settling around 0.15 |
| `critic-grad_norm` | ≈105 → ≈20 |
| `train_rollout_logprob_abs_diff` | flat at 0.009–0.010 (dominated by the train/inference kernel-implementation floor, unaffected by topology) |
| `eval/aime24` | 0.49 → ≈0.71 (separated), ≈0.68 (colocated) |
| `eval/aime25` | ≈0.45 → ≈0.68 (separated), ≈0.60–0.63 (colocated) |

Both weight-sync paths (`reconnect` and CPU-backup/IPC) are therefore exercised end to end.

### 4.2 Earlier runs with the MSE value loss

Qwen3.5-4B-Base + MATH (dapo-math-17k), 8×GPU, `gbs=128`, `warmup=10`, `critic_lr=5e-6`, MSE
value loss:

| Mode | Layout | Result |
| --- | --- | --- |
| sync | all 8 GPUs shared | critic value_loss 7.9→1.8, EV −48→−16, eval aime24=0.44, no OOM/crash |
| async | 4 actor/critic + 4 rollout | critic value_loss 2.2→0.54, EV −11→−1.1, NCCL weight updates (wake → reconnect → broadcast → sleep) stable over many steps |

Hyper-parameters were not tuned; these runs only validate functional correctness.

## 5. Troubleshooting

- **Critic loss pinned near 0 / EV pinned at 0**: the value head was zeroed by a TMS pause.
  Verify that the restore in `wake_up` and the backup during critic init are both in effect
  (this implementation already contains the fix).
- **`normalize_advantages` + multiple micro-batches raises "backward through the graph a second
  time"**: returns/advantages were not detached (this implementation detaches in `train_critic`
  and after whitening).
- **`generate` hangs after critic-only steps (sync + `offload_rollout`)**: once the engines are
  offloaded they must go through the full `onload → update_weights → onload_kv` sequence, not a
  bare onload (handled here).
- **Dozens of optimizer steps per rollout**: `--global-batch-size` was not set — see §3.1.
