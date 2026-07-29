# Colocate-Critic PPO（共卡 PPO）

Colocate-Critic PPO 让 **Actor 和 Critic 共享同一组 GPU**，通过时分复用（time-sharing）交替训练，把 PPO 所需的 Critic GPU 额外开销降为零。本目录提供两个 8 卡单机启动脚本（sync / async）。

|              | 传统 PPO           | Colocate-Critic PPO          |
| ------------ | ------------------ | ---------------------------- |
| Critic GPU   | 独立 GPU 组        | 与 Actor 共享                |
| GPU 利用率   | Critic 大部分空闲  | 无额外 GPU 占用              |
| values 传输  | NCCL 通信          | Ray Object Store（CPU 张量） |
| 内存管理     | 各自独立           | torch_memory_saver 时分复用  |

---

## 1. 实现逻辑

### 1.1 时分复用（TMS sleep/wake_up）

Actor 与 Critic 交替占用 GPU，通过 `torch_memory_saver`（TMS）的 pause/resume 实现显存让渡：

```
critic wake_up → critic train → backup → critic sleep
→ actor wake_up → actor train → backup → actor sleep
→ update_weights → rollout → ...
```

- `sleep()`：TMS pause 释放显存（`MegatronTrainRayActor.sleep`）。**pause 前**若走 NCCL 权重同步路径，先 `disconnect_rollout_engines()` 拆掉到 rollout engine 的 NCCL 组（pause 后 communicator 的 GPU buffer 失效）。
- `wake_up()`：TMS resume 后**无条件从 CPU backup 恢复权重**——TMS resume 可能返回清零显存（LD_PRELOAD hook 模式实测），不恢复会导致 value head 静默丢失（症状：critic loss 恒 ~0，不 crash）。
- Critic 在 init 时即创建 `weights_backuper`（tag=`"critic"`）并立即 backup；每次训练后 sleep 前再 backup，保证训练进度不丢。

### 1.2 values 数据流（Ray Object Store 代替 NCCL）

- **sync 模式（train.py）**：用 Ray 依赖链保证时序——

  ```python
  value_refs = critic_model.submit_train(rollout_id, data_ref)          # 不 await，拿 ObjectRefs
  actor_refs = actor_model.submit_train(rollout_id, data_ref,
                                        external_data=value_refs)       # refs 作为 actor 参数
  ```

  Ray 自动解析依赖：**critic worker 完整跑完（含末尾 sleep）后 actor task 才启动（才会 wake_up）**，天然避免两个模型同时占卡导致 OOM。
- **async 模式（train_async.py）**：顺序 `await critic.train()`（返回 per-worker values）→ `await actor.train(external_data=values)`。
- critic 的 `train_critic()` 在 PP last stage 返回 `{"values": tensors_to_cpu(...)}`；actor 的 `train_actor()` 收到后 `tensors_to_gpu()` 写回 `rollout_data["values"]`，跳过 `sync_actor_critic_data` 的 NCCL 路径。DP 布局两侧一致，worker i ↔ worker i 一一配对。

### 1.3 权重更新

- **sync（`--colocate`，UpdateWeightFromTensor）**：数据源是 **CPU backup**，actor 睡着也能更新（这也是 `_enable_weight_backup` 必须包含 `colocate_critic` 的原因）。
- **async（UpdateWeightFromDistributed）**：数据源是 GPU 参数。actor 训后已自动 sleep，因此 `update_weights` 内部按 `_need_reconnect_rollout_engines` 做 **wake_up → 重连 NCCL → broadcast → sleep** 一个完整往返。

### 1.4 Critic-only warmup（`--num-critic-only-steps N`）

前 N 个 rollout 只训 critic（actor 权重不变），让 value function 先收敛：

- 跳过 actor 训练、actor save、eval（结果必然与上次相同）；
- 权重同步：async 直接跳过；sync 在 `--offload-rollout` 时仍执行完整 `onload → update_weights → onload_kv` 序列——**必须如此**，反复裸 onload/offload 而不做 update_weights 会破坏 CUDA graph 状态。

### 1.5 涉及文件

| 文件 | 职责 |
| --- | --- |
| `train.py` / `train_async.py` | colocate 编排 + critic-only guards |
| `miles/ray/actor_group.py` | `submit_train()` / `external_data` 透传 |
| `miles/ray/placement_group.py` | critic 复用 actor 的 placement group；跳过 actor↔critic NCCL connect |
| `miles/backends/megatron_utils/actor.py` | 核心：sleep/wake、backup/restore、train/train_critic/train_actor、save/update_weights |
| `miles/backends/megatron_utils/update_weight/.../broadcast.py` | `disconnect_rollout_engines()` |
| `miles/backends/training_utils/data.py` | `tensors_to_cpu` / `tensors_to_gpu` |

---

## 2. 两种模式与启动脚本

### sync：`run_qwen35_4b_ppo_colocate_sync_8gpu.sh`

8 卡全共享（Actor + Critic + Rollout Engine 时分复用），完全同步：

```
rollout → critic train → actor train → weight update(IPC/CPU backup) → rollout → ...
```

关键参数：`--colocate --colocate-critic --offload`（colocate-critic 会强制 `--offload-train`）。

### async：`run_qwen35_4b_ppo_colocate_critic_async_8gpu.sh`

4 卡 Actor/Critic 共卡 + 4 卡独立 Rollout（持续生成，rollout N+1 与 train N 重叠）：

```
[Rollout GPUs] 持续生成
[Actor GPUs]   critic train → actor train → NCCL weight update → ...
```

关键参数：`--colocate-critic --offload-train --rollout-num-gpus 4`（不加 `--colocate`）。

### 使用

```bash
export TRAIN_FILE=/path/to/dapo-math-17k.jsonl
export EVAL_CONFIG=/path/to/eval.yaml
export EVAL_FILE=/path/to/eval_data_dir
export HF_PATH=/path/to/Qwen3.5-4B-Base            # HF checkpoint（tokenizer/config）
export MEGATRON_PATH=/path/to/Qwen3.5-4B-torch-dist # torch-dist checkpoint
# 可选：WANDB_KEY / WANDB_PROJECT / WANDB_TEAM、EXP_NAME、CKPTS_DIR、NUM_ROLLOUT 等

bash scripts/colocate_ppo/run_qwen35_4b_ppo_colocate_sync_8gpu.sh
```

---

## 3. 配置说明

### 3.1 Colocate-Critic

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--colocate-critic` | off | 开启共卡。要求 `--advantage-estimator ppo/gae_adaptive`；强制 critic GPU 数=actor、`--offload-train` |
| `--num-critic-only-steps` | 0 | critic-only warmup 步数（见 §1.4） |
| `--num-critic-epochs` | 1 | 每个 rollout critic 训 K 个 epoch（K>1 加速 value 收敛） |
| `--critic-lr` | =`--lr` | critic 学习率 |
| `--critic-lambd` | 1.0 | critic value target 的 GAE λ（1.0=Monte Carlo returns，actor 可用 0.95 低方差） |

> 注意：`--global-batch-size` 建议显式设为 `rollout_batch_size × n_samples_per_prompt`（脚本已设 128）。不设会落到 megatron 默认值，每个 rollout 变成多次 optimizer step。

### 3.2 Value loss（MSE / Classification）

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--value-loss-type` | `mse` | `mse`：PPO 裁剪 MSE；`classification`：C51 式分类分布（value head 输出 num_bins 维 logits，标量值=softmax 期望） |
| `--value-num-bins` | 2 | 分类支撑 bin 数（建议 ≥21 配合 hl_gauss） |
| `--value-reward-range` | `0.0 1.0` | 支撑区间 [low, high] |
| `--value-target-type` | `two_hot` | 目标分布投影：`two_hot`（线性插值 2 bin）或 `hl_gauss`（高斯 CDF 平滑，Farebrother et al. ICML 2024，推荐） |
| `--hl-gauss-sigma-ratio` | 0.75 | HL-Gauss 的 σ/bin 宽比 |

⚠️ classification 的 value head 输出维度不同（num_bins vs 1），**critic checkpoint 与 MSE 互不兼容**。

classification 额外上报 `value_accuracy` / `value_entropy` / `value_confidence` 指标。

### 3.3 Explained Variance（loss-mask aware）

自动上报 `train/critic-value_explained_variance`：`EV = 1 − Var(return − value) / Var(return)`。

- **只统计 loss_mask=1 的 token**：多轮 agent 轨迹中 obs/tool token 的 return=0 但 value 非零，不剔除会同时污染分子分母；
- 通过充分统计量（n、Σx、Σx²）走标准 loss 聚合管线，跨 microbatch / DP / CP 数学正确（不是局部 `.var()` 求平均）。

解读：初始为深负（value 随机初始化），健康训练应单调爬向 0~正值；若恒等于 0 且 value_loss ~0.002，说明 value head 被 TMS 清零（backup/restore 链路故障）。

### 3.4 Adaptive GAE（`--advantage-estimator gae_adaptive`）

长度自适应 λ + **loss-mask 感知**的 GAE（实现：`miles/backends/training_utils/loss_hub/gae_adaptive.py`）：

1. **skip-loss-mask**：loss_mask=0 的 token（observation/padding）对折扣“透明”——δ 只在 loss_mask=1 的 token 上计算，λ 折扣只跨有效 token 传播，obs 段不稀释 advantage；
2. **长度自适应 λ**（VAPO 式）：`λ = 1 − 1/(α × l)`，l 为有效 token 数——最早 token 的权重 ≈ e^(−1/α)，与序列长度无关，长短轨迹梯度贡献可比；
3. critic 的 value target 用 `--critic-lambd`（设定后 λ 强制 fixed 模式），actor 用自适应 λ。

配置走 `--custom-config-path` 的 yaml：

```yaml
gae_adaptive:
  mode: "adaptive"     # "fixed"（用 --lambd）或 "adaptive"
  alpha: 1.5           # 偏差-方差权衡（VAPO 论文用 0.05）
  min_length: 50       # 低于此长度用 λ=1.0
  chunked_threshold: 8192
  chunk_size: 128
```

> ⚠️ yaml 中的 key 会**无条件覆盖**同名 CLI 参数，复制 yaml 时注意清理不适用的 key。

`mode: fixed` + γ=1、λ=0.95 时退化为标准 PPO GAE（仍保留 mask 跳过）。

### 3.5 其他

- `--observe-training-entropy`：`entropy_coef=0` 时也计算并上报 entropy 指标（detach，无梯度贡献）。当前官方仓库已内置此参数（原 fork 里名为 `--observe-entropy`，迁移时统一改用官方名）。

---

## 4. 验证记录

Qwen3.5-4B-Base + MATH（dapo-math-17k），8×GPU，`gbs=128`、`warmup=10`、`critic_lr=5e-6`、MSE value loss：

| 模式 | 布局 | 结果 |
| --- | --- | --- |
| sync | 8 卡全共享 | critic value_loss 7.9→1.8，EV −48→−16，eval aime24=0.44，无 OOM/crash |
| async | 4 actor/critic + 4 rollout | critic value_loss 2.2→0.54，EV −11→−1.1，NCCL 权重更新（wake→重连→broadcast→sleep）多轮正常 |

超参未调优，仅验证功能正确性。

## 5. 常见问题

- **critic loss 恒 ~0 / EV 恒 0**：value head 被 TMS pause 清零。确认 wake_up 的 restore 与 critic init 的 backup 生效（本实现已内置修复）。
- **normalize_advantages + 多 microbatch 报 "backward through the graph a second time"**：returns/advantages 未 detach（本实现已在 train_critic 与 whiten 后 detach）。
- **critic-only 步后 generate 挂死（sync + offload_rollout）**：engines offload 后必须走完整 `onload → update_weights → onload_kv`，不能只 onload（本实现已处理）。
- **每个 rollout 出现几十次 optimizer step**：没设 `--global-batch-size`，见 §3.1。
