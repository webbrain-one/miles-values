#!/bin/bash
#
# 8-GPU single-node: Qwen3.5-4B MATH RL with PPO colocate-critic (共卡), async mode
#
# Layout: 4 actor GPUs (TP=2, CP=1, 2 DP) — critic co-located on actor GPUs
#         4 rollout GPUs (dedicated, always online)
#
# Key differences vs the sync version (run_qwen35_4b_ppo_colocate_8gpu.sh):
#   * Uses train_async.py (async: rollout N+1 overlaps train N)
#   * No --colocate (rollout on dedicated GPUs, not time-shared)
#   * --colocate-critic only (actor+critic share GPUs, rollout separate)
#   * --rollout-num-gpus 4 for dedicated rollout engines

set -e

MILES_ROOT=${MILES_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}

# 4 actor GPUs (critic co-located) + 4 rollout GPUs
export ACTOR_NUM_GPUS_PER_NODE=4
export ROLLOUT_NUM_GPUS=4
export NODE_NUM=1
export ACTOR_NODE_NUM=1
export RANK=0

cd ${MILES_ROOT}

export SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=0

# ===== Data / Model (override via env) =====
export TRAIN_FILE=${TRAIN_FILE:?set TRAIN_FILE (e.g. dapo-math-17k.jsonl)}
export EVAL_CONFIG=${EVAL_CONFIG:?set EVAL_CONFIG yaml}
export EVAL_FILE=${EVAL_FILE:?set EVAL_FILE dir}

export HF_PATH=${HF_PATH:?set HF_PATH (Qwen3.5-4B-Base HF checkpoint)}
export MEGATRON_PATH=${MEGATRON_PATH:?set MEGATRON_PATH (torch-dist checkpoint)}
export MODEL_CONFIG=${MODEL_CONFIG:-${MILES_ROOT}/scripts/models/qwen3.5-4B.sh}

export ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-4096}

# ===== wandb (optional; export WANDB_KEY to enable) / ckpt =====
export EXP_NAME=${EXP_NAME:-qwen35_4b_ppo_colocate_critic_async_8gpu}
export CKPTS_DIR=${CKPTS_DIR:-./ckpts/${EXP_NAME}}
export SAVED_PATH=${EXP_NAME}

# ===== Training Config =====
ROLLOUT_BATCH_SIZE=16
N_SAMPLES_PER_PROMPT=8
GLOBAL_BATCH_SIZE=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))

NUM_ROLLOUT=${NUM_ROLLOUT:-1000}
SAVE_INTERVAL=${SAVE_INTERVAL:-100}
EVAL_INTERVAL=${EVAL_INTERVAL:-10}

# Parallelism: 4 actor GPU, TP=2, CP=1 → 2 DP
TP=2
CP=1
MAX_TOKENS_PER_GPU=32768

# PPO critic config
CRITIC_LR=${CRITIC_LR:-5e-6}
NUM_CRITIC_ONLY_STEPS=${NUM_CRITIC_ONLY_STEPS:-10}
VALUE_CLIP=${VALUE_CLIP:-0.2}
GAMMA=${GAMMA:-1.0}
LAMBD=${LAMBD:-0.95}
NUM_CRITIC_EPOCHS=${NUM_CRITIC_EPOCHS:-1}

mkdir -p ${CKPTS_DIR}

# ===== Single-node: get IP, start Ray, launch training =====
export MASTER_ADDR=$(hostname -I | awk '{print $1}')
export DEFAULT_IP_ADDR=${MASTER_ADDR}

echo "Single-node 8-GPU PPO colocate-critic async: MASTER_ADDR=${MASTER_ADDR}"
echo "Layout: 4 actor GPUs (critic co-located) + 4 rollout GPUs"

# ===== Cleanup =====
pkill -9 sglang 2>/dev/null || true
sleep 2
ray stop --force 2>/dev/null || true
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true
sleep 2

set -ex

# ===== Load model config =====
source "${MODEL_CONFIG}"

NVLINK_COUNT=$(nvidia-smi | grep -o "NVLink" | wc -l)
HAS_NVLINK=$( [ "$NVLINK_COUNT" -gt 0 ] && echo 1 || echo 0 )
echo "HAS_NVLINK: $HAS_NVLINK"

FINAL_SAVED_PATH=ppo-async-${SAVED_PATH}

# ===== Optional wandb =====
WANDB_ARGS=()
if [ -n "${WANDB_KEY:-}" ]; then
    WANDB_ARGS=(
        --use-wandb
        --wandb-project "${WANDB_PROJECT:-miles_rl_math}"
        --wandb-group "${WANDB_GROUP:-${EXP_NAME}}"
        --wandb-key "${WANDB_KEY}"
        ${WANDB_TEAM:+--wandb-team "${WANDB_TEAM}"}
        --wandb-dir "${CKPTS_DIR}/${FINAL_SAVED_PATH}"
    )
fi

# ===== Start Ray =====
ray start --head --port=6379 --node-ip-address=$MASTER_ADDR --num-gpus=8 \
    --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
sleep 5
ray status

RUNTIME_ENV_JSON="{
    \"env_vars\": {
        \"PYTHONPATH\": \"/root/Megatron-LM/:${MILES_ROOT}/\",
        \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
        \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
        \"EVAL_FILE\": \"${EVAL_FILE:-}\"
    }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node ${ACTOR_NUM_GPUS_PER_NODE} \
   --rollout-num-gpus ${ROLLOUT_NUM_GPUS} \
   \
   "${MODEL_ARGS[@]}" \
   \
   --hf-checkpoint ${HF_PATH} \
   --ref-load ${MEGATRON_PATH} \
   --load ${CKPTS_DIR}/${FINAL_SAVED_PATH} \
   --save ${CKPTS_DIR}/${FINAL_SAVED_PATH} \
   --critic-load ${MEGATRON_PATH} \
   --critic-save ${CKPTS_DIR}/${FINAL_SAVED_PATH}_critic \
   --save-interval ${SAVE_INTERVAL} \
   --no-save-optim \
   --no-load-optim \
   --no-load-rng \
   \
   --prompt-data ${TRAIN_FILE} \
   --input-key prompt \
   --label-key label \
   --apply-chat-template \
   --rollout-shuffle \
   --rm-type deepscaler \
   --num-rollout ${NUM_ROLLOUT} \
   --rollout-batch-size ${ROLLOUT_BATCH_SIZE} \
   --n-samples-per-prompt ${N_SAMPLES_PER_PROMPT} \
   --global-batch-size ${GLOBAL_BATCH_SIZE} \
   --over-sampling-batch-size $((ROLLOUT_BATCH_SIZE * 2)) \
   --rollout-max-response-len ${ROLLOUT_MAX_RESPONSE_LEN} \
   --rollout-temperature 1.0 \
   --rollout-top-k -1 \
   --rollout-top-p 1.0 \
   --balance-data \
   \
   --advantage-estimator ppo \
   --colocate-critic \
   --num-critic-only-steps ${NUM_CRITIC_ONLY_STEPS} \
   --num-critic-epochs ${NUM_CRITIC_EPOCHS} \
   --value-clip ${VALUE_CLIP} \
   --gamma ${GAMMA} \
   --lambd ${LAMBD} \
   --eps-clip 0.2 \
   --eps-clip-high 0.28 \
   --use-kl-loss \
   --kl-loss-coef 0.00 \
   --kl-loss-type low_var_kl \
   --entropy-coef 0.00 \
   \
   --offload-train \
   \
   --optimizer adam \
   --lr 1e-6 \
   --critic-lr ${CRITIC_LR} \
   --lr-decay-style constant \
   --weight-decay 0.01 \
   --adam-beta1 0.9 \
   --adam-beta2 0.98 \
   --no-check-for-nan-in-loss-and-grad \
   --optimizer-cpu-offload \
   --overlap-cpu-optimizer-d2h-h2d \
   --use-precision-aware-optimizer \
   \
   --tensor-model-parallel-size ${TP} \
   --sequence-parallel \
   --pipeline-model-parallel-size 1 \
   --context-parallel-size ${CP} \
   --expert-model-parallel-size 1 \
   --expert-tensor-parallel-size 1 \
   --recompute-granularity full \
   --recompute-method uniform \
   --recompute-num-layers 1 \
   --use-dynamic-batch-size \
   --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU} \
   \
   --eval-interval ${EVAL_INTERVAL} \
   --eval-config ${EVAL_CONFIG} \
   --log-passrate \
   --skip-eval-before-train \
   \
   --rollout-num-gpus-per-engine 1 \
   --sglang-mem-fraction-static 0.80 \
   --sglang-chunked-prefill-size 4096 \
   --sglang-cuda-graph-bs 1 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 64 80 96 128 \
   --sglang-cuda-graph-max-bs 128 \
   --sglang-enable-metrics \
   --sglang-attention-backend fa3 \
   --sglang-server-concurrency 512 \
   \
   --attention-dropout 0.0 \
   --hidden-dropout 0.0 \
   --accumulate-allreduce-grads-in-fp32 \
   --attention-softmax-in-fp32 \
   --attention-backend flash \
   \
   "${WANDB_ARGS[@]}"
