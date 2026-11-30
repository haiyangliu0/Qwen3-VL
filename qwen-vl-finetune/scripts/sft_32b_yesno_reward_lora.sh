#!/bin/bash
set -euo pipefail

# Qwen3-VL-32B LoRA fine-tuning for Yes/No video reward (32 frames @ 672x384).
# Defaults match the exact-count reward recipe (r=16, alpha=32, LM attn+mlp, lr=1e-4, batch=16, cosine).
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

MODEL=${MODEL:-"Qwen/Qwen3-VL-32B-Instruct"}
TRAIN_DATA=${TRAIN_DATA:?Set TRAIN_DATA to a qwen-vl-finetune JSON path or registered dataset name}
OUTPUT_DIR=${OUTPUT_DIR:?Set OUTPUT_DIR for the saved LoRA adapter}
RUN_NAME=${RUN_NAME:-"qwen3vl-32b-yesno-reward-lora"}
DEEPSPEED=${DEEPSPEED:-"./scripts/zero3.json"}

EPOCHS=${EPOCHS:-1.0}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-2}
SEED=${SEED:-0}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LORA_TARGETS=${LORA_TARGETS:-'regex:.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'}
REPORT_TO=${REPORT_TO:-"none"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

torchrun --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    qwenvl/train/train_qwen.py \
    --deepspeed "${DEEPSPEED}" \
    --model_name_or_path "${MODEL}" \
    --dataset_use "${TRAIN_DATA}" \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm True \
    --bf16 \
    --lora_enable True \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout "${LORA_DROPOUT}" \
    --lora_target_modules "${LORA_TARGETS}" \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs "${EPOCHS}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --max_pixels 50176 \
    --min_pixels 784 \
    --video_min_frames 32 \
    --video_max_frames 32 \
    --video_fps 6.5 \
    --video_max_pixels 8257536 \
    --video_min_pixels 200704 \
    --eval_strategy "no" \
    --save_strategy "no" \
    --learning_rate "${LR}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --lr_scheduler_type "cosine" \
    --seed "${SEED}" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name "${RUN_NAME}" \
    --report_to "${REPORT_TO}"
