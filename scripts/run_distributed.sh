#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# 分布式训练启动脚本
# 用法: bash scripts/run_distributed.sh [NUM_GPUS] [CONFIG]
# ═══════════════════════════════════════════════════════════════
set -e

NUM_GPUS=${1:-4}
CONFIG=${2:-configs/llama3_8b_lora.yaml}

export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "=========================================="
echo "  Launching Distributed Training"
echo "  GPUs: $NUM_GPUS"
echo "  Config: $CONFIG"
echo "=========================================="

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    -m src.train.run \
    --config $CONFIG

echo "Training completed!"
