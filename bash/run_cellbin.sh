#!/bin/bash

export OPENBLAS_NUM_THREADS=4  
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
export WANDB_START_METHOD=thread
export USE_MULTIGPU=true
export WANDB_PROJECT="DMTNML_HUADA_cellbin"


git pull

# 配置GPU设置
NUM_GPUS=${2:-8}        # 可用GPU数量 (默认8个)
RUNS_PER_GPU=${1:-5}    # 每个GPU运行的实验数量 (默认5个)
TOTAL_RUNS=$((NUM_GPUS * RUNS_PER_GPU))  # 总实验数量

echo "📊 sweep configuration:"
echo "   - available GPUs: $NUM_GPUS"
echo "   - experiments per GPU: $RUNS_PER_GPU"  
echo "   - total experiments: $TOTAL_RUNS"
echo "   - tuned parameters: top_genes, nu_lat, K"
echo "   - caching: enabled (600K cells unified cache)"
echo ""

python main.py fit -c conf/step1/m1m2_zzl_cellbin.yaml
