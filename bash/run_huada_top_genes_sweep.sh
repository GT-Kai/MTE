#!/bin/bash
# bash bash/run_huada_top_genes_sweep.sh
source ~/.bashrc 
# HUADA PBMC M2 top_genes 多GPU并行 Sweep 启动脚本
echo "🚀 start multi-GPU parallel wandb sweep for HUADA top_genes parameter optimization..."

export OPENBLAS_NUM_THREADS=4  
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
export USE_MULTIGPU=true
export WANDB_PROJECT="DMTNML_HUADA_TOP_GENES"

# 配置GPU设置
NUM_GPUS=${2:-8}        # 可用GPU数量 (默认8个)
RUNS_PER_GPU=${1:-5}   # 每个GPU运行的实验数量 (默认19个，覆盖150个实验)
TOTAL_RUNS=$((NUM_GPUS * RUNS_PER_GPU))  # 总实验数量

echo "📊 sweep configuration:"
echo "   - available GPUs: $NUM_GPUS"
echo "   - experiments per GPU: $RUNS_PER_GPU"  
echo "   - total experiments: $TOTAL_RUNS"
echo "   - tuned parameters: top_genes, nu_lat, K"
echo "   - caching: enabled (600K cells unified cache)"
echo ""

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 检查sweep配置文件
CONFIG_FILE="sweep/huada_top_genes_sweep.yaml"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ sweep config file not found: $CONFIG_FILE"
    exit 1
fi

# 1. 创建Sweep并获取ID
echo "📝 creating wandb sweep..."
SWEEP_OUTPUT=$(wandb sweep $CONFIG_FILE --project $WANDB_PROJECT 2>&1)
SWEEP_ID=$(echo "$SWEEP_OUTPUT" | grep -o "wandb agent [^[:space:]]*" | awk '{print $3}')

echo "🔍 Sweep output:"
echo "$SWEEP_OUTPUT"
echo "🆔 Sweep ID: $SWEEP_ID"

# 检查是否成功创建sweep
if [ -n "$SWEEP_ID" ]; then
    echo "✅ sweep created successfully, ID: $SWEEP_ID"
    echo "🔗 view progress at: https://wandb.ai"
    
    # 2. 并行启动多个GPU Agents
    echo "🏃 starting $NUM_GPUS parallel agents on different GPUs..."
    
    for i in $(seq 0 $((NUM_GPUS - 1)))
    do
        echo "   -> starting agent on GPU $i (running $RUNS_PER_GPU experiments)..."
        # 为每个agent指定GPU，并在后台运行
        CUDA_VISIBLE_DEVICES=$i wandb agent --count $RUNS_PER_GPU $SWEEP_ID &
    done

    # 3. 等待所有Agent完成
    echo "✅ $NUM_GPUS agents started in background. waiting for all tasks to complete..."
    wait # 等待所有后台任务结束
    
    echo "🎉 all parallel sweep tasks completed!"
else
    echo "❌ failed to create sweep. WandB output:"
    echo "$SWEEP_OUTPUT"
    exit 1
fi
# # 停止失败的agents
# pkill -f 'wandb agent'
