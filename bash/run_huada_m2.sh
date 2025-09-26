#!/bin/bash
source ~/.bashrc 
export OPENBLAS_NUM_THREADS=4  
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
# HUADA PBMC M2 ALL数据集训练脚本
# 使用方法: bash bash/run_huada_m2.sh

echo "start training HUADA PBMC M2 ALL data..."
echo "config file: conf/step1/nhpca_v1.yaml"
echo "model: nnet_new_exp_mix_in_lat_exp_all_resnet"
echo "dataset: HUADA_PBMC_M2_ALLDataset"
echo "============================================"

# 设置CUDA设备（如果需要指定GPU）
# export CUDA_VISIBLE_DEVICES=0,1,2,3

# 运行训练
python main.py fit -c conf/step1/nhpca_v1.yaml