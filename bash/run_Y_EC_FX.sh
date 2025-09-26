# export OPENBLAS_NUM_THREADS=8
# export OMP_NUM_THREADS=8
# export MKL_NUM_THREADS=8
# export NUMEXPR_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=4  
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
export WANDB_START_METHOD=thread
export WANDB_PROJECT="DMTNML_HUADA_Y_EC_FX"

#     --model.class_path model.DMT_Align_Linear.DMTEVT_model \
# python main.py fit -c conf/step1/Y_EC_FuXian_ckpt.yaml
python main.py fit -c conf/step1/Y_EC_FuXian.yaml
