export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export WANDB_API_KEY=local-04561b3685afca039aca56f554efe6a008118c01
export WANDB_BASE_URL=http://www.zangzelin.fun:4080
# export WANDB_START_METHOD=thread
export WANDB_PROJECT="DMTNML_HUADA_bin20"

# python main.py validate -c conf/step1/m1m2_zzl_bin20_ckpt.yaml

python main.py validate -c conf/step1/m1m2_zzl_bin20_ckpt.yaml \
  --data.init_args.batch_size=2000 \
  --data.init_args.sample_data_size_m1=840893 \
  --data.init_args.sample_data_size_m2=800000

# python main.py validate -c conf/step1/m1m2_zzl_bin20_ckpt.yaml \
#   --data.init_args.batch_size=500 \
#   --data.init_args.sample_data_size_m1=1000 \
#   --data.init_args.sample_data_size_m2=1000
