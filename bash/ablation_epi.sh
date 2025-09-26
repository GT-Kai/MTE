# python main.py fit -c=baseline/conf_new/tmp/pacmapHCLconfig.yaml
# python main.py fit -c=baseline/conf_new/tmp/_tsneHCLconfig.yaml
# python main.py fit -c=baseline/conf_new/tmp/_umapHCLconfig.yaml

# python main.py fit -c=conf_new/nml4_zzl/HCL.yaml

# python main.py fit -c=baseline/conf_new/tmp/pacmapkmnistconfig.yaml
# python main.py fit -c=baseline/conf_new/tmp/_tsnekmnistconfig.yaml
# python main.py fit -c=baseline/conf_new/tmp/_umapkmnistconfig.yaml

# python main.py fit -c=conf_new/nml4_zzl/kmnist.yaml --model.num_use_moe 1


python main.py fit -c conf_new/zzl_ablation/epi/epi.yaml
python main.py fit -c conf_new/zzl_ablation/epi/epi_ablation_gumble.yaml
python main.py fit -c conf_new/zzl_ablation/epi/epi_ablation_gumble_hyper.yaml
python main.py fit -c conf_new/zzl_ablation/epi/epi_ablation_gumble_hyper_moe.yaml
python main.py fit -c conf_new/zzl_ablation/epi/epi_ablation_gumble_hyper_moe_cl.yaml