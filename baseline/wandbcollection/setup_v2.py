import wandb
import pandas as pd
import os
from datetime import datetime

def init_wandb_api():
    wandb.login(
    host='https://api.wandb.ai',
    key='1bfeca96066bdd13c317111756395d792b64ce56',
)
    return wandb.Api()

def create_output_dirs():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"wandb_results_{timestamp}"
    image_dir = os.path.join(output_dir, "downloaded_images")
    os.makedirs(image_dir, exist_ok=True)
    return output_dir, image_dir

def match_sweep_name(sweep_name, datasets, methods, suffixes):
    for dataset in datasets:
        for method in methods:
            for suffix in suffixes:
                if sweep_name == f"{method}{dataset}{suffix}" or sweep_name == f"{method}_{dataset}{suffix}":
                    return dataset, method, suffix
    return None, None, None

def download_images(run, image_dir, sweep_name, prefix="train"):
    print(f"Downloading {prefix} images from run: {run.id}")
    for file in run.files():
        if f"{prefix}_scatter" in file.name and file.name.endswith((".png", ".jpg", ".jpeg")):
            file_path_obj = file.download(root=image_dir, replace=True)
            os.rename(file_path_obj.name, os.path.join(image_dir, f"{prefix}_{sweep_name}.png"))
            break
    for file in run.files():
        if f"{prefix}_fig_scatter_hyper" in file.name and file.name.endswith((".png", ".jpg", ".jpeg")):
            file_path_obj = file.download(root=image_dir, replace=True)
            os.rename(file_path_obj.name, os.path.join(image_dir, f"{prefix}_hyper_{sweep_name}.png"))
            break

def process_sweep(api, sweep, targets, configs, datasets, methods,
                  results_train, results_test, results_conf, image_dir, suffixes):
    sweep_name = sweep.name
    dataset, method, matched_suffix = match_sweep_name(sweep_name, datasets, methods, suffixes)
    if not dataset or not method:
        print(f"❌ Skipped unmatched sweep: {sweep_name}")
        return

    print(f"✅ Processing sweep: {sweep_name}")
    sweep_runs = sweep.runs

    for target in targets:
        if target not in ["fct", "fknn", "svc", "svc_rbf"]:
            max_train = max((run.summary.get(f'train_{target}') for run in sweep_runs if run.summary.get(f'train_{target}') is not None), default=None)
            max_val, max_test = None, None
            for run in sweep_runs:
                val = run.summary.get(f'validation_{target}')
                test = run.summary.get(f'test_{target}')
                if test and (max_val is None or val < max_val):
                    max_val, max_test = val, test
            results_train[target][dataset][method] = max_train
            results_test[target][dataset][method] = max_test

        else:
            max_train = -float("inf")
            max_val = -float("inf")
            max_test = None
            best_run = None
            best_run_test = None

            for run in sweep_runs:
                train = run.summary.get(f'train_{target}')
                if train and train > max_train:
                    max_train = train
                    best_run = run
            if max_train != -float("inf"):
                results_train[target][dataset][method] = max_train * 100

            for run in sweep_runs:
                val = run.summary.get(f'validation_{target}')
                test = run.summary.get(f'test_{target}')
                if test and val > max_val:
                    max_val = val
                    max_test = test
                    best_run_test = run
            if max_test:
                results_test[target][dataset][method] = max_test * 100

            sweep_save_name = f"{method}_{dataset}{matched_suffix}"
            if best_run and target == 'svc':
                for config in configs:
                    results_conf[config][dataset][method] = best_run.config.get(config)
                download_images(best_run, image_dir, sweep_save_name, prefix="train")

            if best_run_test and target == 'svc':
                download_images(best_run_test, image_dir, sweep_save_name, prefix="test")

def save_results_to_excel(results_train, results_test, results_conf, output_dir):
    for target in results_train:
        df = pd.DataFrame(results_train[target]).T
        df.to_excel(os.path.join(output_dir, f"{target}_train_max_values.xlsx"))
    for target in results_test:
        df = pd.DataFrame(results_test[target]).T
        df.to_excel(os.path.join(output_dir, f"{target}_test_max_values.xlsx"))
    for config in results_conf:
        df = pd.DataFrame(results_conf[config]).T
        df.to_excel(os.path.join(output_dir, f"{config}.xlsx"))

def main():
    entity = "wangyuhao"
    project = "DMTHI"

    # ✅ 支持多个后缀匹配
    sweep_suffixes = ["_repeat12", "_repeat9"]

    # ✅ 固定搜索：你可以填写多个 sweep_id
    specified_sweep_ids = ["hj8j5fkl","i65a0m5k","hwg7xnd0","cv9271v4","xdz0e5br"]  # 例：["abc123", "def456"]

    targets = ["fct", "fknn", "svc", "svc_rbf", "trust120"]
    configs = ["p1", "p2"]
    datasets=["Gast","Mnist","KMnist","EMnist","FMnist","coil20","coil100","mnist","kmnist","fmnist","emnist","cifar10","cifar100","ACT","gast","SAM","HCL","MCA","NG20","aqc62","aqc","epi"]
    methods = ["_tsne", "_umap", "pumap", "ivis", "pacmap", "hnne", "evnet", "sweep"]

    results_train = {t: {d: {m: None for m in methods} for d in datasets} for t in targets}
    results_test = {t: {d: {m: None for m in methods} for d in datasets} for t in targets}
    results_conf = {c: {d: {m: None for m in methods} for d in datasets} for c in configs}

    api = init_wandb_api()
    output_dir, image_dir = create_output_dirs()

    # ✅ 第一阶段：全局搜索 sweep
    print("🌐 First pass: processing all available sweeps")
    runs = api.runs(path=f"{entity}/{project}")
    sweep_ids = set(run.sweep.id for run in runs if run.sweep)
    for sweep_id in sweep_ids:
        sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
        process_sweep(api, sweep, targets, configs, datasets, methods,
                      results_train, results_test, results_conf, image_dir, sweep_suffixes)

    # ✅ 第二阶段：固定 ID 搜索
    if specified_sweep_ids:
        print(f"🔍 Second pass: processing specified sweeps: {specified_sweep_ids}")
        for sweep_id in specified_sweep_ids:
            sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
            process_sweep(api, sweep, targets, configs, datasets, methods,
                          results_train, results_test, results_conf, image_dir, sweep_suffixes)

    save_results_to_excel(results_train, results_test, results_conf, output_dir)
    print(f"\n✅ All results saved in: {output_dir}")

if __name__ == "__main__":
    main()
