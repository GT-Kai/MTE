
from lightning import LightningModule
from lightning import LightningDataModule

from lightning.pytorch.cli import LightningCLI
import torch
torch.set_float32_matmul_precision('medium')
import wandb


# wandb.login(
#     host='http://www.zangzelin.fun:4080',
#     key='local-04561b3685afca039aca56f554efe6a008118c01',
# )
# only use one cpu
# torch.set_num_threads(1)
# # 显式初始化wandb，确保在回调使用前已初始化
# wandb.init(project="HUADA_M2_ALL", reinit=True)

class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("data.init_args.num_positive_samples", "model.init_args.num_positive_samples")
        parser.link_arguments("data.init_args.data_name", "model.init_args.data_name")
        parser.link_arguments("trainer.max_epochs", "model.init_args.max_epochs")
        # parser.link_arguments("data.init_args.top_genes", "model.init_args.num_input_dim")


cli = MyLightningCLI(
    LightningModule,
    LightningDataModule,
    save_config_callback=None,
    subclass_mode_model=True, 
    subclass_mode_data=True,
    )

wandb.finish()