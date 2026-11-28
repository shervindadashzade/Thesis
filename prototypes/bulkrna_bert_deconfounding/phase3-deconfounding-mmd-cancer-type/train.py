from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules.deconfounding_modules import (
    BulkRNACNVBertDeconfoundingMMDCancerTypeAwareModel,
)
from prototypes.bulkrna_bert_deconfounding.modules.dataset import (
    RNASeqCNVDeconfoundingCancerTypeDataModule,
)
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from prototypes.bulkrna_bert_deconfounding.modules import CNVFinetuningCallback
import os
import torch


torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(False)

seed_everything(42, workers=True)
data_base_dir = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data"
)
train_path = os.path.join(data_base_dir, "train_dataset.pt")
val_path = os.path.join(data_base_dir, "val_dataset.pt")
test_path = os.path.join(data_base_dir, "test_dataset.pt")

# %%

allowed_cancer_types = [
    "BLCA",
    "BRCA",
    "CESC",
    "COREAD",
    "ESCA",
    "GBM",
    "HNSCA",
    "KIRC",
    "LAML",
    "LGG",
    "LIHC",
    "LUAD",
    "LUSC",
    "OV",
    "PAAD",
    "SKCM",
    "STAD",
    "THCA",
    "UCEC",
]

datamodule = RNASeqCNVDeconfoundingCancerTypeDataModule(
    train_path,
    val_path,
    test_path,
    batch_size=6,
    num_workers=4,
    balance_three_datasets=True,
    allowed_cancer_types=allowed_cancer_types,
)

model = BulkRNACNVBertDeconfoundingMMDCancerTypeAwareModel(
    includes_gdsc=True, mmd_loss_lambda=1.0
)

checkpoint_dir = (
    "checkpoints/phase2-cnv-gdsc/best_rna_all_f1_epoch=48_rna_ALL_F1=0.4020.ckpt"
)

model.load_state_dict(torch.load(checkpoint_dir)["state_dict"])

# %%
# check_point_path = "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_loss_epoch=199_val_loss=1.5795.ckpt"
# model.load_from_bulkrna_checkpoint(check_point_path)

experiment_name = "phase3-deconfounding-mmd-cancer-type-sigma-0.1"
checkpoint_dir = os.path.join("checkpoints", experiment_name)

tf_logger = TensorBoardLogger(save_dir="tf_logs", name=experiment_name)
# early_stop_cb = EarlyStopping("CCLE_Accuracy", patience=10, mode="max")
best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_loss_{epoch}_{val_cnv_loss:.4f}",
    "val_cnv_loss",
    save_last=True,
)
best_val_f1_rna_gdsc_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_f1_rna_gdsc_{epoch}_{rna_GDSC_F1:.4f}",
    "rna_GDSC_F1",
    mode="max",
)

best_rna_all_f1 = ModelCheckpoint(
    checkpoint_dir,
    "best_rna_all_f1_{epoch}_{rna_ALL_F1:.4f}",
    "rna_ALL_F1",
    mode="max",
)
# ckpt_path = "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_acc_ccle_epoch=115_CCLE_Accuracy=0.3794.ckpt"


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=50,
    log_every_n_steps=1,
    accumulate_grad_batches=5,
    gradient_clip_val=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[
        best_val_loss_cb,
        best_val_f1_rna_gdsc_cb,
        # cnv_finetune_cb,
        best_rna_all_f1,
        # early_stop_cb
    ],
    val_check_interval=0.2,
)

trainer.fit(model, datamodule)
