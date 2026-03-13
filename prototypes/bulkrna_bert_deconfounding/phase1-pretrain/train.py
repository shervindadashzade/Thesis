from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqDataModule,
    BulkRNABertModel,
)
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import os
import torch

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(False)

seed_everything(42, workers=True)
data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data"
train_path = os.path.join(data_base_dir, "train_dataset.pt")
val_path = os.path.join(data_base_dir, "val_dataset.pt")
test_path = os.path.join(data_base_dir, "test_dataset.pt")

datamodule = RNASeqDataModule(
    train_path, val_path, test_path, batch_size=14, num_workers=0
)

model = BulkRNABertModel(lr=1e-5)

experiment_name = "phase1-pretrain-tcga-ccle-experiment-1"
checkpoint_dir = os.path.join("checkpoints", experiment_name)

tf_logger = TensorBoardLogger(save_dir="tf_logs", name=experiment_name)
early_stop_cb = EarlyStopping("CCLE_Accuracy", patience=10, mode="max")
best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir, "best_loss_{epoch}_{val_loss:.4f}", "val_loss"
)
best_val_acc_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_acc_ccle_{epoch}_{CCLE_Accuracy:.4f}",
    "CCLE_Accuracy",
    mode="max",
)

ckpt_path = "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_acc_ccle_epoch=115_CCLE_Accuracy=0.3794.ckpt"

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=200,
    log_every_n_steps=1,
    accumulate_grad_batches=5,
    gradient_clip_val=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[
        best_val_loss_cb,
        best_val_acc_cb,
        # early_stop_cb
    ],
    val_check_interval=0.2,
)

# trainer.fit(model, datamodule)
trainer.fit(model, datamodule, ckpt_path=ckpt_path)
