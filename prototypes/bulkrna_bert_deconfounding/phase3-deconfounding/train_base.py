from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertDeconfoundingModel,
)
from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqCNVDeconfoundingDataModule,
)
from lightning.pytorch.loggers import TensorBoardLogger
import lightning as L
import os
from lightning.pytorch.callbacks import ModelCheckpoint

train_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/train_dataset.pt"
)
val_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/val_dataset.pt"
)
test_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt"
)

datamodule = RNASeqCNVDeconfoundingDataModule(
    train_path, val_path, test_path, batch_size=28, num_workers=0
)

model = BulkRNACNVBertDeconfoundingModel(
    lr=1e-4,
    backbone_checkpoint="checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt",
)

experiment_name = "phase3-deconfounding"
checkpoint_dir = os.path.join("checkpoints", experiment_name)

tf_logger = TensorBoardLogger(save_dir="tf_logs", name=experiment_name)

best_train_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_train_loss_{epoch}_{train_total_loss:.4f}",
    "train_total_loss",
    mode="min",
)
best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_val_loss_{epoch}_{val_total_loss:.4f}",
    "val_total_loss",
    mode="min",
)

last_cb = ModelCheckpoint(
    checkpoint_dir, "last_train_loss_{epoch}_{train_total_loss:.4f}", save_last=True
)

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
    val_check_interval=0.2,
    callbacks=[best_train_loss_cb, best_val_loss_cb, last_cb],
)

trainer.fit(model, datamodule)
