from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertDeconfoundingMMDModel,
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
    train_path, val_path, test_path, batch_size=22, num_workers=0
)

model = BulkRNACNVBertDeconfoundingMMDModel(
    lr=1e-4,
    backbone_checkpoint="checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt",
    k=8,
    alpha=1.0,
    beta=1.0,
)


experiment_name = "phase3-deconfounding-mmd"
checkpoint_dir = os.path.join("checkpoints", experiment_name)

tf_logger = TensorBoardLogger(save_dir="tf_logs", name=experiment_name)

best_train_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_train_loss_{epoch}_{train_loss:.4f}",
    "train_loss",
    mode="min",
    save_last=True,
)
best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_val_base_loss_{epoch}_{val_base_loss:.4f}",
    "val_base_loss",
    mode="min",
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=100,
    log_every_n_steps=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[best_train_loss_cb, best_val_loss_cb],
    val_check_interval=0.25,
    accumulate_grad_batches=5,
    gradient_clip_val=1,
    # check for weight cliping
    # debuging
)

# trainer.fit(model, datamodule)
trainer.fit(
    model, datamodule, ckpt_path="checkpoints/phase3-deconfounding-mmd/last.ckpt"
)
