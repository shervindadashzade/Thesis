from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertDeconfoundingADVModel,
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
    train_path, val_path, test_path, batch_size=26, num_workers=0
)

model = BulkRNACNVBertDeconfoundingADVModel(
    lr=1e-4,
    backbone_checkpoint="checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt",
    pretrain_num_epochs=5,
    train_num_epochs=50,
    k=8,
    alpha=1.0,
    gp=10,
)

total_epochs = model.hparams.pretrain_num_epochs + model.hparams.train_num_epochs
print(f"")
print(f"Warmup training epochs: {model.hparams.pretrain_num_epochs}")
print(f"Adverserial training epochs: {model.hparams.train_num_epochs}")
print(f"Total training epochs: {total_epochs}")


experiment_name = "phase3-deconfounding-adv"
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
    "best_val_loss_{epoch}_{val_loss:.4f}",
    "val_loss",
    mode="min",
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=total_epochs,
    log_every_n_steps=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[best_train_loss_cb, best_val_loss_cb],
    val_check_interval=0.25,
    # check for weight cliping
    # debuging
)

# trainer.fit(model, datamodule)
trainer.fit(
    model,
    datamodule,
)
