from lightning.pytorch import callbacks
from prototypes.bulkrna_bert_deconfounding.modules import (
    DrugCellLineDataModule,
    BulkRNACNVBertDrugModel,
)
import lightning as L
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import os
import torch


torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(False)

seed_everything(42, workers=True)
data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start"
train_path = os.path.join(data_base_dir, "train.pt")
val_path = os.path.join(data_base_dir, "val.pt")
test_path = os.path.join(data_base_dir, "test.pt")

# %%

datamodule = DrugCellLineDataModule(
    train_path,
    val_path,
    test_path,
    batch_size=1,
    num_workers=0,
)

model = BulkRNACNVBertDrugModel(
    lr=1e-4,
    backbone_checkpoint="checkpoints/phase2-cnv-gdsc/best_f1_rna_gdsc_epoch=48_rna_GDSC_F1=0.2740.ckpt",
    num_cross_attention_layers=2,
    use_v2=True,
)


experiment_name = "phase4-drug-response-warm-start"
checkpoint_dir = os.path.join("checkpoints", experiment_name)

tf_logger = TensorBoardLogger(save_dir="tf_logs", name=experiment_name)
# early_stop_cb = EarlyStopping("CCLE_Accuracy", patience=10, mode="max")
best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "v2_best_val_loss_{epoch}_{val_loss:.4f}",
    "val_loss",
    save_last=True,
)

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=50,
    # accumulate_grad_batches=5,
    gradient_clip_val=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[
        best_val_loss_cb,
    ],
    check_val_every_n_epoch=1,
    # val_check_interval=0.2,
    # fast_dev_run=True,
)

# chkpt_path = "checkpoints/phase2-cnv-gdsc/best_loss_epoch=15_val_cnv_loss=0.1702.ckpt"
trainer.fit(model, datamodule)
