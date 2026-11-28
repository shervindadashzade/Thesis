from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqCNVDeconfoundingDataModule,
)
from prototypes.bulkrna_bert_deconfounding.modules.deconfounding_arcface_mmd_module import (
    BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel,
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
data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data"
train_path = os.path.join(data_base_dir, "train_dataset.pt")
val_path = os.path.join(data_base_dir, "val_dataset.pt")
test_path = os.path.join(data_base_dir, "test_dataset.pt")


datamodule = RNASeqCNVDeconfoundingDataModule(
    train_path,
    val_path,
    test_path,
    batch_size=9,
    num_workers=0,
)


CHECKPOINT = "checkpoints/phase3-deconfounding-mmd-cancer-type-arcface/best_rna_all_f1_epoch=7_rna_ALL_F1=0.3905.ckpt"
model = BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel.load_from_checkpoint(
    CHECKPOINT
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=200,
    log_every_n_steps=1,
    deterministic=True,
)

trainer.test(model, datamodule)
