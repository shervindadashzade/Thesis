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

checkpoint = "checkpoints/phase3-deconfounding-mmd-cancer-type/last.ckpt"
model = BulkRNACNVBertDeconfoundingMMDCancerTypeAwareModel.load_from_checkpoint(
    checkpoint
)

# %%

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=50,
    log_every_n_steps=1,
    accumulate_grad_batches=5,
    gradient_clip_val=1,
    deterministic=True,
)
# %%

trainer.test(model, datamodule)
