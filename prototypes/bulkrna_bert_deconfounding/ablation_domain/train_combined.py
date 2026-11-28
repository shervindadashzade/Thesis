from prototypes.bulkrna_bert_deconfounding.ablation_domain.dataset import (
    EmbeddingDataModule,
)
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.base_module import (
    DomainExperimentsModelCombined,
)
# from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.mmd_loss_network import (
#     MMDNetworkDomains,
# )
# from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.arcface_loss_network import (
#     CancerTypeNetwork,
# )

from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.arcface_mmd_network import (
    MMDArcFaceNetwork,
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
data_base_dir = "prototypes/bulkrna_bert_deconfounding/ablation_domain/data"
train_path = os.path.join(data_base_dir, "train_dataset.pt")
val_path = os.path.join(data_base_dir, "val_dataset.pt")
test_path = os.path.join(data_base_dir, "test_dataset.pt")

datamodule = EmbeddingDataModule(
    train_path, val_path, test_path, batch_size=66, num_workers=4
)

# model = DomainExperimentsModel(
#     MMDNetworkDomains,
#     {"embedding_dim": 256, "mmd_sigma": 1.0},
#     just_use_domain_loss=False,
#     learning_rate=1e-3,
# )

model = DomainExperimentsModelCombined(
    model_class=MMDArcFaceNetwork,
    model_args={
        "embedding_dim": 256,
        "latent_dim": 128,
        "mmd_sigma": 1.0,
        "arcface_scale": 30.0,
        "arcface_margin": 0.5,
    },
    reconstruction_loss_weight=1.0,
    mmd_loss_weight=1.0,
    arcface_loss_weight=1.0,
    learning_rate=1e-3,
)

experiment_name = "arcface_loss_mmd_reconstruction_v2"
experiment_dir = os.path.join(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain",
    "experiments",
    experiment_name,
)

checkpoint_dir = os.path.join(experiment_dir, "checkpoints")

tf_logger = TensorBoardLogger(
    save_dir=os.path.join(experiment_dir, "logs"), name=experiment_name
)


best_val_loss_cb = ModelCheckpoint(
    checkpoint_dir,
    "best_loss_{epoch}_{train_loss:.4f}",
    "train_loss",
    mode="min",
    save_last=True,
)

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    max_epochs=200,
    log_every_n_steps=1,
    accumulate_grad_batches=1,
    gradient_clip_val=1,
    deterministic=True,
    logger=tf_logger,
    callbacks=[
        best_val_loss_cb,
    ],
)

trainer.fit(model, datamodule)
