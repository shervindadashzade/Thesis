from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.models import (
    DrugResponseLightningModule,
    DrugResponseInteractionModel,
)

from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.dataset import (
    DrugResponseDataModule,
)
import lightning as L
import os
import torch

# %%

model = DrugResponseInteractionModel()
module = DrugResponseLightningModule(model)
DrugResponseLightningModule.load_from_checkpoint(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/runs/cold_cell/fold1/best_loss_epoch=10_val_loss=1.8489.ckpt",
    model=model,
)
