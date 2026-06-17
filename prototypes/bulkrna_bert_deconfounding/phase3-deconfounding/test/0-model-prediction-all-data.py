from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from sklearn.metrics import classification_report
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import lightning as L
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torch
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertModel,
    mask_input_ids,
)

dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/val_dataset.pt",
)

dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
)

dataloader = DataLoader(dataset, batch_size=14, shuffle=False)


model = BulkRNACNVBertModel.load_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)
# %%

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    log_every_n_steps=1,
    deterministic=True,
)


preds = trainer.test(model, dataloader)
# %%

predictions = {}
for pred in tqdm(preds):
    for key in pred:
        if key in predictions:
            predictions[key].append(pred[key])
        else:
            predictions[key] = [pred[key]]

for key in predictions:
    predictions[key] = torch.vstack(predictions[key])

# %%
