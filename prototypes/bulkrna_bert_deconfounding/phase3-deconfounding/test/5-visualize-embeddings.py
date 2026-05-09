from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertDeconfoundingModel,
)
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from torch.utils.data import DataLoader
import lightning as L
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

model = BulkRNACNVBertDeconfoundingModel.load_from_checkpoint(
    "checkpoints/phase3-deconfounding/last.ckpt"
)

val_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt",
    mask_percentage=0,
)

dataloader = DataLoader(val_dataset, batch_size=24, shuffle=False)

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="32",
    deterministic=True,
)

out = trainer.predict(model, dataloader)

# %%
_out = {}

for key in out[0]:
    _out[key] = torch.cat([out[i][key] for i in range(len(out))])

out = _out
# %%
out["dataset_labels"] = out["dataset_labels"].squeeze()
# %%
shared_features = out["shared_features"]
private_features = out["private_features"]
embeddings = out["embeddings"]

# %%

# tsne_embeddings = TSNE().fit_transform(shared_features.numpy())
tsne_embeddings = TSNE().fit_transform(embeddings.numpy())
dataset_labels = out["dataset_labels"]


plt.figure(figsize=(10, 10))
tcga_indices = np.where(dataset_labels == 0)[0]
ccle_indices = np.where(dataset_labels == 1)[0]

plt.scatter(
    tsne_embeddings[tcga_indices, 0],
    tsne_embeddings[tcga_indices, 1],
    label="TCGA",
    alpha=0.5,
)
plt.scatter(
    tsne_embeddings[ccle_indices, 0],
    tsne_embeddings[ccle_indices, 1],
    label="CCLE",
    alpha=0.5,
)
plt.legend()
plt.savefig("plot.png")
