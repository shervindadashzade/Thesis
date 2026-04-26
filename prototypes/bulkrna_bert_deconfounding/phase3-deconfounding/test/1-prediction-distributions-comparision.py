import matplotlib.pyplot as plt
import numpy as np
from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqCNVDataModule,
    BulkRNACNVBertModel,
)
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from torch.utils.data import DataLoader
import torch
import lightning as L

model = BulkRNACNVBertModel.load_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)


test_dataset_path = (
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"
)


test_dataset = RNASeqCNVDataset(test_dataset_path)

dataloader = DataLoader(test_dataset, batch_size=14, shuffle=False)

trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    log_every_n_steps=1,
    deterministic=True,
)

# %%
predictions = trainer.predict(model, dataloader)

preds = {}
for key in predictions[0]:
    preds[key] = torch.concat([predictions[i][key] for i in range(len(predictions))])

# %%
labels = {}
labels["rna_labels"] = []
labels["cnv_labels"] = []

for batch in dataloader:
    labels["rna_labels"].append(batch["rna_labels"])
    labels["cnv_labels"].append(batch["cnv_labels"])
# %%
labels["rna_labels"] = torch.cat([t for t in labels["rna_labels"]])
labels["cnv_labels"] = torch.cat([t for t in labels["cnv_labels"]])
# %%

# lets compare rna_prediction_distributions
all_rna_preds = preds["rna_preds"][labels["rna_labels"] != -100]
all_rna_labels = labels["rna_labels"][labels["rna_labels"] != -100]

dist_preds = []
dist_labels = []
for i in range(0, 64):
    dist_preds.append((all_rna_preds == i).sum().item())
    dist_labels.append((all_rna_labels == i).sum().item())

# %%

# plot classes
dist_preds = np.log(np.array(dist_preds))
dist_labels = np.log(np.array(dist_labels))

classes = np.arange(64)
width = 0.4

plt.figure(figsize=(20, 6))
plt.bar(classes - width / 2, dist_labels, width=width, label="True labels", alpha=0.5)
plt.bar(classes - width / 2, dist_preds, width=width, label="Predictions", alpha=0.5)

plt.xlabel("Class")
plt.ylabel("Count(Log Scaled)")
plt.legend()
plt.title("RNA predictions vs labels distribution")
plt.tight_layout()
plt.savefig("plot.png")


# %%
# lets compare rna_prediction_distributions
all_cnv_preds = preds["cnv_preds"][labels["cnv_labels"] != -100]
all_cnv_labels = labels["cnv_labels"][labels["cnv_labels"] != -100]

dist_preds = []
dist_labels = []
for i in range(0, 5):
    dist_preds.append((all_cnv_preds == i).sum().item())
    dist_labels.append((all_cnv_labels == i).sum().item())

# %%

# plot classes
dist_preds = np.log(np.array(dist_preds))
dist_labels = np.log(np.array(dist_labels))

classes = np.arange(5)
width = 0.4

plt.figure(figsize=(20, 6))
plt.bar(classes - width / 2, dist_labels, width=width, label="True labels", alpha=0.5)
plt.bar(classes - width / 2, dist_preds, width=width, label="Predictions", alpha=0.5)

plt.xlabel("Class")
plt.ylabel("Count(Log scaled)")
plt.legend()
plt.title("CNV predictions vs labels distribution")
plt.tight_layout()
plt.savefig("plot.png")
