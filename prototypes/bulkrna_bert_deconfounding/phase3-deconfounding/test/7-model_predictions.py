import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertDeconfoundingMMDModel,
    RNASeqCNVDeconfoundingDataModule,
)
import lightning as L
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import torch
# %%

model_path = "checkpoints/phase3-deconfounding-mmd/last.ckpt"

model = BulkRNACNVBertDeconfoundingMMDModel.load_from_checkpoint(model_path)


train_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/train_dataset.pt"
)
val_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/val_dataset.pt"
)
test_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt"
)
predict_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/predict_dataset.pt"
)

datamodule = RNASeqCNVDeconfoundingDataModule(
    train_path, val_path, test_path, predict_path, batch_size=22, num_workers=0
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
)


# %%
datamodule.setup()
test_dataloader = datamodule.test_dataloader()
predict_dataloader = datamodule.predict_dataloader()
results = trainer.predict(model, test_dataloader)
# %%

data = torch.load(predict_path)
cancer_types = data["cancer_types"]
cancer_types = np.array(cancer_types)
# %%

merged_results = {}
for key in results[0].keys():
    for i in range(len(results)):
        if key in merged_results:
            merged_results[key].append(results[i][key])
        else:
            merged_results[key] = [results[i][key]]

for key in merged_results:
    merged_results[key] = torch.cat(merged_results[key])

# %%
tsne = TSNE()
tsne_embeddings = tsne.fit_transform(
    merged_results["shared_features"].to(torch.float64).numpy()
)
# %%
dataset_labels = merged_results["dataset_labels"]
plt.figure(figsize=(10, 10))
for dataset_idx, dataset_label in enumerate(["TCGA", "CCLE"]):
    indices = np.where(dataset_labels == dataset_idx)[0]
    plt.scatter(
        tsne_embeddings[indices, 0],
        tsne_embeddings[indices, 1],
        label=dataset_label,
        s=10,
        alpha=0.5,
    )
plt.legend()
plt.savefig("plot.png")
# %%
tcga_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv"
)
test_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt"
)
cancer_types = []
for identifier in test_data["identifiers"]:
    if identifier.startswith("TCGA"):
        cancer_type = tcga_meta_data[tcga_meta_data["patient_id"] == identifier][
            "cancer_type"
        ].iloc[0]
    else:
        cancer_type = "CCLE"
    cancer_types.append(cancer_type)

cancer_types = np.array(cancer_types)
# %%

plt.figure(figsize=(10, 10))
for cancer_type in list(set(cancer_types.tolist())):
    indices = np.where(cancer_types == cancer_type)[0]
    plt.scatter(
        tsne_embeddings[indices, 0],
        tsne_embeddings[indices, 1],
        label=cancer_type,
        s=10,
        alpha=0.5,
    )
plt.legend()
plt.savefig("plot.png")
# %%
pca = PCA(n_components=2)
pca_embeddings = pca.fit_transform(
    merged_results["shared_features"].to(torch.float32).cpu().numpy()
)
# %%
dataset_labels = merged_results["dataset_labels"]
plt.figure(figsize=(10, 10))
for dataset_idx, dataset_label in enumerate(["TCGA", "CCLE"]):
    indices = np.where(dataset_labels == dataset_idx)[0]
    plt.scatter(
        pca_embeddings[indices, 0],
        pca_embeddings[indices, 1],
        label=dataset_label,
        s=10,
        alpha=0.5,
    )
plt.legend()
plt.savefig("plot.png")
