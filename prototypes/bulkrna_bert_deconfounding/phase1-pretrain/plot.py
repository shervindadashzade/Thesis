import matplotlib.pyplot as plt
from distinctipy import distinctipy
import numpy as np
import torch
from sklearn.manifold import TSNE
import pandas as pd

embeddings = torch.load("test_embeddings.pt")

embeddings.shape

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data/test_dataset.pt",
    weights_only=False,
)

labels = data["dataset_labels"]

tsne = TSNE(n_components=2, perplexity=30)
tsne_embeddings = tsne.fit_transform(embeddings)
# %%

plt.figure(figsize=(10, 7))
labels_name = ["TCGA", "CCLE"]
for idx, label in enumerate(labels_name):
    indices = torch.where(labels == idx)[0]
    plt.scatter(
        tsne_embeddings[indices, 0],
        tsne_embeddings[indices, 1],
        label=label,
        edgecolors="black",
    )
plt.legend()
plt.savefig("plot.png")
# %%
# cancer types
tcga_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv"
)
tcga_embeddings = tsne_embeddings[torch.where(labels == 0)[0], :]
tcga_identifiers = data["identifiers"][: tcga_embeddings.shape[0]]

# %%
tcga_cancer_types = []
for identifier in tcga_identifiers:
    cancer_type = tcga_meta_data[tcga_meta_data["identifier"] == identifier][
        "cancer_type"
    ].item()
    tcga_cancer_types.append(cancer_type)
tcga_cancer_types = np.array(tcga_cancer_types)
# %%
plt.figure(figsize=(10, 7))
cancer_types_set = set(tcga_cancer_types)
colors = distinctipy.get_colors(len(cancer_types_set))
for idx, cancer_type in enumerate(cancer_types_set):
    indices = np.where(tcga_cancer_types == cancer_type)[0]
    plt.scatter(
        tcga_embeddings[indices, 0],
        tcga_embeddings[indices, 1],
        label=cancer_type,
        color=colors[idx],
        edgecolors="black",
        s=30,
    )
plt.legend()
plt.savefig("plot.png")
# %%
