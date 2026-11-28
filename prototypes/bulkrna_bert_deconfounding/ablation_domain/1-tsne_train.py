import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/train_dataset_mmd_2.pt"
)


datasets = ["TCGA", "CCLE", "GDSC"]


tsne = TSNE(random_state=42)

tsne_embeddings = tsne.fit_transform(data["embeddings"])

plt.figure()
for ds_idx, ds_name in enumerate(datasets):
    indices = torch.where(data["dataset_labels"] == ds_idx)[0]
    x = tsne_embeddings[indices, :]
    plt.scatter(x[:, 0], x[:, 1], label=ds_name, alpha=0.1)
plt.legend()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/plots/train_mmd_2.png"
)
