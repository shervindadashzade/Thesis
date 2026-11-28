import numpy as np
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.arcface_mmd_network import (
    MMDArcFaceNetwork,
)
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pickle
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import json

network = MMDArcFaceNetwork()

lightning_weights = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/checkpoints/best_loss_epoch=199_train_loss=6.4601.ckpt"
)["state_dict"]

weights = {}
for key in lightning_weights:
    if key.startswith("model."):
        new_key = key[len("model.") :]
        weights[new_key] = lightning_weights[key]


network.load_state_dict(weights)

# %%

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/all_dataset.pt",
    weights_only=False,
)


device = "cuda:0"

network.eval()
network.to(device)

with torch.no_grad():
    out = network(data["embeddings"].to(device))

# %%

embeddings = out["normalized_embedding"].cpu().numpy()

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
tsne_embeddings = tsne.fit_transform(embeddings)
# %%
dataset_names = ["TCGA", "CCLE", "GDSC"]
colors = [(105, 116, 250), (239, 91, 66), (50, 198, 179)]

plt.figure(figsize=(10, 7))
for dataset_idx, dataset_name in enumerate(dataset_names):
    mask = np.where(data["dataset_labels"] == dataset_idx)[0]
    _embeddings = tsne_embeddings[mask]
    color = colors[dataset_idx]
    plt.scatter(
        _embeddings[:, 0],
        _embeddings[:, 1],
        color=tuple(c / 255 for c in color),
        s=20,
        label=dataset_name,
        alpha=0.5,
    )

# plt.legend()
plt.xlabel("TSNE-1")
plt.ylabel("TSNE-2")
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/plots/arcface_mmd_reconstruction/dataset_tsne.png"
)

# %%

plt.figure(figsize=(10, 10))
for cancer_type in list(set(data["cancer_types"])):
    indices = [idx for idx, c in enumerate(data["cancer_types"]) if cancer_type == c]
    _embeddings = tsne_embeddings[indices]
    if cancer_type is None:
        plt.scatter(
            _embeddings[:, 0],
            _embeddings[:, 1],
            s=20,
            label=cancer_type,
            alpha=0.5,
            c="gray",
        )
    else:
        plt.scatter(
            _embeddings[:, 0],
            _embeddings[:, 1],
            s=20,
            label=cancer_type,
            alpha=0.5,
        )

plt.legend()
plt.xlabel("TSNE-1")
plt.ylabel("TSNE-2")
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/plots/arcface_mmd_reconstruction/cancer_tsne.png"
)

# %%

fig, (ax, ax_legend) = plt.subplots(
    1,
    2,
    figsize=(12, 10),
    gridspec_kw={"width_ratios": [4, 1]},
)

for cancer_type in list(set(data["cancer_types"])):
    indices = [idx for idx, c in enumerate(data["cancer_types"]) if cancer_type == c]
    _embeddings = tsne_embeddings[indices]

    if cancer_type is None:
        ax.scatter(
            _embeddings[:, 0],
            _embeddings[:, 1],
            s=20,
            label=cancer_type,
            alpha=0.5,
            c="gray",
        )
    else:
        ax.scatter(
            _embeddings[:, 0],
            _embeddings[:, 1],
            s=20,
            label=cancer_type,
            alpha=0.5,
        )

# Get handles and labels from the main plot
handles, labels = ax.get_legend_handles_labels()

# Put legend in separate subplot
ax_legend.legend(
    handles,
    labels,
    loc="center",
    frameon=False,
)

# Hide the legend subplot
ax_legend.axis("off")

ax.set_xlabel("TSNE-1")
ax.set_ylabel("TSNE-2")

plt.tight_layout()

plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/results/"
    "domain_adaptation/plots/arcface_mmd_reconstruction/cancer_tsne.png",
    bbox_inches="tight",
    dpi=300,
)

plt.show()


# %%

# test dataset label classification

with open(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/dataset_label_indices.pkl",
    "rb",
) as f:
    indices = pickle.load(f)

svm = SVC(
    kernel="linear",
    C=1.0,
)

labels = data["dataset_labels"].to(torch.int8).numpy()
train_x, test_x = (
    embeddings[indices["train_indices"]],
    embeddings[indices["test_indices"]],
)
train_y, test_y = labels[indices["train_indices"]], labels[indices["test_indices"]]

svm.fit(train_x, train_y)

preds = svm.predict(test_x)

domain_reports = {
    "accuracy": accuracy_score(test_y, preds),
    "precision": precision_score(test_y, preds, average="weighted"),
    "recall": recall_score(test_y, preds, average="weighted"),
    "f1": f1_score(test_y, preds, average="weighted"),
}

print(classification_report(test_y, preds))

print(confusion_matrix(test_y, preds))

# %%

# test cancer type classification

with open(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/cancer_type_indices.pkl",
    "rb",
) as f:
    indices = pickle.load(f)

svm = SVC(kernel="rbf", C=2.5)

cancer_dict = {}
idx = 0
for cancer_type in list(set(data["cancer_types"])):
    if cancer_type is not None:
        cancer_dict[cancer_type] = idx
        idx += 1

labels = [
    None if cancer_type is None else cancer_dict[cancer_type]
    for cancer_type in data["cancer_types"]
]
labels = np.array(labels)

train_x, test_x = (
    embeddings[indices["train_indices"]],
    embeddings[indices["test_indices"]],
)
train_y, test_y = (
    labels[indices["train_indices"]].astype(np.int32),
    labels[indices["test_indices"]].astype(np.int32),
)

svm.fit(train_x, train_y)

preds = svm.predict(test_x)

cancer_type_reports = {
    "accuracy": accuracy_score(test_y, preds),
    "precision": precision_score(test_y, preds, average="weighted"),
    "recall": recall_score(test_y, preds, average="weighted"),
    "f1": f1_score(test_y, preds, average="weighted"),
}

reports = {
    "domain_classification": domain_reports,
    "cancer_type_classification": cancer_type_reports,
}

print(json.dumps(reports, indent=2))
