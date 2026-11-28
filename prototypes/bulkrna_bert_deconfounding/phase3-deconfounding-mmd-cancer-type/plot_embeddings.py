import os
import random

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


# ============================================================
# Reproducibility
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# For stronger PyTorch determinism if needed
torch.use_deterministic_algorithms(True)


# ============================================================
# Load data
# ============================================================

dataset_test = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/test_dataset.pt"
)

dataset_labels = dataset_test["dataset_labels"].numpy()

embeddings_path = [
    "test_embeddings.pt",
]

for embedding_path in embeddings_path:
    embeddings = torch.load(embedding_path).numpy()

    datasets = ["TCGA", "CCLE", "GDSC"]

    plots_dir = "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/plots"
    os.makedirs(plots_dir, exist_ok=True)

    # ============================================================
    # t-SNE
    # ============================================================

    tsne = TSNE(
        n_components=2,
        random_state=SEED,
        init="pca",
        perplexity=30,
        learning_rate="auto",
        max_iter=1000,
    )

    tsne_embeddings = tsne.fit_transform(embeddings)

    # ============================================================
    # Plot
    # ============================================================

    fig, ax = plt.subplots(figsize=(10, 8))

    for ds_idx, ds_name in enumerate(datasets):
        if ds_name == "CCLE":
            continue
        indices = np.where(dataset_labels == ds_idx)[0]

        ax.scatter(
            tsne_embeddings[indices, 0],
            tsne_embeddings[indices, 1],
            label=ds_name,
            s=35,
            alpha=0.75,
            edgecolors="none",
        )

    # Remove unnecessary top/right borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Subtle grid
    ax.grid(
        True,
        linestyle="--",
        linewidth=0.7,
        alpha=0.25,
    )

    ax.set_xlabel("t-SNE 1", fontsize=13)
    ax.set_ylabel("t-SNE 2", fontsize=13)

    ax.tick_params(axis="both", labelsize=11)

    ax.legend(
        frameon=False,
        fontsize=12,
        loc="best",
    )

    fig.tight_layout()

    plot_name = os.path.basename(embedding_path)[: -len(".pt")]
    fig.savefig(
        os.path.join(plots_dir, f"{plot_name}.png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

# %%
from prototypes.bulkrna_bert_deconfounding.modules.losses import mmd_loss

tcga_indices = [
    idx
    for idx, class_label in enumerate(dataset_test["dataset_labels"])
    if class_label.item() == 0
]

gdsc_indices = [
    idx
    for idx, class_label in enumerate(dataset_test["dataset_labels"])
    if class_label.item() == 2
]

# %%

gdsc_embeddings = torch.from_numpy(embeddings[gdsc_indices])
tcga_embeddings = torch.from_numpy(embeddings[tcga_indices][: gdsc_embeddings.shape[0]])

mmd_loss(gdsc_embeddings, tcga_embeddings, sigma=0.1)

# %%

a = gdsc_embeddings.mean(dim=0, keepdim=True)
b = tcga_embeddings.mean(dim=0, keepdim=True)

torch.norm(a - b)
