import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import torch.nn.functional as F

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/all_embeddings.pt"
)

data["embeddings"] = F.normalize(data["embeddings"], p=2, dim=1)


tsne = TSNE(random_state=42)
tsne_embeddings = tsne.fit_transform(data["embeddings"].cpu().to(torch.float32).numpy())
dataset_labels = data["dataset_labels"]
cancer_types = data["cancer_types"]
cancer_types = [str(cancer_type) for cancer_type in cancer_types]

# %%

plt.figure(figsize=(20, 10))
plt.subplot(1, 2, 1)
for ds_idx, ds_name in enumerate(["TCGA", "CCLE", "GDSC"]):
    _embeddings = tsne_embeddings[dataset_labels == ds_idx]
    plt.scatter(_embeddings[:, 0], _embeddings[:, 1], alpha=0.1, label=ds_name)

plt.subplot(1, 2, 2)

for cancer_type in sorted(list(set(cancer_types))):
    indices = [idx for idx, c_type in enumerate(cancer_types) if c_type == cancer_type]
    _embeddings = tsne_embeddings[indices]
    plt.scatter(_embeddings[:, 0], _embeddings[:, 1], alpha=0.1, label=cancer_type)


plt.legend()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/plots/plot_continue.png"
)

# %%

from prototypes.bulkrna_bert_deconfounding.ablation_domain.constants import (
    ALLOWED_CANCER_TYPES,
)
import plotly.graph_objects as go
from plotly.subplots import make_subplots

dataset_names = np.array(["TCGA", "CCLE", "GDSC"])
dataset_labels = np.asarray(dataset_labels).astype(np.int32)
cancer_types = np.asarray(cancer_types)

# Convert numerical dataset IDs (0, 1, 2) to dataset names
dataset_per_sample = dataset_names[dataset_labels]

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Colored by dataset", "Colored by cancer type"),
    horizontal_spacing=0.08,
)

# -------- Left: colors/groups represent dataset --------
for ds_idx, ds_name in enumerate(dataset_names):
    mask = dataset_labels == ds_idx
    embeddings = tsne_embeddings[mask]

    # Each row: [dataset_name, cancer_type]
    hover_data = np.column_stack(
        [
            dataset_per_sample[mask],
            cancer_types[mask],
        ]
    )

    fig.add_trace(
        go.Scattergl(
            x=embeddings[:, 0],
            y=embeddings[:, 1],
            mode="markers",
            name=ds_name,
            marker=dict(size=5, opacity=0.5),
            customdata=hover_data,
            hovertemplate=(
                "<b>Dataset:</b> %{customdata[0]}<br>"
                "<b>Cancer type:</b> %{customdata[1]}<br>"
                "t-SNE 1: %{x:.3f}<br>"
                "t-SNE 2: %{y:.3f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

# -------- Right: colors/groups represent cancer type --------
for cancer_type in sorted(np.unique(cancer_types)):
    mask = cancer_types == cancer_type
    embeddings = tsne_embeddings[mask]

    # Each row: [dataset_name, cancer_type]
    hover_data = np.column_stack(
        [
            dataset_per_sample[mask],
            cancer_types[mask],
        ]
    )

    fig.add_trace(
        go.Scattergl(
            x=embeddings[:, 0],
            y=embeddings[:, 1],
            mode="markers",
            name=str(cancer_type),
            marker=dict(size=5, opacity=0.5),
            customdata=hover_data,
            hovertemplate=(
                "<b>Dataset:</b> %{customdata[0]}<br>"
                "<b>Cancer type:</b> %{customdata[1]}<br>"
                "t-SNE 1: %{x:.3f}<br>"
                "t-SNE 2: %{y:.3f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

fig.update_xaxes(title_text="t-SNE 1")
fig.update_yaxes(title_text="t-SNE 2")

fig.update_layout(
    title="t-SNE embedding visualization",
    width=1600,
    height=750,
    template="plotly_white",
)

# fig.show()

fig.write_html(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/plots/plot-interactive.html",
    include_plotlyjs=True,
    config={"scrollZoom": True},
)
