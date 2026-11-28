import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

data = torch.load(
    # "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_between_cancer_types/train_embeddings.pt"
    # "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_between_cancer_types_with_reconstruction/train_embeddings.pt"
    # "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction/train_embeddings.pt"
    # "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/mmd_loss_between_domains_and_reconcstruction/train_embeddings.pt"
    # "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction/all_embeddings.pt"
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt"
)


tsne = TSNE(random_state=42)
tsne_embeddings = tsne.fit_transform(data["embeddings"].numpy())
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
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/plots/all_arcface_loss_mmd_with_reconstruction_v2.png"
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
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/plots/test_arcface_mmd_with_reconstruction_interactive_v2.html",
    include_plotlyjs=True,
    config={"scrollZoom": True},
)

# %%
from prototypes.bulkrna_bert_deconfounding.ablation_domain.constants import (
    ALLOWED_CANCER_TYPES,
)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

dataset_names = np.array(["TCGA", "CCLE", "GDSC"])
dataset_labels = np.asarray(dataset_labels)
cancer_types = np.asarray(cancer_types)

# Keep ONLY samples whose cancer type is NOT in ALLOWED_CANCER_TYPES.
# np.isin(...) produces True for samples belonging to an allowed cancer type.
keep_mask = ~np.isin(cancer_types, ALLOWED_CANCER_TYPES)

filtered_embeddings = tsne_embeddings[keep_mask]
filtered_dataset_labels = dataset_labels[keep_mask].astype(np.int32)
filtered_cancer_types = cancer_types[keep_mask]

# Convert numerical dataset IDs (0, 1, 2) to dataset names
filtered_dataset_per_sample = dataset_names[filtered_dataset_labels]

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Colored by dataset (excluding allowed cancer types)",
        "Colored by cancer type (excluding allowed cancer types)",
    ),
    horizontal_spacing=0.08,
)

# -------- Left: colors/groups represent dataset --------
for ds_idx, ds_name in enumerate(dataset_names):
    mask = filtered_dataset_labels == ds_idx
    embeddings = filtered_embeddings[mask]

    hover_data = np.column_stack(
        [
            filtered_dataset_per_sample[mask],
            filtered_cancer_types[mask],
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
for cancer_type in sorted(np.unique(filtered_cancer_types)):
    mask = filtered_cancer_types == cancer_type
    embeddings = filtered_embeddings[mask]

    hover_data = np.column_stack(
        [
            filtered_dataset_per_sample[mask],
            filtered_cancer_types[mask],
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
    title="t-SNE embedding visualization — non-allowed cancer types",
    width=1600,
    height=750,
    template="plotly_white",
    dragmode="pan",
)

fig.write_html(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/plots/"
    "train_arcface_mmd_with_reconstruction_interactive_not_allowed.html",
    include_plotlyjs=True,
    config={"scrollZoom": True},
)

# %%
brca_indices = [
    idx for idx, cancer_type in enumerate(cancer_types) if cancer_type == "BRCA"
]

tsne = TSNE(random_state=42, perplexity=50)
brca_tsne_embeddings = tsne.fit_transform(data["embeddings"].numpy()[brca_indices])
brca_dataset_labels = data["dataset_labels"][brca_indices]

plt.figure()
for dataset_label in [0, 2]:
    dataset_name = "TCGA" if dataset_label == 0 else "GDSC"
    indices = torch.where(brca_dataset_labels == dataset_label)[0]
    print(len(indices))
    plt.scatter(
        brca_tsne_embeddings[indices, 0],
        brca_tsne_embeddings[indices, 1],
        label=dataset_name,
        alpha=0.1,
    )
plt.legend()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/brca.png"
)

# %%

df_pam = pd.read_csv("storage/TCGA/BRCA.PAM50.txt", sep="\t")
pam_dict = {}
for idx, (iden, pam50) in df_pam[["bcr_patient_barcode", "PAM50"]].iterrows():
    pam_dict[iden] = pam50

data["identifiers"]

len(set(data["identifiers"]).intersection(set(pam_dict.keys())))

# %%
pam_data = {"pam50_labels": [], "embeddings": [], "identifiers": []}

for iden, embedding in tqdm(
    zip(data["identifiers"], data["embeddings"]), total=len(data["identifiers"])
):
    if iden in list(pam_dict.keys()):
        pam_data["pam50_labels"].append(pam_dict[iden])
        pam_data["embeddings"].append(embedding.reshape(1, -1))
        pam_data["identifiers"].append(iden)

# %%
pam_data["embeddings"] = torch.cat(pam_data["embeddings"])

# %%

tsne = TSNE(random_state=42, perplexity=4)
pam_tsne_embeddings = tsne.fit_transform(pam_data["embeddings"])

plt.figure()
for pam50_label in list(set(pam_data["pam50_labels"])):
    if pam50_label == "Normal":
        continue
    indices = [
        idx
        for idx, label in enumerate(pam_data["pam50_labels"])
        if label == pam50_label
    ]
    _embeddings = pam_tsne_embeddings[indices]
    plt.scatter(_embeddings[:, 0], _embeddings[:, 1], label=pam50_label, alpha=0.3)
plt.legend()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/pam50.png"
)
