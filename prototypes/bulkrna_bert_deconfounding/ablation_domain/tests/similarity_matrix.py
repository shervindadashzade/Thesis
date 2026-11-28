import torch
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn.functional as F


data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt"
)

# Make sure cancer types are strings
data["cancer_types"] = [str(x) for x in data["cancer_types"]]

embeddings = data["embeddings"]
dataset_labels = data["dataset_labels"]

# Convert labels to tensor if necessary
if not torch.is_tensor(dataset_labels):
    dataset_labels = torch.tensor(dataset_labels, dtype=torch.int32)
else:
    dataset_labels = dataset_labels.to(torch.int32)

# ---------------------------------------------------------
# 1. Compute mean embedding for each cancer type + domain
# ---------------------------------------------------------

tcga_embeddings = {}
gdsc_embeddings = {}

cancer_types = sorted(set(data["cancer_types"]))

for cancer_type in cancer_types:
    indices = [
        idx for idx, c_type in enumerate(data["cancer_types"]) if c_type == cancer_type
    ]

    # TCGA = 0
    tcga_indices = [idx for idx in indices if dataset_labels[idx].item() == 0]

    # GDSC = 2
    gdsc_indices = [idx for idx in indices if dataset_labels[idx].item() == 2]

    if len(tcga_indices) > 0:
        tcga_embeddings[cancer_type] = embeddings[tcga_indices].mean(dim=0)

    if len(gdsc_indices) > 0:
        gdsc_embeddings[cancer_type] = embeddings[gdsc_indices].mean(dim=0)


# ---------------------------------------------------------
# 2. Keep only cancer types that exist in each domain
# ---------------------------------------------------------

tcga_types = sorted(tcga_embeddings.keys())
gdsc_types = sorted(gdsc_embeddings.keys())

print("TCGA cancer types:", len(tcga_types))
print("GDSC cancer types:", len(gdsc_types))


# ---------------------------------------------------------
# 3. Stack mean embeddings
# ---------------------------------------------------------

tcga_matrix = torch.stack([tcga_embeddings[cancer_type] for cancer_type in tcga_types])

gdsc_matrix = torch.stack([gdsc_embeddings[cancer_type] for cancer_type in gdsc_types])


# ---------------------------------------------------------
# 4. L2-normalize embeddings
# ---------------------------------------------------------

tcga_matrix = F.normalize(tcga_matrix, p=2, dim=1)
gdsc_matrix = F.normalize(gdsc_matrix, p=2, dim=1)


# ---------------------------------------------------------
# 5. TCGA × GDSC cosine similarity
# ---------------------------------------------------------

similarity = tcga_matrix @ gdsc_matrix.T


# ---------------------------------------------------------
# 6. Convert to DataFrame
# ---------------------------------------------------------

similarity_df = pd.DataFrame(
    similarity.cpu().numpy(),
    index=tcga_types,
    columns=gdsc_types,
)

print(similarity_df)

# %%
similarity_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction/test_sim.csv"
)

# %%

tcga_centered = tcga_matrix - tcga_matrix.mean(dim=0)
gdsc_centered = gdsc_matrix - gdsc_matrix.mean(dim=0)

tcga_centered = F.normalize(tcga_centered, dim=1)
gdsc_centered = F.normalize(gdsc_centered, dim=1)

centered_similarity = tcga_centered @ gdsc_centered.T

centered_similarity_df = pd.DataFrame(
    centered_similarity.cpu().numpy(),
    index=tcga_types,
    columns=gdsc_types,
)

print(centered_similarity_df)
# %%
centered_similarity_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/centered_sim.csv"
)


# %%

all_prototypes = torch.cat(
    [tcga_matrix, gdsc_matrix],
    dim=0,
)

global_center = all_prototypes.mean(dim=0)

tcga_centered = tcga_matrix - global_center
gdsc_centered = gdsc_matrix - global_center

tcga_centered = F.normalize(tcga_centered, dim=1)
gdsc_centered = F.normalize(gdsc_centered, dim=1)

centered_similarity = tcga_centered @ gdsc_centered.T

centered_similarity_df = pd.DataFrame(
    centered_similarity.cpu().numpy(),
    index=tcga_types,
    columns=gdsc_types,
)
# %%


# ---------------------------------------------------------
# 1. Remove invalid / non-cancer columns
# ---------------------------------------------------------
sim = similarity_df.copy()

# If "None" represents samples without a cancer label, remove it
sim = sim.drop(index=["None"], errors="ignore")
sim = sim.drop(columns=["None"], errors="ignore")

# ---------------------------------------------------------
# 2. Row-wise Z-score
# ---------------------------------------------------------
row_mean = sim.mean(axis=1)
row_std = sim.std(axis=1)

z_sim = sim.sub(row_mean, axis=0).div(row_std, axis=0)

print(z_sim.round(2))

# ---------------------------------------------------------
# 3. Plot
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(18, 15))

im = ax.imshow(
    z_sim.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-2.5,
    vmax=2.5,
)

ax.set_xticks(np.arange(len(z_sim.columns)))
ax.set_yticks(np.arange(len(z_sim.index)))

ax.set_xticklabels(
    z_sim.columns,
    rotation=90,
    fontsize=9,
)

ax.set_yticklabels(
    z_sim.index,
    fontsize=9,
)

ax.set_xlabel("GDSC cancer type")
ax.set_ylabel("TCGA cancer type")

ax.set_title("TCGA–GDSC Cancer-Type Embedding Similarity\nRow-wise Z-score")

cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Row-wise Z-score")

plt.tight_layout()

plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/tcga_gdsc_similarity_zscore.png",
    dpi=300,
    bbox_inches="tight",
)

# %%
z_sim.to_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/test_tcga_gdsc_similarity_zscore.csv"
)
