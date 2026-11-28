import torch
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn.functional as F
import seaborn as sns

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction/all_embeddings.pt"
)

data["cancer_types"] = [str(x) for x in data["cancer_types"]]

embeddings = data["embeddings"].float()
dataset_labels = data["dataset_labels"]

if not torch.is_tensor(dataset_labels):
    dataset_labels = torch.tensor(dataset_labels, dtype=torch.int64)
else:
    dataset_labels = dataset_labels.to(torch.int64)

cancer_types = sorted(set(data["cancer_types"]))

# ---------------------------------------------------------
# 1. Mean-center embeddings globally
# ---------------------------------------------------------
embeddings = embeddings - embeddings.mean(dim=0, keepdim=True)

# ---------------------------------------------------------
# 2. Compute mean embedding for each cancer type + domain
# ---------------------------------------------------------
tcga_embeddings = {}
gdsc_embeddings = {}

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
# 3. Build similarity matrix: rows = TCGA, cols = GDSC
#    Use cosine similarity
# ---------------------------------------------------------
tcga_types = sorted(tcga_embeddings.keys())
gdsc_types = sorted(gdsc_embeddings.keys())

sim_matrix = torch.zeros(len(tcga_types), len(gdsc_types))

for i, tcga_type in enumerate(tcga_types):
    for j, gdsc_type in enumerate(gdsc_types):
        sim = F.cosine_similarity(
            tcga_embeddings[tcga_type].unsqueeze(0),
            gdsc_embeddings[gdsc_type].unsqueeze(0),
            dim=1,
        ).item()
        sim_matrix[i, j] = sim

# ---------------------------------------------------------
# 4. Normalize similarity matrix to [0, 1]
# ---------------------------------------------------------
sim_min = sim_matrix.min()
sim_max = sim_matrix.max()

if sim_max > sim_min:
    sim_matrix_norm = (sim_matrix - sim_min) / (sim_max - sim_min)
else:
    sim_matrix_norm = torch.zeros_like(sim_matrix)

# ---------------------------------------------------------
# 5. Plot
# ---------------------------------------------------------
df_sim = pd.DataFrame(sim_matrix_norm.numpy(), index=tcga_types, columns=gdsc_types)

plt.figure(figsize=(12, 10))
sns.heatmap(
    df_sim,
    cmap="RdBu_r",
    vmin=0,
    vmax=1,
    square=False,
    cbar_kws={"label": "Normalized Similarity"},
)
plt.title("TCGA vs GDSC Cancer Type Similarity")
plt.xlabel("GDSC Cancer Types")
plt.ylabel("TCGA Cancer Types")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/plots/all_similarity_matrix.jpg"
)
