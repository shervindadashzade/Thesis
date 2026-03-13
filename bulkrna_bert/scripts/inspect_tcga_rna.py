# %%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.cm as cm

# %%
data = pd.read_csv("bulkrna_bert/data/tcga_all.csv", index_col=0)

expressions = data.iloc[:, :-2].values

sample_ids = data["identifier"].values
cancer_types = data["cancer_type"].values

expressions_log10p1 = np.log10(expressions + 1)

tsne = TSNE(n_components=2, perplexity=30)
tsne_embeddings = tsne.fit_transform(expressions_log10p1)

tsne_embeddings

tumor_type_dict = {
    "01": "Primary Solid Tumor",
    "02": "Recurrent Solid Tumor",
    "03": "Primary Blood Derived Cancer - Peripheral Blood",
    "05": "Additional - New Primary",
    "06": "Metastatic",
    "07": "Primary Blood Derived Cancer - Bone Marrow",
}

tumor_types = np.array(
    list(map(lambda x: tumor_type_dict[x.split("-")[-1][:-1]], sample_ids))
)

# %%
cmap_tab20 = cm.get_cmap("tab20", 20)
cmap_tab20b = cm.get_cmap("tab20b", 20)
cmap_tab20c = cm.get_cmap("tab20c", 20)

colors = list(cmap_tab20.colors) + list(cmap_tab20b.colors) + list(cmap_tab20c.colors)

unique_colors = colors[: len(set(cancer_types))]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [4, 1]}
)
for i, cancer_type in enumerate(set(cancer_types)):
    indices = np.where(cancer_types == cancer_type)[0]
    ax1.scatter(
        tsne_embeddings[indices, 0],
        tsne_embeddings[indices, 1],
        marker="o",
        edgecolors="black",
        alpha=0.7,
        s=20,
        label=f"{cancer_type} ({len(indices)})",
        color=unique_colors[i],
    )
ax1.set_title("t-SNE Embeddings by Cancer Type")
ax1.set_xlabel("t-SNE Dimension 1")
ax1.set_ylabel("t-SNE Dimension 2")
handles, labels = ax1.get_legend_handles_labels()
ax2.legend(
    handles,
    labels,
    loc="center",
    title="Cancer Types",
    fancybox=True,
    shadow=True,
    ncol=1,
    fontsize="small",
)
ax2.axis("off")
plt.tight_layout()
plt.savefig("plot.png")
# %%

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [4, 1]}
)
for i, tumor_type in enumerate(set(tumor_types)):
    indices = np.where(tumor_types == tumor_type)[0]
    ax1.scatter(
        tsne_embeddings[indices, 0],
        tsne_embeddings[indices, 1],
        marker="o",
        edgecolors="black",
        alpha=0.4,
        s=20,
        label=f"{tumor_type} ({len(indices)})",
    )
ax1.set_title("t-SNE Embeddings by Tumor Type")
ax1.set_xlabel("t-SNE Dimension 1")
ax1.set_ylabel("t-SNE Dimension 2")
handles, labels = ax1.get_legend_handles_labels()
ax2.legend(
    handles,
    labels,
    loc="center",
    title="Cancer Types",
    fancybox=True,
    shadow=True,
    ncol=1,
    fontsize="small",
)
ax2.axis("off")
plt.tight_layout()
plt.savefig("plot.png")
