import pandas as pd
import plotext as plt
import numpy as np
from sklearn.manifold import TSNE

# %%
gdsc_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/gdsc_all.csv"
tcga_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/tcga_all.csv"
# %%
tcga_tpm_expressions = (
    pd.read_csv(tcga_path, index_col=0)
    .drop(["identifier"], axis=1)
    .values.astype(np.float32)
)
gdsc_log2p1_tpm_expressions = (
    pd.read_csv(gdsc_path, index_col=0)
    .drop(["identifier"], axis=1)
    .values.astype(np.float32)
)
# %%
tcga_tpm_expressions.shape
tcga_tpm_expressions.max()
gdsc_log2p1_tpm_expressions.shape
gdsc_log2p1_tpm_expressions.max()
# %%
tcga_log2p1_tpm_expressions = np.log2(1 + tcga_tpm_expressions)
tcga_log2p1_tpm_expressions.max()

# %%
all_expressions = np.concat(
    [tcga_log2p1_tpm_expressions, gdsc_log2p1_tpm_expressions], axis=0
)
# %%
all_expressions.shape

N = tcga_log2p1_tpm_expressions.shape[0]

tsne = TSNE(n_components=2, perplexity=30)

all_tsne_embeddings = tsne.fit_transform(all_expressions)

tcga_tsne = all_tsne_embeddings[:N, :]
gdsc_tsne = all_tsne_embeddings[N:, :]


# %%
def plot(tcga_tsne, gdsc_tsne, title):
    plt.scatter(tcga_tsne[:, 0], tcga_tsne[:, 1], label="TCGA")
    plt.scatter(gdsc_tsne[:, 0], gdsc_tsne[:, 1], label="GDSC", color="red")
    plt.title(title)
    plt.show()
    plt.clear_figure()


# %%
tcga_log10p1_tpm_exressions = np.log10(1 + tcga_tpm_expressions)
all_expressions = np.concat(
    [tcga_log10p1_tpm_exressions, gdsc_log2p1_tpm_expressions], axis=0
)

N = tcga_log10p1_tpm_exressions.shape[0]

tsne = TSNE(n_components=2, perplexity=30)

all_tsne_embeddings = tsne.fit_transform(all_expressions)

tcga_tsne = all_tsne_embeddings[:N, :]
gdsc_tsne = all_tsne_embeddings[N:, :]
# %%
plot(tcga_tsne, gdsc_tsne, "TCGA Log10p1 vs GDSC Log2p1")
# %%
