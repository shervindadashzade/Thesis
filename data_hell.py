# %%
from tqdm import tqdm
import pandas as pd
import plotext as plt
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.manifold import TSNE
from mygene import MyGeneInfo

# %%
ccle_data_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/ccle_all.csv"
tcga_data_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/tcga_all.csv"
codeae_data_path = "/mnt/hdd/Shervin/Thesis/code_ae/data/uq1000_feature.csv"


all_ccle_data = pd.read_csv(ccle_data_path, index_col=0)
all_tcga_data = pd.read_csv(tcga_data_path, index_col=0)
codeae_data = pd.read_csv(codeae_data_path)
# %%
codeae_data
# %%
codeae_samples = codeae_data["Sample"].tolist()

codeae_ccle_samples = list(filter(lambda x: x.startswith("ACH"), codeae_samples))
codeae_tcga_samples = list(filter(lambda x: x.startswith("TCGA"), codeae_samples))
# %%
codeae_expressions = codeae_data.values[:, 1:].astype(np.float32)
# %%
plt.hist(codeae_expressions.flatten(), bins=100, log=True)
plt.xlabel("Values")
plt.ylabel("Logged Quantity")
plt.title("CODE AE Data Distribution")
plt.show()
# %%
print("CODE AE Distribution")
print(
    "CCLE (min,max) values:",
    codeae_ccle_expressions.min(),
    ",",
    codeae_ccle_expressions.max(),
)
print(
    "TCGA (min,max) values:",
    codeae_tcga_expressions.min(),
    ",",
    codeae_tcga_expressions.max(),
)
# %%
ccle_data = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", index_col=0
)

taget_gene_symbols = codeae_data.columns[1:]
ccle_data = ccle_data[ccle_data["IsDefaultEntryForModel"] == "Yes"]

ccle_data = ccle_data[ccle_data["ModelID"].isin(codeae_ccle_samples)]

target_gene_symobls = codeae_data.columns[1:]
# %%
model_ids = ccle_data["ModelID"]

ccle_data.columns = ccle_data.columns.map(lambda x: x.split()[0])
ccle_data

data = np.zeros((len(ccle_data), len(target_gene_symobls)))
# %%
for idx, gene_symbol in tqdm(
    enumerate(target_gene_symobls), total=len(target_gene_symobls)
):
    if gene_symbol in ccle_data.columns:
        data[:, idx] = ccle_data[gene_symbol].values
# %%
ccle_filtered_data = pd.DataFrame(data, columns=target_gene_symobls)
# %%
ccle_filtered_data
ccle_filtered_data["Sample"] = model_ids.tolist()
ccle_filtered_data
ccle_filtered_data.to_csv("code_ae/data/ccle.csv")
# %%
tcga_data = pd.read_csv("storage/TCGA/PAN/rna_summary.csv", index_col=0)

tcga_data = tcga_data.loc[
    tcga_data["sample_id"].map(lambda x: x[:-1]).isin(codeae_tcga_samples)
]


test_path = "storage/TCGA/PAN/gene_expressions/data/0007888f-8d96-4c01-8251-7fef6cc71596/88215dd0-5841-44f1-9393-eefd8238cbb3.rna_seq.augmented_star_gene_counts.tsv"
t = pd.read_csv(test_path, sep="\t", skiprows=1).iloc[4:, :]
# %%
data = np.zeros((len(tcga_data), len(target_gene_symobls)))

for idx, symbol in enumerate(target_gene_symobls):
    try:
        gene_id = (
            t[t["gene_name"] == symbol]["gene_id"]
            .map(lambda x: x.split(".")[0])
            .values[0]
        )
        data[:, idx] = tcga_data[gene_id].values
    except:
        print("Error")
# %%
tcga_filtered_data = pd.DataFrame(data, columns=target_gene_symobls)
tcga_filtered_data
tcga_filtered_data["Sample"] = tcga_data["sample_id"].map(lambda x: x[:-1]).tolist()
tcga_filtered_data

tcga_filtered_data.to_csv("code_ae/data/tcga.csv")
#%%




ccle_data = pd.read_csv('code_ae/data/ccle_log2p1_tpm.csv', index_col=0)
# %%
tcga_data = pd.read_csv('code_ae/data/tcga_tpm.csv', index_col=0)
# %%
ccle_expressions = ccle_data.values[:,:-1].astype(np.float32)
tcga_expressions = np.log2(1 + tcga_data.values[:,:-1].astype(np.float32))
# %%
ccle_expressions.max()

# %%
tcga_expressions.max()
# %%
plt.hist(tcga_expressions.flatten(), bins=100, label='TCGA', alpha=0.8, log=True)
plt.hist(ccle_expressions.flatten(), bins=100, label='CCLE', alpha=0.8, log=True)
plt.xlabel('Values')
plt.ylabel('Log Quantity')
plt.title('Log2p1 Expressions TCGA vs GDSC')
plt.legend()
plt.show()
# %%
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

N = ccle_expressions.shape[0]
all_expressions = np.concat([ccle_expressions, tcga_expressions], axis=0)

normalized_expressions = StandardScaler().fit_transform(all_expressions)

ccle_normalized_expressions = normalized_expressions[:N,:]
tcga_normalized_expressions = normalized_expressions[N:,:]

plt.hist(tcga_normalized_expressions.flatten(), bins=100, label='TCGA', alpha=0.8, log=True)
plt.hist(ccle_normalized_expressions.flatten(), bins=100, label='CCLE', alpha=0.8, log=True)
plt.xlabel('Values')
plt.ylabel('Log Quantity')
plt.title('Normalized Log2p1 Expressions TCGA vs GDSC')
plt.legend()
plt.show()
#%%
ccle_normalized_expressions = StandardScaler().fit_transform(ccle_expressions)
tcga_normalized_expressions = StandardScaler().fit_transform(tcga_expressions)
#%%
plt.hist(tcga_normalized_expressions.flatten(), bins=100, label='TCGA', alpha=0.8, log=True)
plt.hist(ccle_normalized_expressions.flatten(), bins=100, label='CCLE', alpha=0.8, log=True)
plt.xlabel('Values')
plt.ylabel('Log Quantity')
plt.title('Separately Normalized Log2p1 Expressions TCGA vs GDSC')
plt.legend()
plt.show()

# %%
all_expressions = np.concat([ccle_normalized_expressions, tcga_normalized_expressions], axis=0)
tsne_embeddings = TSNE().fit_transform(all_expressions)
ccle_tsne = tsne_embeddings[:N,:]
tcga_tsne = tsne_embeddings[N:,:]
# %%
plt.scatter(tcga_tsne[:,0], tcga_tsne[:,1], label='TCGA', alpha=0.3, edgecolors='black', linewidth=1)
plt.scatter(ccle_tsne[:,0], ccle_tsne[:,1], label='CCLE', alpha=0.3, edgecolors='black', linewidth=1)
plt.legend()
plt.xlabel('TSNE 1')
plt.ylabel('TSNE 2')
plt.title('TSNE Separately Normalized Log2p1')
plt.show()
# %%
all_expressions = normalized_expressions
tsne_embeddings = TSNE().fit_transform(all_expressions)
ccle_tsne = tsne_embeddings[:N,:]
tcga_tsne = tsne_embeddings[N:,:]
#%%
plt.scatter(tcga_tsne[:,0], tcga_tsne[:,1], label='TCGA', alpha=0.3, edgecolors='black', linewidth=1)
plt.scatter(ccle_tsne[:,0], ccle_tsne[:,1], label='CCLE', alpha=0.3, edgecolors='black', linewidth=1)
plt.legend()
plt.xlabel('TSNE 1')
plt.ylabel('TSNE 2')
plt.title('TSNE Joint Normalized Log2p1')
plt.show()
# %%
print('Separately Normalized Distribution')
print('CCLE (min,max) values', ccle_normalized_expressions.min(),',', ccle_normalized_expressions.max())
print('TCGA (min,max) values', tcga_normalized_expressions.min(),',', tcga_normalized_expressions.max())
# %%
print('Joint Normalized Distribution')
print('CCLE (min,max) values', ccle_normalized_expressions.min(),',', ccle_normalized_expressions.max())
print('TCGA (min,max) values', tcga_normalized_expressions.min(),',', tcga_normalized_expressions.max())