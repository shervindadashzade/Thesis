from re import L
from tqdm import tqdm
import pandas as pd
import json
import numpy as np

ccle_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)
ccle_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv"
)
ccle_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv"
)

# %%

ccle_rna_data = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", index_col=0
)
ccle_rna_data

with open("storage/CCLE/entrez_id_to_ensemble_id.json") as f:
    entrez_id_to_ensemble_id = json.load(f)


ccle_rna_data.columns = list(ccle_rna_data.columns[:5]) + list(
    map(
        lambda x: entrez_id_to_ensemble_id[x]
        if x in entrez_id_to_ensemble_id
        else None,
        list(map(lambda x: x.split()[1][1:-1], ccle_rna_data.columns[5:])),
    )
)

ccle_rna_data

reference_gene_ids = list(pd.read_csv("bulkrna_bert/data/tcga_sample.csv").columns[:-1])
gene_ids = np.array(list(ccle_rna_data.columns[5:]))

# %%
rna_data = ccle_rna_data.iloc[:, 5:].values
rna_matrix = np.zeros((ccle_rna_data.shape[0], len(reference_gene_ids)))

for idx, gene_id in enumerate(reference_gene_ids):
    gene_indices = np.where(gene_ids == gene_id)[0]
    if len(gene_indices) > 0:
        gene_idx = gene_indices[0]
        rna_matrix[:, idx] = rna_data[:, gene_idx]
# %%

ccle_rna_df = pd.DataFrame(rna_matrix, columns=reference_gene_ids)

ccle_rna_df.insert(0, "model_id", ccle_rna_data["ModelID"].values)
ccle_rna_df.insert(1, "is_default", ccle_rna_data["IsDefaultEntryForModel"].values)

ccle_model_info = pd.read_csv("storage/CCLE/Model.csv")
sanger_ids = ccle_rna_df["model_id"].map(
    lambda x: ccle_model_info[ccle_model_info["ModelID"] == x]["SangerModelID"].item()
)

ccle_rna_df.insert(1, "sanger_id", sanger_ids)
ccle_rna_df

rna_matrix.max()
ccle_train_rna_data.iloc[:, 3:].values.max()
gdsc_rna_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/rna_bulkrna_bert_data.csv"
)
# %%

gdsc_rna_df.columns = ["sanger_id"] + list(gdsc_rna_df.columns[1:])
gdsc_rna_df.insert(0, "model_id", np.full(len(gdsc_rna_df), np.nan))
gdsc_rna_df.insert(2, "is_default", np.full(len(gdsc_rna_df), np.nan))

all_rna_df = pd.concat([gdsc_rna_df, ccle_rna_df]).reset_index(drop=True)
all_rna_values = all_rna_df.iloc[:, 3:].values.astype(np.float64)
all_rna_meta_data = all_rna_df.iloc[:, :3]

# %%

indices = []
for idx, row in tqdm(ccle_train_rna_data.iterrows(), total=len(ccle_train_rna_data)):
    expression = row.iloc[3:].values
    diff_vector = np.linalg.norm(
        (all_rna_values - expression).astype(np.float32), axis=-1
    )
    num_min = (diff_vector < 1e-6).sum()
    if num_min == 1:
        indices.append(np.argmin(diff_vector))
    elif num_min > 1:
        print("hoom")
        break
    else:
        indices.append(None)

indices = np.array(indices)
# %%

ccle_train_rna_data = pd.concat(
    [
        all_rna_meta_data.iloc[indices].reset_index(drop=True),
        ccle_train_rna_data.iloc[:, 3:],
    ],
    axis=1,
)

ccle_train_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv", index=False
)

# %%

indices = []
for idx, row in tqdm(ccle_val_rna_data.iterrows(), total=len(ccle_val_rna_data)):
    expression = row.iloc[3:].values
    diff_vector = np.linalg.norm(
        (all_rna_values - expression).astype(np.float32), axis=-1
    )
    num_min = (diff_vector < 1e-6).sum()
    if num_min == 1:
        indices.append(np.argmin(diff_vector))
    elif num_min > 1:
        print("hoom")
        break
    else:
        indices.append(None)

indices = np.array(indices)
# %%

ccle_val_rna_data = pd.concat(
    [
        all_rna_meta_data.iloc[indices].reset_index(drop=True),
        ccle_val_rna_data.iloc[:, 3:],
    ],
    axis=1,
)

ccle_val_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv", index=False
)

# %%

indices = []
for idx, row in tqdm(ccle_test_rna_data.iterrows(), total=len(ccle_test_rna_data)):
    expression = row.iloc[3:].values
    diff_vector = np.linalg.norm(
        (all_rna_values - expression).astype(np.float32), axis=-1
    )
    num_min = (diff_vector < 1e-6).sum()
    if num_min == 1:
        indices.append(np.argmin(diff_vector))
    elif num_min > 1:
        print("hoom")
        break
    else:
        indices.append(None)

indices = np.array(indices)
# %%

ccle_test_rna_data = pd.concat(
    [
        all_rna_meta_data.iloc[indices].reset_index(drop=True),
        ccle_test_rna_data.iloc[:, 3:],
    ],
    axis=1,
)

ccle_test_rna_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv", index=False
)

# %%

ccle_train_rna_data["sanger_id"].value_counts()

ccle_train_rna_data[ccle_train_rna_data["sanger_id"] == "SIDM00306"]
