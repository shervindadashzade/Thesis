import numpy as np
import pandas as pd

ccle_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)
ccle_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv"
)
ccle_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv"
)

ccle_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/cnv_bulkrna_bert_data.csv"
)
gdsc_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/cnv_bulkrna_bert_data.csv"
)


# %%


def value_counts_with_ratio(arr):
    arr = arr.astype(np.int8).ravel()
    values, counts = np.unique(arr, return_counts=True)
    total = counts.sum()
    return {v: (c, c / total) for v, c in zip(values, counts)}


def cn_to_gistic_ccle(cn):
    gistic = np.full_like(cn, 3, dtype=np.int8)
    valid = ~np.isnan(cn)

    gistic[(cn < 0.6) & valid] = -2
    gistic[(cn >= 0.6) & (cn < 0.85)] = -1
    gistic[(cn >= 0.85) & (cn < 1.15)] = 0
    gistic[(cn >= 1.15) & (cn < 1.6)] = 1
    gistic[(cn >= 1.6)] = 2

    return gistic


# %%

ccle_gistic_data = cn_to_gistic_ccle(ccle_cnv_data.iloc[:, 3:].values)
ccle_gistic_data

value_counts_with_ratio(ccle_gistic_data)

value_counts_with_ratio(gdsc_cnv_data.iloc[:, 1:].values)
# %%

gdsc_cnv_data.columns = ["sanger_id"] + list(gdsc_cnv_data.columns[1:])
gdsc_cnv_data.insert(0, "model_id", np.full(len(gdsc_cnv_data), np.nan))
gdsc_cnv_data.insert(2, "is_default", np.full(len(gdsc_cnv_data), np.nan))

ccle_cnv_data.iloc[:, 3:] = ccle_gistic_data

all_cnv_data = pd.concat([gdsc_cnv_data, ccle_cnv_data]).reset_index(drop=True)

identifiers = all_cnv_data.apply(
    lambda x: f"{x['model_id']}_{x['sanger_id']}_{x['is_default']}", axis=1
).values

# %%

val_indices = []
for _, row in ccle_val_rna_data.iterrows():
    identifier = f"{row['model_id']}_{row['sanger_id']}_{row['is_default']}"
    idx = np.where(identifiers == identifier)[0]
    if len(idx) == 0:
        print(f"identifier {identifier} has not been found!")
    elif len(idx) == 1:
        val_indices.append(idx.item())

# %%

test_indices = []
for _, row in ccle_test_rna_data.iterrows():
    identifier = f"{row['model_id']}_{row['sanger_id']}_{row['is_default']}"
    idx = np.where(identifiers == identifier)[0]
    if len(idx) == 0:
        print(f"identifier {identifier} has not been found!")
    elif len(idx) == 1:
        test_indices.append(idx.item())
# %%

train_indices = []
for _, row in ccle_train_rna_data.iterrows():
    identifier = f"{row['model_id']}_{row['sanger_id']}_{row['is_default']}"
    idx = np.where(identifiers == identifier)[0]
    if len(idx) == 0:
        print(f"identifier {identifier} has not been found!")
    elif len(idx) == 1:
        train_indices.append(idx.item())
# %%

ccle_train_cnv_df = all_cnv_data.iloc[train_indices, :].reset_index(drop=True)
ccle_val_cnv_df = all_cnv_data.iloc[val_indices, :].reset_index(drop=True)
ccle_test_cnv_df = all_cnv_data.iloc[test_indices, :].reset_index(drop=True)

ccle_train_cnv_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_cnv_data.csv", index=False
)
ccle_val_cnv_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_cnv_data.csv", index=False
)
ccle_test_cnv_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_cnv_data.csv", index=False
)
