# %%
import pandas as pd
import numpy as np


# %%


def value_counts_with_ratio(arr):
    arr = arr.astype(np.int8).ravel()
    values, counts = np.unique(arr, return_counts=True)
    total = counts.sum()
    return {v: (c, c / total) for v, c in zip(values, counts)}


def cn_to_gistic_tcga(cn):
    """
    Convert absolute copy number to GISTIC-like discrete scores for TCGA
    -2: deep deletion
    -1: shallow deletion
     0: diploid/neutral
     1: gain
     2: high amplification
     3: mask for missing
    """
    gistic = np.full_like(cn, 3, dtype=np.int8)  # mask = 3

    valid = ~np.isnan(cn)

    gistic[(cn < 0.5) & valid] = -2
    gistic[(cn >= 0.5) & (cn < 1.5)] = -1
    gistic[(cn >= 1.5) & (cn < 2.5)] = 0
    gistic[(cn >= 2.5) & (cn < 4.5)] = 1
    gistic[(cn >= 4.5) & valid] = 2

    return gistic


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

# Process TCGA data
tcga_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/cnv_bulkrna_bert_data.csv"
)


tcga_gistic_data = cn_to_gistic_tcga(tcga_cnv_data.iloc[:, 1:].values)
identifiers = tcga_cnv_data["identifier"].values

tcga_train_identities = (
    pd.read_csv(
        "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv",
        usecols=["identifier"],
    )["identifier"]
    .map(lambda x: "-".join(x.split("-")[:-1]))
    .values
)

tcga_val_identities = (
    pd.read_csv(
        "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv",
        usecols=["identifier"],
    )["identifier"]
    .map(lambda x: "-".join(x.split("-")[:-1]))
    .values
)

tcga_test_identities = (
    pd.read_csv(
        "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv",
        usecols=["identifier"],
    )["identifier"]
    .map(lambda x: "-".join(x.split("-")[:-1]))
    .values
)

val_identities = sorted(list(set(tcga_val_identities).intersection(set(identifiers))))
test_identities = sorted(list(set(tcga_test_identities).intersection(set(identifiers))))

train_identities = sorted(
    list(set(identifiers) - set(val_identities) - set(test_identities))
)

len(set(train_identities).intersection(set(tcga_val_identities)))
len(set(train_identities).intersection(set(tcga_test_identities)))


def identities_to_indices(identities, identities_ref):
    return np.concatenate([np.where(identities_ref == x)[0] for x in identities])


val_indices = identities_to_indices(val_identities, identifiers)
test_indices = identities_to_indices(test_identities, identifiers)
train_indices = identities_to_indices(train_identities, identifiers)

print(val_indices.shape[0])
print(test_indices.shape[0])
print(train_indices.shape[0])
# %%

# healthy check
val_indices[0]
val_identities[0]
tcga_cnv_data.iloc[val_indices[0]]
# %%

val_df = pd.DataFrame(
    tcga_gistic_data[val_indices, :], columns=tcga_cnv_data.columns[1:]
)
test_df = pd.DataFrame(
    tcga_gistic_data[test_indices, :], columns=tcga_cnv_data.columns[1:]
)
train_df = pd.DataFrame(
    tcga_gistic_data[train_indices, :], columns=tcga_cnv_data.columns[1:]
)

val_df.insert(0, "identifier", val_identities)
test_df.insert(0, "identifier", test_identities)
train_df.insert(0, "identifier", train_identities)

val_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_cnv_data.csv", index=False
)
test_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_cnv_data.csv", index=False
)
train_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_cnv_data.csv", index=False
)
# %%

_gdsc_train_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_rna_data.csv",
    usecols=["identifier"],
)["identifier"].values
_gdsc_test_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_rna_data.csv",
    usecols=["identifier"],
)["identifier"].values
_gdsc_val_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_rna_data.csv",
    usecols=["identifier"],
)["identifier"].values

gdsc_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/cnv_bulkrna_bert_data.csv"
)

gdsc_gistic_data = gdsc_cnv_data.iloc[:, 1:].values

# gdsc_cnv_data.columns = ['identifier'] + list(gdsc_cnv_data.columns[1:])
# gdsc_cnv_data.to_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/cnv_bulkrna_bert_data.csv", index=False)

gdsc_identifiers = gdsc_cnv_data["identifier"].values

gdsc_val_identities = sorted(
    list(set(_gdsc_val_identities).intersection(set(gdsc_identifiers)))
)
gdsc_test_identities = sorted(
    list(set(_gdsc_test_identities).intersection(set(gdsc_identifiers)))
)


ccle_gistic_data = cn_to_gistic_ccle(ccle_cnv_data.iloc[:, 3:].values)

value_counts_with_ratio(ccle_gistic_data)


gdsc_val_indices = identities_to_indices(gdsc_val_identities, gdsc_identifiers)
gdsc_test_indices = identities_to_indices(gdsc_test_identities, gdsc_identifiers)

ccle_val_df = pd.DataFrame(
    ccle_gistic_data[ccle_val_indices, :], columns=ccle_cnv_data.columns[1:]
)
ccle_test_df = pd.DataFrame(
    ccle_gistic_data[ccle_test_indices, :], columns=ccle_cnv_data.columns[1:]
)

gdsc_val_df = pd.DataFrame(
    gdsc_gistic_data[gdsc_val_indices, :], columns=gdsc_cnv_data.columns[1:]
)
gdsc_test_df = pd.DataFrame(
    gdsc_gistic_data[gdsc_test_indices, :], columns=gdsc_cnv_data.columns[1:]
)

ccle_val_df.insert(0, "identifier", ccle_val_identities)
ccle_test_df.insert(0, "identifier", ccle_test_identities)

gdsc_val_df.insert(0, "identifier", gdsc_val_identities)
gdsc_test_df.insert(0, "identifier", gdsc_test_identities)


gdsc_val_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_cnv_data.csv", index=False
)
gdsc_test_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_cnv_data.csv", index=False
)


gdsc_train_identities = sorted(
    list(set(_gdsc_train_identities).intersection(gdsc_identifiers))
)

gdsc_train_indices = identities_to_indices(gdsc_train_identities, gdsc_identifiers)

gdsc_train_df = pd.DataFrame(
    gdsc_gistic_data[gdsc_train_indices, :], columns=gdsc_cnv_data.columns[1:]
)
gdsc_train_df.insert(0, "identifier", gdsc_train_identities)
gdsc_train_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_cnv_data.csv", index=False
)


# every thing that has remained from GDSC and CCLE goes to CCLE train cnv data

gdsc_remained_identities = sorted(
    list(
        set(gdsc_identifiers)
        - set(gdsc_train_identities)
        - set(gdsc_val_identities)
        - set(gdsc_test_identities)
    )
)

# %%

_ccle_train_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv",
    usecols=["model_id", "sanger_id", "is_default"],
)
_ccle_test_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv",
    usecols=["model_id", "sanger_id", "is_default"],
)
_ccle_val_identities = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv",
    usecols=["model_id", "sanger_id", "is_default"],
)

ccle_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/cnv_bulkrna_bert_data.csv"
)

_ccle_train_identities = (
    _ccle_train_identities["model_id"]
    .fillna(_ccle_train_identities["sanger_id"])
    .values
)
_ccle_val_identities = (
    _ccle_val_identities["model_id"].fillna(_ccle_val_identities["sanger_id"]).values
)
_ccle_test_identities = (
    _ccle_test_identities["model_id"].fillna(_ccle_test_identities["sanger_id"]).values
)

# %%

ccle_val_indices = []
ccle_test_indices = []
for idx, row in ccle_cnv_data.iterrows():
    if row["model_id"] in _ccle_val_identities:
        ccle_val_indices.append(idx)
    elif row["model_id"] in _ccle_test_identities:
        ccle_test_indices.append(idx)


# %%
ccle_train_indices = list(
    set(range(len(ccle_cnv_data))) - set(ccle_val_indices) - set(ccle_test_indices)
)
# %%
ccle_train_df = pd.DataFrame(
    ccle_gistic_data[ccle_train_indices, :], columns=ccle_cnv_data.columns[3:]
)
ccle_val_df = pd.DataFrame(
    ccle_gistic_data[ccle_val_indices, :], columns=ccle_cnv_data.columns[3:]
)
ccle_test_df = pd.DataFrame(
    ccle_gistic_data[ccle_test_indices, :], columns=ccle_cnv_data.columns[3:]
)

ccle_train_df = pd.concat(
    [ccle_cnv_data.iloc[ccle_train_indices, :3].reset_index(drop=True), ccle_train_df],
    axis=1,
)
ccle_val_df = pd.concat(
    [ccle_cnv_data.iloc[ccle_val_indices, :3].reset_index(drop=True), ccle_val_df],
    axis=1,
)
ccle_test_df = pd.concat(
    [ccle_cnv_data.iloc[ccle_test_indices, :3].reset_index(drop=True), ccle_test_df],
    axis=1,
)
# %%
ccle_val_indices = []
ccle_test_indices = []

for idx, row in gdsc_cnv_data.iterrows():
    if row["identifier"] in _ccle_val_identities:
        ccle_val_indices.append(idx)
    elif row["identifier"] in _ccle_test_identities:
        ccle_test_indices.append(idx)

len(ccle_val_indices)
len(ccle_test_indices)
# %%
