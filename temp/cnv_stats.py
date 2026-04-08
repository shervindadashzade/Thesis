import pandas as pd
import numpy as np

# %%
tcga_cnv = pd.read_csv("storage/TCGA/PAN/cnv_summary.csv")

tcga_cnv

tcga_cnv.columns[:-2]
tcga_cnv["patient_id"].value_counts()

cnv_values = tcga_cnv.values[:, :-2]
cnv_values = cnv_values[~pd.isna(cnv_values)]

cnv_values.max()
cnv_values.min()
cnv_values.mean()

(pd.isna(tcga_cnv).sum(axis=0) == 10630).sum()

# %%
ccle_cnv = pd.read_csv("storage/CCLE/OmicsCNGeneWGS.csv", index_col=0)

ccle_cnv.columns

(pd.isna(ccle_cnv.iloc[:, 5:]).sum() == 1109).sum()

ccle_cnv["ModelID"].value_counts()

cnv_values = ccle_cnv.iloc[:, 5:].values

cnv_values = cnv_values[~pd.isna(cnv_values)]

cnv_values.max()
cnv_values.min()
cnv_values.mean()


def sample_id_to_patient_id(x):
    return "-".join(x.split("-")[:-1])


tcga_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv"
)

tcga_val_rna_data["patient_id"] = tcga_val_rna_data["identifier"].apply(
    sample_id_to_patient_id
)

tcga_val_rna_data["patient_id"].value_counts()

tcga_val_rna_values = tcga_val_rna_data.iloc[:, 1:-1].values
tcga_val_rna_values = np.log10(tcga_val_rna_values + 1)
tcga_val_rna_values.mean()
tcga_val_rna_values.max()
tcga_val_rna_values.std()

tcga_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv"
)

tcga_test_rna_data["patient_id"] = tcga_test_rna_data["identifier"].apply(
    sample_id_to_patient_id
)

tcga_test_rna_data["patient_id"].value_counts()

tcga_test_rna_testues = tcga_test_rna_data.iloc[:, 1:-1].values
tcga_test_rna_testues = np.log10(tcga_test_rna_testues + 1)
tcga_test_rna_testues.mean()
tcga_test_rna_testues.max()
tcga_test_rna_testues.std()


ccle_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)

ccle_train_data["identifier"] = ccle_train_data["model_id"].fillna(
    ccle_train_data["sanger_id"]
)
ccle_train_data["identifier"].value_counts()
ccle_train_values = ccle_train_data.iloc[:, 3:-1].values / np.log2(10)
ccle_train_values.mean()
ccle_train_values.max()
ccle_train_values.std()


ccle_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv"
)

ccle_val_data["identifier"] = ccle_val_data["model_id"].fillna(
    ccle_val_data["sanger_id"]
)
ccle_val_data["identifier"].value_counts()
ccle_val_values = ccle_val_data.iloc[:, 3:-1].values / np.log2(10)
ccle_val_values.mean()
ccle_val_values.max()
ccle_val_values.std()


ccle_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv"
)

ccle_test_data["identifier"] = ccle_test_data["model_id"].fillna(
    ccle_test_data["sanger_id"]
)
ccle_test_data["identifier"].value_counts()
ccle_test_values = ccle_test_data.iloc[:, 3:-1].values / np.log2(10)
ccle_test_values.mean()
ccle_test_values.max()
ccle_test_values.std()


gdsc_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_rna_data.csv"
)
gdsc_train_data.shape[0]
gdsc_train_data["identifier"].value_counts()

gdsc_train_values = gdsc_train_data.iloc[:, 1:].values
gdsc_train_values = gdsc_train_values / np.log2(10)
gdsc_train_values.mean()
gdsc_train_values.max()
gdsc_train_values.std()


gdsc_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_rna_data.csv"
)
gdsc_val_data.shape[0]
gdsc_val_data["identifier"].value_counts()

gdsc_val_values = gdsc_val_data.iloc[:, 1:].values
gdsc_val_values = gdsc_val_values / np.log2(10)
gdsc_val_values.mean()
gdsc_val_values.max()
gdsc_val_values.std()


gdsc_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_rna_data.csv"
)
gdsc_test_data.shape[0]
gdsc_test_data["identifier"].value_counts()

gdsc_test_values = gdsc_test_data.iloc[:, 1:].values
gdsc_test_values = gdsc_test_values / np.log2(10)
gdsc_test_values.mean()
gdsc_test_values.max()
gdsc_test_values.std()

# %%


def value_counts_with_ratio(arr):
    arr = arr.astype(np.int8).ravel()
    values, counts = np.unique(arr, return_counts=True)
    total = counts.sum()
    return {
        v.item(): (c.item(), (c / total).item() * 100) for v, c in zip(values, counts)
    }


# %%

tcga_cnv_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_cnv_data.csv"
)
tcga_cnv_train_data["identifier"].value_counts()
tcga_cnv_train_values = tcga_cnv_train_data.iloc[:, 1:].values

value_counts_with_ratio(tcga_cnv_train_values)

tcga_cnv_train_values = tcga_cnv_train_values[tcga_cnv_train_values != 3]
tcga_cnv_train_values.mean()
tcga_cnv_train_values.max()
tcga_cnv_train_values.std()

# %%

tcga_cnv_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_cnv_data.csv"
)
tcga_cnv_val_data["identifier"].value_counts()
tcga_cnv_val_values = tcga_cnv_val_data.iloc[:, 1:].values

value_counts_with_ratio(tcga_cnv_val_values)

tcga_cnv_val_values = tcga_cnv_val_values[tcga_cnv_val_values != 3]
tcga_cnv_val_values.mean()
tcga_cnv_val_values.max()
tcga_cnv_val_values.std()

# %%

tcga_cnv_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_cnv_data.csv"
)
tcga_cnv_test_data["identifier"].value_counts()
tcga_cnv_test_values = tcga_cnv_test_data.iloc[:, 1:].values


value_counts_with_ratio(tcga_cnv_test_values)

tcga_cnv_test_values = tcga_cnv_test_values[tcga_cnv_test_values != 3]
tcga_cnv_test_values.mean()
tcga_cnv_test_values.max()
tcga_cnv_test_values.std()

# %%

ccle_cnv_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_cnv_data.csv"
)
ccle_cnv_train_data["identifier"] = ccle_cnv_train_data["model_id"].fillna(
    ccle_cnv_train_data["sanger_id"]
)
ccle_cnv_train_data.shape[0]
ccle_cnv_train_data["identifier"].value_counts()
ccle_cnv_train_values = ccle_cnv_train_data.iloc[:, 3:-1].values

value_counts_with_ratio(ccle_cnv_train_values)

ccle_cnv_train_values = ccle_cnv_train_values[ccle_cnv_train_values != 3]
ccle_cnv_train_values.mean()
ccle_cnv_train_values.max()
ccle_cnv_train_values.std()

# %%

ccle_cnv_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_cnv_data.csv"
)
ccle_cnv_val_data["identifier"] = ccle_cnv_val_data["model_id"].fillna(
    ccle_cnv_val_data["sanger_id"]
)
ccle_cnv_val_data.shape[0]
ccle_cnv_val_data["identifier"].value_counts().shape[0]
ccle_cnv_val_values = ccle_cnv_val_data.iloc[:, 3:-1].values

value_counts_with_ratio(ccle_cnv_val_values)

ccle_cnv_val_values = ccle_cnv_val_values[ccle_cnv_val_values != 3]
ccle_cnv_val_values.mean()
ccle_cnv_val_values.max()
ccle_cnv_val_values.std()

# %%

ccle_cnv_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_cnv_data.csv"
)
ccle_cnv_test_data["identifier"] = ccle_cnv_test_data["model_id"].fillna(
    ccle_cnv_test_data["sanger_id"]
)
ccle_cnv_test_data.shape[0]
ccle_cnv_test_data["identifier"].value_counts().shape[0]
ccle_cnv_test_values = ccle_cnv_test_data.iloc[:, 3:-1].values

value_counts_with_ratio(ccle_cnv_test_values)

ccle_cnv_test_values = ccle_cnv_test_values[ccle_cnv_test_values != 3]
ccle_cnv_test_values.mean()
ccle_cnv_test_values.max()
ccle_cnv_test_values.std()

# %%

gdsc_train_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_cnv_data.csv"
)
gdsc_train_cnv_data["identifier"].value_counts().shape[0]
gdsc_train_cnv_values = gdsc_train_cnv_data.iloc[:, 1:].values

value_counts_with_ratio(gdsc_train_cnv_values)

gdsc_train_cnv_values = gdsc_train_cnv_values[gdsc_train_cnv_values != 3]
gdsc_train_cnv_values.mean()
gdsc_train_cnv_values.max()
gdsc_train_cnv_values.std()

# %%

gdsc_val_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_cnv_data.csv"
)
gdsc_val_cnv_data["identifier"].value_counts().shape[0]
gdsc_val_cnv_values = gdsc_val_cnv_data.iloc[:, 1:].values

value_counts_with_ratio(gdsc_val_cnv_values)

gdsc_val_cnv_values = gdsc_val_cnv_values[gdsc_val_cnv_values != 3]
gdsc_val_cnv_values.mean()
gdsc_val_cnv_values.max()
gdsc_val_cnv_values.std()

# %%

gdsc_test_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_cnv_data.csv"
)

gdsc_test_cnv_data["identifier"].value_counts().shape[0]
gdsc_test_cnv_values = gdsc_test_cnv_data.iloc[:, 1:].values

value_counts_with_ratio(gdsc_test_cnv_values)

gdsc_test_cnv_values = gdsc_test_cnv_values[gdsc_test_cnv_values != 3]
gdsc_test_cnv_values.mean()
gdsc_test_cnv_values.max()
gdsc_test_cnv_values.std()
