import pandas as pd
import numpy as np

gdsc_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/cnv_bulkrna_bert_data.csv"
)


gdsc_cnv_matrix = gdsc_cnv_data.iloc[:, 1:].values

ccle_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/cnv_bulkrna_bert_data.csv"
)

ccle_cnv_matrix = ccle_cnv_data.iloc[:, 2:].values

ccle_cnv_matrix_values = ccle_cnv_matrix[~pd.isna(ccle_cnv_matrix)]

ccle_cnv_matrix_values.max()
ccle_cnv_matrix_values.min()
ccle_cnv_matrix_values.mean()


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


ccle_gistic_matrix = cn_to_gistic_ccle(ccle_cnv_matrix)
value_counts_with_ratio(ccle_gistic_matrix[ccle_gistic_matrix != 3])
value_counts_with_ratio(gdsc_cnv_matrix[gdsc_cnv_matrix != 3])


np.percentile(ccle_cnv_matrix_values, [1, 5, 25, 50, 75, 95, 99])


tcga_cnv_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/cnv_bulkrna_bert_data.csv"
)

tcga_cnv_matrix = tcga_cnv_data.iloc[:, 1:].values
tcga_cnv_matrix_values = tcga_cnv_matrix[~pd.isna(tcga_cnv_matrix)]
np.percentile(tcga_cnv_matrix_values, [1, 5, 25, 50, 75, 95, 99])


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


tcga_gistic_matrix = cn_to_gistic_tcga(tcga_cnv_matrix)
value_counts_with_ratio(tcga_gistic_matrix[tcga_gistic_matrix != 3])

tcga_cnv_data["identifier"].value_counts()

gdsc_cnv_data["identifier"].value_counts()

ccle_cnv_data["identifier"].value_counts()


# %%

ccle_raw_expression = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", index_col=0
)

a = ccle_raw_expression[["ModelID", "IsDefaultEntryForModel"]].apply(
    lambda x: x["ModelID"] + "_" + x["IsDefaultEntryForModel"], axis=1
)

ccle_raw_expression["ModelID"].value_counts()
ccle_raw_cnv = pd.read_csv("storage/CCLE/OmicsCNGeneWGS.csv", index_col=0)

ccle_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)
ccle_train_rna_data

ccle_train_rna_data[~ccle_train_rna_data["is_default"].isna()][
    "model_id"
].value_counts()

ccle_train_rna_data[ccle_train_rna_data["is_default"].isna()][
    "sanger_id"
].value_counts()

gdsc_rna_data = pd.read_csv(
    "storage/GDSC/rna_seq_passports/rnaseq_merged_rsem_tpm_20250922.csv"
)


ccle_train_rna_data
ccle_train_rna_data[ccle_train_rna_data["is_default"].isna()]
ccle_rna_data = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", index_col=0
)

a = ccle_train_rna_data[ccle_train_rna_data["sanger_id"] == "SIDM01003"]
(a.iloc[0, 3:].values - a.iloc[1, 3:].values).sum()
