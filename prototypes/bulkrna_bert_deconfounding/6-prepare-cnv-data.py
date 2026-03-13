import pandas as pd
import json
import numpy as np
import os
from tqdm import tqdm

# %%
# TCGA CNV prepration

sample_sheet = pd.read_csv(
    "storage/TCGA/PAN/copy_number_variation/cnv_sample_sheet.tsv", sep="\t"
)

rna_summary = pd.read_csv("storage/TCGA/PAN/rna_summary.csv", index_col=0)

# %%
gene_ids = None
gene_ids_without_version = None
cnv_data = None
failed_files = []
for idx, row in tqdm(sample_sheet.iterrows(), total=len(sample_sheet)):
    file_path = os.path.join(
        "storage/TCGA/PAN/copy_number_variation/data", row["File ID"], row["File Name"]
    )
    try:
        cnv_df = pd.read_csv(file_path, sep="\t")
    except Exception as e:
        print(e)
        failed_files.append(file_path)
        continue

    if gene_ids is None:
        gene_ids = cnv_df["gene_id"].values

    if cnv_data is None:
        cnv_data = np.zeros((len(sample_sheet), len(gene_ids)))

    cnv_data[idx, :] = cnv_df["copy_number"].values
# %%
cnv_summary = pd.DataFrame(data=cnv_data, columns=gene_ids)

sample_sheet.columns

cnv_summary["patient_id"] = sample_sheet["Case ID"].map(lambda x: x.split(",")[0])
cnv_summary["cancer_type"] = sample_sheet["Project ID"].apply(lambda x: x.split("-")[1])

cnv_summary.to_csv("storage/TCGA/PAN/cnv_summary.csv")
# %%
cnv_summary = pd.read_csv("storage/TCGA/PAN/cnv_summary.csv", index_col=0)

cnv_values = cnv_summary.iloc[:, :-2].values

bulkrna_sample = pd.read_csv("bulkrna_bert/data/tcga_sample.csv")
reference_gene_ids = bulkrna_sample.columns[:-1]
# %%

gene_ids = cnv_summary.columns[:-2]
gene_ids_without_dot = np.vectorize(lambda x: x.split(".")[0])(gene_ids)
cnv_data = np.zeros((cnv_values.shape[0], len(reference_gene_ids)))
for gene_idx, gene_id in tqdm(
    enumerate(reference_gene_ids), total=len(reference_gene_ids)
):
    indices = np.where(gene_ids_without_dot == gene_id)[0]
    if len(indices) == 0:
        print(f"{gene_id} has not been found.")
    if len(indices) > 1:
        index = pd.isna(cnv_values[:, indices]).sum(axis=0).argmin()
    else:
        index = indices[0]
    cnv_data[:, gene_idx] = cnv_values[:, index]
# %%
np.sort(np.unique(cnv_data[~pd.isna(cnv_data)]))

np.sort(np.unique(cnv_values[~pd.isna(cnv_values)]))
# %%

cnv_df = pd.DataFrame(cnv_data, columns=reference_gene_ids)
cnv_df.insert(0, "identifier", cnv_summary["patient_id"])

cnv_df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/cnv_bulkrna_bert_data.csv",
    index=False,
)

# %%
# CCLE CNV Prepration

cnv_df = pd.read_csv("storage/CCLE/OmicsCNGeneWGS.csv", index_col=0)

cnv_df.columns[5:].map(lambda x: x.split(" ")[0])
with open("storage/CCLE/entrez_id_to_ensemble_id.json") as f:
    entrez_id_to_ensemble_id_mapping = json.load(f)

gene_ids = cnv_df.columns[5:].map(
    lambda x: x if x.startswith("ENSG") else x.split()[1][1:-1]
)

gene_ids = np.vectorize(
    lambda x: x
    if x.startswith("ENSG")
    else entrez_id_to_ensemble_id_mapping.get(x, None)
)(gene_ids)

cnv_values = cnv_df.iloc[:, 5:].values
# %%
cnv_data = np.full((cnv_values.shape[0], len(reference_gene_ids)), np.nan)
for gene_idx, gene_id in tqdm(
    enumerate(reference_gene_ids), total=len(reference_gene_ids)
):
    indices = np.where(gene_ids == gene_id)[0]
    if len(indices) == 1:
        index = indices[0]
        cnv_data[:, gene_idx] = cnv_values[:, index]
    elif len(indices) > 1:
        print(f"found more than id for {gene_id}!!!")

cnv_dataframe = pd.DataFrame(cnv_data, columns=reference_gene_ids)

model_info = pd.read_csv("storage/CCLE/Model.csv")

identifiers = cnv_dataframe["model_id"].map(
    lambda x: model_info[model_info["ModelID"] == x]["SangerModelID"].item()
    if x in model_info["ModelID"].values
    else None
)

cnv_dataframe.insert(0, "model_id", cnv_df["ModelID"])
cnv_dataframe.insert(1, "sanger_id", identifiers)
cnv_dataframe.insert(2, "is_default", cnv_df["IsDefaultEntryForModel"])


cnv_dataframe

cnv_dataframe.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/cnv_bulkrna_bert_data.csv",
    index=False,
)
# %%
# prepare GDSC CNV

cnv_df = pd.read_csv("storage/GDSC/cnv/WES_pureCN_CNV_genes_20250207.csv")


reference_gene_ids = pd.read_csv("bulkrna_bert/data/tcga_sample.csv").columns[:-1]

model_ids = cnv_df["model_id"].unique()
gene_ids = cnv_df["ensembl_gene_id"].unique()

# %%
cnv_data = cnv_df.pivot(
    index="model_id", columns="ensembl_gene_id", values="cn_category"
).reindex(index=model_ids, columns=reference_gene_ids)


# Checking for duplicates since previous code has error
dups = cnv_df[cnv_df.duplicated(subset=["model_id", "ensembl_gene_id"], keep=False)]
print(
    dups.sort_values(["model_id", "ensembl_gene_id"])[
        ["ensembl_gene_id", "model_id", "cn_category"]
    ]
)


# since duplicates are related to NaN gene_ids + same (gene_id, model_id) with same cn_category we can:
cnv_df = cnv_df.dropna(subset=["ensembl_gene_id"])
cnv_df = cnv_df.drop_duplicates(subset=["model_id", "ensembl_gene_id", "cn_category"])

# Now we have different cn_category for same (gene_id, model_id) puff!
dups = cnv_df[cnv_df.duplicated(subset=["model_id", "ensembl_gene_id"], keep=False)]
print(
    dups.sort_values(["model_id", "ensembl_gene_id"])[
        ["ensembl_gene_id", "model_id", "cn_category"]
    ]
)

# first lets map to numberical values
mapping = {
    "DeepDeletion": -2,
    "Deletion": -2,
    "Loss": -1,
    "Neutral": 0,
    "Gain": 1,
    "Amplification": 2,
}

cnv_df["cn_numeric"] = cnv_df["cn_category"].map(mapping)


# now lets get the extreme event for each gene
def most_extreme(x):
    return x.iloc[np.argmax(np.abs(x))]


cnv_gene_level = (
    cnv_df.groupby(["model_id", "ensembl_gene_id"])["cn_numeric"]
    .apply(most_extreme)
    .reset_index()
)


# creating cnv_data again
cnv_data = cnv_gene_level.pivot(
    index="model_id", columns="ensembl_gene_id", values="cn_numeric"
).reindex(index=model_ids, columns=reference_gene_ids)

cnv_data = cnv_data.reset_index()
cnv_data = cnv_data.fillna(3)

cnv_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/cnv_bulkrna_bert_data.csv",
    index=False,
)
