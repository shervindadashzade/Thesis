# %%
import math
from bulkrna_bert.constants import REPO
import pandas as pd
import os
import numpy as np
from bulkrna_bert.tokenizer import BinnedOmicTokenizer
import torch
from tqdm import tqdm
# %%

df = pd.read_csv("bulkrna_bert/data/tcga_sample.csv")
ref_gene_ids = df.columns[:-1]

tcga_sample_sheet = pd.read_csv("storage/TCGA/PAN/sample_sheet.tsv", sep="\t")

tcga_sample_sheet.columns
tcga_sample_sheet["Tissue Type"].value_counts()
tcga_sample_sheet = tcga_sample_sheet[
    [
        "File ID",
        "File Name",
        "Sample ID",
        "Project ID",
        "Tissue Type",
        "Tumor Descriptor",
    ]
]
tcga_sample_sheet.iloc[0, :]

tcga_sample_sheet["Sample ID"].map(lambda x: x.split("-")[-1][:-1]).value_counts()
tcga_sample_sheet["cancer_type"] = tcga_sample_sheet["Project ID"].map(
    lambda x: x.split("-")[1]
)
base_dir = "storage/TCGA/PAN/gene_expressions/data"

tcga_sample_sheet["path"] = tcga_sample_sheet.apply(
    lambda x: os.path.join(base_dir, x["File ID"], x["File Name"]), axis=1
)

# %%
mapping_id_to_name = None
gene_ids = None
expressions = None
for i, row in tqdm(tcga_sample_sheet.iterrows(), total=len(tcga_sample_sheet)):
    file_path = row["path"]
    gene_expression = pd.read_csv(file_path, sep="\t", header=1).iloc[4:, :][
        ["gene_id", "gene_name", "tpm_unstranded"]
    ]

    if mapping_id_to_name is None:
        mapping_id_to_name = (
            gene_expression[["gene_id", "gene_name"]]
            .set_index("gene_id")
            .to_dict()["gene_name"]
        )

    if gene_ids is None:
        gene_ids = gene_expression["gene_id"].tolist()

    if expressions is None:
        expressions = np.zeros((len(tcga_sample_sheet), len(gene_ids)))

    expressions[i, :] = gene_expression["tpm_unstranded"].values


expressions_df = pd.DataFrame(expressions, columns=gene_ids)

expressions_df["sample_id"] = tcga_sample_sheet["Sample ID"]
expressions_df["cancer_type"] = tcga_sample_sheet["cancer_type"]

expressions_df.to_csv("storage/TCGA/PAN/rna_summary.csv")

expressions_df = pd.read_csv("storage/TCGA/PAN/rna_summary.csv", index_col=0)
meta_data = expressions_df.iloc[:, -2:]
expressions_df = expressions_df.iloc[:, :-2]

gene_ids = expressions_df.columns.tolist()
gene_ids_without_dot = list(map(lambda x: x.split(".")[0], gene_ids))

# check integrity
len(ref_gene_ids)
a = set(ref_gene_ids) - set(gene_ids_without_dot)
len(a)  # len(a) = 0 so all the genes in reference are in our gene_ids as well
gene_ids_without_dot = np.array(gene_ids_without_dot)

# %%
tcga_all_expressions = np.zeros((expressions_df.shape[0], len(ref_gene_ids)))
for i, gene in tqdm(enumerate(ref_gene_ids), total=len(ref_gene_ids)):
    indices = np.where(gene_ids_without_dot == gene)[0]
    if len(indices) > 1:
        selected_index = indices[expressions_df.values[:, indices].sum(axis=0).argmax()]
    else:
        selected_index = indices[0]
    tcga_all_expressions[:, i] = expressions_df.values[:, selected_index]

tcga_all_expressions

(tcga_all_expressions.sum(axis=0) == 0).sum()
# %%

tcga_all = pd.DataFrame(tcga_all_expressions, columns=ref_gene_ids)
tcga_all["identifier"] = meta_data["sample_id"]
tcga_all["cancer_type"] = meta_data["cancer_type"]
tcga_all.to_csv("bulkrna_bert/data/tcga_all.csv")


tcga_data = pd.read_csv("bulkrna_bert/data/tcga_all.csv", index_col=0)

tcga_data["identifier"].value_counts()

identifiers = tcga_data["identifier"]

expressions = tcga_data.values[:, :-1].astype(np.float32)

expressions.max()

expressions_log10p1_transformed = np.log10(1 + expressions)

expressions_log10p1_transformed.max()

tokenizer = BinnedOmicTokenizer.from_pretrained(REPO)
tokenizer.normalization_factor = tokenizer.normalization_factor + 0.001

# %%
input_ids = tokenizer.batch_encode_plus(
    expressions_log10p1_transformed, return_tensors="pt"
)["input_ids"]

input_ids.max()

# %%
identifier_counts = tcga_data["identifier"].value_counts().to_dict()

train_ids = []
val_ids = []
test_ids = []

len(identifier_counts)
# %%
temp_identifier_counts = {}
for id, count in identifier_counts.items():
    if count > 1:
        train_ids.append(id)
    else:
        temp_identifier_counts[id] = count
# %%
len(temp_identifier_counts)

temp_identifiers = np.array(list(temp_identifier_counts.keys()))

N = len(temp_identifiers)
train_size = math.ceil(N * 0.8)
val_size = math.ceil(N * 0.1)
test_size = N - train_size - val_size

temp_identifiers = np.random.permutation(temp_identifiers)

train_set = temp_identifiers[:train_size]
val_set = temp_identifiers[train_size : train_size + val_size]
test_set = temp_identifiers[train_size + val_size :]


# %%
data = {
    "input_ids": input_ids,
    "identifiers": identifiers.tolist(),
}
# %%
data
torch.save(data, "bulkrna_bert/data/tcga_input_ids.pt")

(input_ids != 0).sum() - (input_ids == 0).sum()
