# %%
import torch
from bulkrna_bert.mapping import cancer_type_mapping_ccle_to_tcga
import pandas as pd
import numpy as np
import torch
from bulkrna_bert.tokenizer import BinnedOmicTokenizer
from tqdm import tqdm
# %%


csv_path = "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"

df = pd.read_csv(csv_path, index_col=0)


# df = df[df["IsDefaultEntryForModel"] == "Yes"]

df["ModelID"].value_counts()

model_ids = df["ModelID"].tolist()

import mygene

mg = mygene.MyGeneInfo()

ccle_genes = df.columns[5:]


# %%
def get_ensemble_id(gene_id):
    ensemble_id = mg.query(gene_id, fields="ensembl.gene", species="human")["hits"][0][
        "ensembl"
    ]["gene"]
    return ensemble_id


# %%

ccle_gene_entrez_ids = list(map(lambda x: x.split()[1][1:-1], ccle_genes))

result = mg.querymany(
    ccle_gene_entrez_ids, scopes=["entrezgene"], fields="ensembl.gene", species="human"
)
# %%

entrez_id_to_ensemble_id = {}

for res in tqdm(result):
    entrez_id = res["query"]
    if "ensembl" in res:
        ensemble_id = res["ensembl"]
        if isinstance(ensemble_id, list):
            ensemble_id = ensemble_id[0]
        ensemble_id = ensemble_id["gene"]
        entrez_id_to_ensemble_id[entrez_id] = ensemble_id
    else:
        print("skipping the gene entrez_id=", entrez_id)
# %%
#
entrez_id_to_ensemble_id

ccle_gene_ids = list(
    map(
        lambda x: entrez_id_to_ensemble_id[x]
        if x in entrez_id_to_ensemble_id
        else None,
        ccle_gene_entrez_ids,
    )
)
# %%
len(ccle_gene_ids)
# %%
ref_gene_ids = pd.read_csv("bulkrna_bert/data/tcga_sample.csv").columns[:-1].tolist()
len(ref_gene_ids)

common_gene_ids = set(ref_gene_ids).intersection(set(ccle_gene_ids))

len(common_gene_ids)
# %%
expressions = np.zeros((len(model_ids), len(ref_gene_ids)))
ccle_expressions = df.iloc[:, 5:].values

for idx, gene_id in enumerate(ref_gene_ids):
    if gene_id in ccle_gene_ids:
        gene_idx = ccle_gene_ids.index(gene_id)
        expressions[:, idx] = ccle_expressions[:, gene_idx]
# %%

ccle_all = pd.DataFrame(expressions, columns=ref_gene_ids)
ccle_all["identifier"] = model_ids

model_info = pd.read_csv("storage/CCLE/Model.csv")
model_info.columns
model_info.iloc[0, :]

# check integrity
c = 0
for model_id in model_ids:
    if model_id not in model_info_model_ids:
        print(model_id)
        c += 1
        print(
            c
        )  # c=0 which means we have information about all CCLE models as well great!
# %%
# finding the mapping between CCLE Oncotree
model_info_model_ids = model_info["ModelID"].values
ccle_cancer_types = list(
    map(
        lambda x: model_info[model_info["ModelID"] == x]["OncotreeCode"].values[0],
        model_ids,
    )
)

tcga_based_cancer_types = list(
    map(
        lambda x: "UNKWN" if pd.isna(x) else cancer_type_mapping_ccle_to_tcga[x],
        ccle_cancer_types,
    )
)
# %%
tumor_types = list(
    map(
        lambda x: model_info[model_info["ModelID"] == x]["PrimaryOrMetastasis"].values[
            0
        ],
        model_ids,
    )
)
tumor_types = list(map(lambda x: "UNKWN" if pd.isna(x) else x, tumor_types))
ccle_all["cancer_type"] = tcga_based_cancer_types
ccle_all["tumor_type"] = tumor_types
ccle_all.to_csv("bulkrna_bert/data/ccle_all_log2p1.csv")
# %%
ccle_all = pd.read_csv("bulkrna_bert/data/ccle_all.csv", index_col=0)

expressions.max()
expressions_log10p1 = expressions / np.log2(10)

expressions_log10p1.max()

repo = "InstaDeepAI/BulkRNABert"
tokenizer = BinnedOmicTokenizer.from_pretrained(repo)
tokenizer.normalization_factor = tokenizer.normalization_factor + 0.001
# %%
expressions_log10p1.max()
inputs = tokenizer.batch_encode_plus(expressions_log10p1, return_tensors="pt")[
    "input_ids"
]

input_ids.max()


torch.save(input_ids, "bulkrna_bert/data/ccle_input_ids.pt")
