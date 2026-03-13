import pandas as pd
import json
from tqdm import tqdm
import os
import numpy as np
import mygene

data_path = "prototypes/bulkrna_bert_deconfounding/data"

# prepare the GDSC dataset

## in GDSC only keeping the sanger ids that are also in passport datasets
gdsc_dataset = pd.read_excel("storage/GDSC/GDSC2.xlsx")


sanger_ids_in_gdsc = list(set(gdsc_dataset["SANGER_MODEL_ID"]))

passport_rna_data = pd.read_csv(
    "storage/GDSC/rna_seq_passports/rnaseq_merged_rsem_tpm_20250922.csv"
)

sanger_ids_in_passport = list(set(passport_rna_data.columns[3:]))

common_sanger_ids = list(
    set(sanger_ids_in_passport).intersection(set(sanger_ids_in_gdsc))
)

len(common_sanger_ids)  # 944 means: 97.45% cover up
# %%

filtered_gdsc_dataset = gdsc_dataset[
    gdsc_dataset["SANGER_MODEL_ID"].isin(common_sanger_ids)
]


filtered_gdsc_dataset.to_csv(os.path.join(data_path, "GDSC", "GDSC2.csv"), index=False)

# prepare passport rna data

# rows are genes, columns are cell lines
passport_expressions = passport_rna_data.iloc[3:, 3:].values.astype(np.float32)
passport_expressions = np.nan_to_num(passport_expressions, nan=0)

passport_ensemble_gene_ids = passport_rna_data.iloc[3:, 1].values

sanger_ids_in_passport = list(passport_rna_data.columns[3:])

passport_expressions_df = pd.DataFrame(
    passport_expressions.T, columns=passport_ensemble_gene_ids
)
passport_expressions_df.insert(0, "sanger_id", sanger_ids_in_passport)

passport_expressions_df

passport_expressions_df.to_csv(
    os.path.join(data_path, "GDSC", "passport_rna_data.csv"), index=False
)

# prepare CCLE rna data

ccle_rna_data = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv", index_col=0
)

# %%
"""
Since ccle_rna_data only has gene symbols (around 19k genes) and the passport has both (around 41k),
here I try to see if can I find the mapping for genes symbol to ensembl id
result --> it does not work, its better to use entrez ids and convert it to ensemble ids
sicnce there are duplicated gene symbols in CCLE
"""

ccle_gene_entrezid = list(map(lambda x: x.split()[1][1:-1], ccle_rna_data.columns[5:]))
mg = mygene.MyGeneInfo()
result = mg.querymany(
    ccle_gene_entrezid, scopes=["entrezgene"], fields="ensembl.gene", species="human"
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

with open("storage/CCLE/entrez_id_to_ensemble_id.json", "w") as f:
    json.dump(entrez_id_to_ensemble_id, f)

ccle_expressions = np.zeros((len(ccle_model_ids), len(entrez_id_to_ensemble_id)))

ccle_rna_data_values = ccle_rna_data.iloc[:, 5:].values

# %%
ccle_gene_ensemble_ids = []
for i, (gene_entrez_id, gene_ensemble_id) in enumerate(
    entrez_id_to_ensemble_id.items()
):
    print(gene_entrez_id, gene_ensemble_id)
    gene_idx = ccle_gene_entrezid.index(gene_entrez_id)
    ccle_expressions[:, i] = ccle_rna_data_values[:, gene_idx]
    ccle_gene_ensemble_ids.append(gene_ensemble_id)
# %%
# constructing CCLE dataset
ccle_model_info = pd.read_csv("storage/CCLE/Model.csv")

# %%
ccle_model_id_to_sanger_id = {}
for mapping in ccle_model_info[["ModelID", "SangerModelID"]].values:
    key, value = mapping
    if not pd.isna(value):
        ccle_model_id_to_sanger_id[key] = value
# %%
ccle_model_ids = ccle_rna_data["ModelID"].values
ccle_sanger_ids = list(map(lambda x: ccle_model_id_to_sanger_id.get(x), ccle_model_ids))

ccle_rna_data_df = pd.DataFrame(ccle_expressions, columns=ccle_gene_ensemble_ids)
ccle_rna_data_df.insert(0, "identifier", ccle_sanger_ids)
ccle_rna_data_df.insert(0, "model_id", ccle_model_ids)
ccle_rna_data_df.to_csv(os.path.join(data_path, "CCLE", "rna_data.csv"), index=False)

# Prepare the TCGA data, copying from my previous bulkrna_bert trying to here
tcga_rna_data = pd.read_csv("storage/TCGA/PAN/rna_summary.csv", index_col=0)

tcga_rna_data = tcga_rna_data.drop("cancer_type", axis=1)
cols = ["sample_id"] + list(tcga_rna_data.columns[:-1])
tcga_rna_data = tcga_rna_data[cols]
cols[0] = "identifier"
tcga_rna_data.columns = cols
tcga_rna_data.to_csv(os.path.join(data_path, "TCGA", "rna_data.csv"), index=False)
