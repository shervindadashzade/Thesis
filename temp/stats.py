import pandas as pd
import numpy as np
import os
# %%

ccle_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/rna_bulkrna_bert_data.csv"
)
ccle_data["model_id"].nunique()
# %%

gdsc1_data = pd.read_excel("storage/GDSC/GDSC1.xlsx")

gdsc1_data

gdsc1_data.columns
gdsc1_data["CELL_LINE_NAME"].nunique()
gdsc1_data["DRUG_NAME"].nunique()
gdsc1_data

# %%

gdsc2_data = pd.read_excel("storage/GDSC/GDSC2.xlsx")

gdsc1_data

gdsc2_data.columns
gdsc2_data["CELL_LINE_NAME"].nunique()
gdsc2_data["DRUG_ID"].nunique()
gdsc2_data

# %%
tcga_train_rna = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)
tcga_val_rna = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv"
)
tcga_test_rna = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv"
)
# %%
tcga_train_rna["patient_ids"] = tcga_train_rna["identifier"].apply(
    lambda x: "-".join(x.split("-")[:-1])
)

tcga_val_rna["patient_ids"] = tcga_val_rna["identifier"].apply(
    lambda x: "-".join(x.split("-")[:-1])
)

tcga_test_rna["patient_ids"] = tcga_test_rna["identifier"].apply(
    lambda x: "-".join(x.split("-")[:-1])
)
# %%
tcga_train_rna["patient_ids"].nunique()
tcga_val_rna["patient_ids"].nunique()
tcga_test_rna["patient_ids"].nunique()


tcga_train_rna[tcga_train_rna["patient_ids"] == "TCGA-19-4065"]

tcga_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv"
)

# %%
tcga_meta_data[tcga_meta_data["identifier"] == "TCGA-06-0211-01A"]
tcga_meta_data[tcga_meta_data["identifier"] == "TCGA-A4-7828-01A"]
tcga_meta_data[tcga_meta_data["identifier"] == "TCGA-19-4065-01A"]
tcga_meta_data[tcga_meta_data["identifier"] == "TCGA-A4-7828-01A"]
# %%
gdsc2_dataset = pd.read_excel("storage/GDSC/GDSC2.xlsx")
gdsc2_dataset.columns
gdsc2_dataset["SANGER_MODEL_ID"].nunique()
gdsc2_sanger_ids = set(gdsc2_dataset["SANGER_MODEL_ID"].values)

passport_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/passport_rna_data.csv"
)

passport_sanger_ids = set(passport_rna_data["sanger_id"].values)

ccle_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/rna_bulkrna_bert_data.csv"
)

ccle_rna_data

pd.isna(ccle_rna_data["identifier"]).sum()
ccle_sanger_ids = set(
    ccle_rna_data[~pd.isna(ccle_rna_data["identifier"])]["identifier"].values
)

intersection_of_all = ccle_sanger_ids.intersection(gdsc2_sanger_ids).intersection(
    passport_sanger_ids
)
len(intersection_of_all)

intersect_gdsc_passport = (
    gdsc2_sanger_ids.intersection(passport_sanger_ids) - intersection_of_all
)
len(intersect_gdsc_passport)

intersect_gdsc_ccle = (
    gdsc2_sanger_ids.intersection(ccle_sanger_ids) - intersection_of_all
)
len(intersect_gdsc_ccle)

len(gdsc2_sanger_ids) - 1 - 714 - 203

intesect_ccle_passport = (
    passport_sanger_ids.intersection(ccle_sanger_ids) - intersection_of_all
)
len(intesect_ccle_passport)
len(ccle_sanger_ids) - 1 - 714 - 168

len(passport_sanger_ids) - 168 - 714 - 203
