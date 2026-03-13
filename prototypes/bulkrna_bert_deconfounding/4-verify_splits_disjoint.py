import pandas as pd
import numpy as np
import os

data_path = "prototypes/bulkrna_bert_deconfounding/data"

# verify TCGA
tcga_train_df = pd.read_csv(os.path.join(data_path, "TCGA", "train_rna_data.csv"))
tcga_val_df = pd.read_csv(os.path.join(data_path, "TCGA", "val_rna_data.csv"))
tcga_test_df = pd.read_csv(os.path.join(data_path, "TCGA", "test_rna_data.csv"))

train_patients = set(
    tcga_train_df["identifier"].apply(lambda x: "-".join(x.split("-")[:-1])).values
)
val_patients = set(
    tcga_val_df["identifier"].apply(lambda x: "-".join(x.split("-")[:-1])).values
)
test_patients = set(
    tcga_test_df["identifier"].apply(lambda x: "-".join(x.split("-")[:-1])).values
)

print(len(train_patients & val_patients))  # 0
print(len(train_patients & test_patients))  # 0
print(len(val_patients & test_patients))  # 0
# So, there is no common patient between sets.

# verify CCLE and GDSC
ccle_train_df = pd.read_csv(os.path.join(data_path, "CCLE", "train_rna_data.csv"))
ccle_val_df = pd.read_csv(os.path.join(data_path, "CCLE", "val_rna_data.csv"))
ccle_test_df = pd.read_csv(os.path.join(data_path, "CCLE", "test_rna_data.csv"))

gdsc_train_df = pd.read_csv(os.path.join(data_path, "GDSC", "train_rna_data.csv"))
gdsc_val_df = pd.read_csv(os.path.join(data_path, "GDSC", "val_rna_data.csv"))
gdsc_test_df = pd.read_csv(os.path.join(data_path, "GDSC", "test_rna_data.csv"))


ccle_train_sanger_ids = set(ccle_train_df["sanger_id"].values)
ccle_val_sanger_ids = set(ccle_val_df["sanger_id"].values)
ccle_test_sanger_ids = set(ccle_test_df["sanger_id"].values)

gdsc_train_sanger_ids = set(gdsc_train_df["identifier"].values)
gdsc_val_sanger_ids = set(gdsc_val_df["identifier"].values)
gdsc_test_sanger_ids = set(gdsc_test_df["identifier"].values)

# there is no overlap between CCLE diferent sets
print(len(ccle_train_sanger_ids & ccle_val_sanger_ids))  # 0
print(len(ccle_train_sanger_ids & ccle_test_sanger_ids))  # 0
print(len(ccle_val_sanger_ids & ccle_test_sanger_ids))  # 0

# checking for overlap between CCLE and GDSC
print(len(ccle_train_sanger_ids & gdsc_train_sanger_ids))  # 490
print(len(ccle_train_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_train_sanger_ids & gdsc_test_sanger_ids))  # 0

print(len(ccle_val_sanger_ids & gdsc_train_sanger_ids))  # 39
print(len(ccle_val_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_val_sanger_ids & gdsc_test_sanger_ids))  # 0

print(len(ccle_test_sanger_ids & gdsc_train_sanger_ids))  # 43
print(len(ccle_test_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_test_sanger_ids & gdsc_test_sanger_ids))  # 0

# Based on the inductive strategy I should move all the commons ccle_val & gdsc_* and ccle_test & gdsc_* to train of ccle

sanger_ids_to_move_to_ccle_train = []
sanger_ids_to_move_to_ccle_train.extend(ccle_val_sanger_ids & gdsc_train_sanger_ids)
sanger_ids_to_move_to_ccle_train.extend(ccle_test_sanger_ids & gdsc_train_sanger_ids)

sanger_ids_to_move_to_ccle_train = set(sanger_ids_to_move_to_ccle_train)

ccle_val_df_move_to_train = ccle_val_df[
    ccle_val_df["identifier"].isin(sanger_ids_to_move_to_ccle_train)
]
ccle_test_df_move_to_train = ccle_test_df[
    ccle_test_df["identifier"].isin(sanger_ids_to_move_to_ccle_train)
]

ccle_train_df_new = pd.concat(
    [ccle_val_df_move_to_train, ccle_test_df_move_to_train, ccle_train_df]
)

ccle_val_df = ccle_val_df[
    ~ccle_val_df["identifier"].isin(sanger_ids_to_move_to_ccle_train)
]
ccle_test_df = ccle_test_df[
    ~ccle_test_df["identifier"].isin(sanger_ids_to_move_to_ccle_train)
]

ccle_train_df_new.to_csv(os.path.join(data_path, "CCLE", "train_rna_data.csv"))
ccle_val_df.to_csv(os.path.join(data_path, "CCLE", "val_rna_data.csv"))
ccle_test_df.to_csv(os.path.join(data_path, "CCLE", "test_rna_data.csv"))
# %%
# now lets test again

ccle_train_df = pd.read_csv(os.path.join(data_path, "CCLE", "train_rna_data.csv"))
ccle_val_df = pd.read_csv(os.path.join(data_path, "CCLE", "val_rna_data.csv"))
ccle_test_df = pd.read_csv(os.path.join(data_path, "CCLE", "test_rna_data.csv"))

gdsc_train_df = pd.read_csv(os.path.join(data_path, "GDSC", "train_rna_data.csv"))
gdsc_val_df = pd.read_csv(os.path.join(data_path, "GDSC", "val_rna_data.csv"))
gdsc_test_df = pd.read_csv(os.path.join(data_path, "GDSC", "test_rna_data.csv"))


ccle_train_sanger_ids = set(ccle_train_df["identifier"].values)
ccle_val_sanger_ids = set(ccle_val_df["identifier"].values)
ccle_test_sanger_ids = set(ccle_test_df["identifier"].values)

gdsc_train_sanger_ids = set(gdsc_train_df["identifier"].values)
gdsc_val_sanger_ids = set(gdsc_val_df["identifier"].values)
gdsc_test_sanger_ids = set(gdsc_test_df["identifier"].values)

# there is no overlap between CCLE diferent sets
print(len(ccle_train_sanger_ids & ccle_val_sanger_ids))  # 0
print(len(ccle_train_sanger_ids & ccle_test_sanger_ids))  # 0
print(len(ccle_val_sanger_ids & ccle_test_sanger_ids))  # 0

# checking for overlap between CCLE and GDSC
print(len(ccle_train_sanger_ids & gdsc_train_sanger_ids))  # 572
print(len(ccle_train_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_train_sanger_ids & gdsc_test_sanger_ids))  # 0

print(len(ccle_val_sanger_ids & gdsc_train_sanger_ids))  # 0
print(len(ccle_val_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_val_sanger_ids & gdsc_test_sanger_ids))  # 0

print(len(ccle_test_sanger_ids & gdsc_train_sanger_ids))  # 0
print(len(ccle_test_sanger_ids & gdsc_val_sanger_ids))  # 0
print(len(ccle_test_sanger_ids & gdsc_test_sanger_ids))  # 0
