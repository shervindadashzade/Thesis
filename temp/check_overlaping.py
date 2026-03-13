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

ccle_train_rna_data
ccle_val_rna_data
ccle_test_rna_data


ccle_train_rna_data["model_id"].isna().sum()
ccle_val_rna_data["model_id"].isna().sum()
ccle_test_rna_data["model_id"].isna().sum()

ccle_val_rna_data[ccle_val_rna_data["model_id"].isna()]


gdsc_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/rna_bulkrna_bert_data.csv"
)

gdsc_rna_data["identifier"].value_counts()

ccle_train_rna_data[ccle_train_rna_data["model_id"].isna()]["sanger_id"].value_counts()
ccle_val_rna_data[ccle_val_rna_data["model_id"].isna()]["sanger_id"].value_counts()
ccle_test_rna_data[ccle_test_rna_data["model_id"].isna()]["sanger_id"].value_counts()


gdsc_rna_data["identifier"].isin(ccle_val_rna_data["sanger_id"]).sum()

ccle_cnv_data = pd.read_csv("")
