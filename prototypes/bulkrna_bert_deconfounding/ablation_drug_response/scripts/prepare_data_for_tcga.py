import pandas as pd


train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_regression/warm_start/fold6/train.txt",
    sep="\t",
)
val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_regression/warm_start/fold6/val.txt",
    sep="\t",
)
test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_regression/warm_start/fold6/test.txt",
    sep="\t",
)


new_train_data = pd.concat([train_data, val_data])

new_train_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/final_train/train.txt",
    sep="\t",
    index=False,
)

test_data.to_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/final_train/val.txt",
    sep="\t",
    index=False,
)
