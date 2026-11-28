import pandas as pd

data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_classification/warm_start/fold1/train.txt",
    sep="\t",
)

data

data.columns

a = (data["Label"] == 1).sum()
b = (data["Label"] == 0).sum()


a / b
