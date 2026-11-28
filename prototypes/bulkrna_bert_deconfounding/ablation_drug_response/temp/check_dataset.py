from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.dataset import (
    DrugResponseDataset,
)


dataset = DrugResponseDataset(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_classification/warm_start/fold1/train.txt"
)


dataset[0]
