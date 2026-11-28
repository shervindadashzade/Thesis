from torch.utils.data import DataLoader
from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.dataset import (
    DrugResponseDataset,
)


reg_dataset = DrugResponseDataset(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_regression/warm_start/fold1/train.txt"
)
bin_dataset = DrugResponseDataset(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_classification/cold_cell/fold1/train.txt"
)

reg_dataset[0]
bin_dataset[0]


loader = DataLoader(reg_dataset, batch_size=4)

# %%

for batch in loader:
    break
