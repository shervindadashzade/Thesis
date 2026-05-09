import torch

train_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/train_dataset.pt"
)

val_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/val_dataset.pt"
)

(train_dataset["dataset_labels"] == 0).sum()
(train_dataset["dataset_labels"] == 1).sum()

(val_dataset["dataset_labels"] == 0).sum()
(val_dataset["dataset_labels"] == 1).sum()
