import torch
from collections import Counter


a = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/train_dataset.pt"
)

a.keys()

Counter(a["dataset_labels"].tolist())
