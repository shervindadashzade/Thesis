import torch
from tqdm import tqdm

datasets = [
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/train_dataset.pt",
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/val_dataset.pt",
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/test_dataset.pt",
]
for path in tqdm(datasets):
    dataset = torch.load(path)
    indices = torch.where(dataset["dataset_labels"] == 3)[0]
    dataset["dataset_labels"][indices] = 2
    torch.save(dataset, path)
# %%
