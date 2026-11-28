import torch
import os


base_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data"
)

train_data = torch.load(os.path.join(base_path, "train_dataset.pt"))
val_data = torch.load(os.path.join(base_path, "val_dataset.pt"))
test_data = torch.load(os.path.join(base_path, "test_dataset.pt"))


# %%

train_data.keys()

val_data.keys()
