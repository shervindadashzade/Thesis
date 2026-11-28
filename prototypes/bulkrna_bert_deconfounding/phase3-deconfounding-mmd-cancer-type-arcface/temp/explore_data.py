import torch


train_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/train_dataset.pt"
)
val_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/val_dataset.pt"
)

# %%

train_data.keys()

val_data.keys()

# %%

"COREAD" in set(train_data["cancer_types"])


# %%
