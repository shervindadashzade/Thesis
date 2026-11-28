import torch
import os

base_dir = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data"
)

train_data = torch.load(os.path.join(base_dir, "train_dataset.pt"))
val_data = torch.load(os.path.join(base_dir, "val_dataset.pt"))
test_data = torch.load(os.path.join(base_dir, "test_dataset.pt"))

# %%

train_data.keys()

for key in train_data:
    print(key, type(train_data[key]))

# %%

all_data = {}

for key in train_data:
    for subset in [train_data, val_data, test_data]:
        if key in ["identifiers", "cancer_types"]:
            if key in all_data:
                all_data[key].extend(subset[key])
            else:
                all_data[key] = subset[key]
        else:
            if key in all_data:
                all_data[key] = torch.cat([all_data[key], subset[key]])
            else:
                all_data[key] = subset[key]

# %%

torch.save(all_data, os.path.join(base_dir, "all_dataset.pt"))
