import torch
import os
from tqdm import tqdm


train_subset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/train.pt"
)
val_subset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/val.pt"
)
test_subset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/test.pt"
)
# %%

cosmic_id_to_omics = {}

train_dataset = []
for sample in tqdm(train_subset):
    cosmic_id = sample["cosmic_id"]
    for drug_id, ic50 in zip(sample["drug_ids"], sample["ic50"].tolist()):
        train_dataset.append({"cosmic_id": cosmic_id, "drug_id": drug_id, "ic50": ic50})

    if cosmic_id in cosmic_id_to_omics:
        continue
    else:
        cosmic_id_to_omics[cosmic_id] = {
            "rna_input_ids": sample["rna_input_ids"],
            "cnv_input_ids": sample["cnv_input_ids"],
        }


val_dataset = []
for sample in tqdm(val_subset):
    cosmic_id = sample["cosmic_id"]
    for drug_id, ic50 in zip(sample["drug_ids"], sample["ic50"].tolist()):
        val_dataset.append({"cosmic_id": cosmic_id, "drug_id": drug_id, "ic50": ic50})

    if cosmic_id in cosmic_id_to_omics:
        continue
    else:
        cosmic_id_to_omics[cosmic_id] = {
            "rna_input_ids": sample["rna_input_ids"],
            "cnv_input_ids": sample["cnv_input_ids"],
        }

test_dataset = []
for sample in tqdm(test_subset):
    cosmic_id = sample["cosmic_id"]
    for drug_id, ic50 in zip(sample["drug_ids"], sample["ic50"].tolist()):
        test_dataset.append({"cosmic_id": cosmic_id, "drug_id": drug_id, "ic50": ic50})

    if cosmic_id in cosmic_id_to_omics:
        continue
    else:
        cosmic_id_to_omics[cosmic_id] = {
            "rna_input_ids": sample["rna_input_ids"],
            "cnv_input_ids": sample["cnv_input_ids"],
        }
# %%
torch.save(
    cosmic_id_to_omics,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/cosmic_id_to_omics.pt",
)
# %%
base_dir = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start_new_format"
torch.save(train_dataset, os.path.join(base_dir, "train.pt"))
torch.save(val_dataset, os.path.join(base_dir, "val.pt"))
torch.save(test_dataset, os.path.join(base_dir, "test.pt"))
