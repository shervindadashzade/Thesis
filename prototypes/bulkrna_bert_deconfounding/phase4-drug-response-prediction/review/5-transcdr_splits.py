import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import os
import torch


gdsc = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")

cosmic_id_to_sanger_id_map = {}
for idx, row in tqdm(
    gdsc[["COSMIC_ID", "SANGER_MODEL_ID"]].iterrows(), total=len(gdsc)
):
    cosmic_id_to_sanger_id_map[row["COSMIC_ID"]] = row["SANGER_MODEL_ID"]

drugs = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs_id_to_embeddings.pt"
)

molecular_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/molecular_data.pt"
)


def convert_from_transcdr(subset_path):
    subset_split = pd.read_csv(subset_path, sep="\t")

    cosmic_ids = subset_split["COSMIC_ID"].unique().astype(np.int32).tolist()

    dataset = []

    for cosmic_id in tqdm(cosmic_ids):
        sample = {}
        try:
            sanger_id = cosmic_id_to_sanger_id_map[cosmic_id]
        except:
            print(cosmic_id)
            continue
        interactions = subset_split[subset_split["COSMIC_ID"] == cosmic_id]
        _drug_ids = interactions["drug_id"].tolist()
        ic50_values = interactions["lnIC50"].values
        drugs_embeddings = []
        drugs_ids = []
        for drug_id in _drug_ids:
            try:
                drugs_embeddings.append(drugs[drug_id].reshape(1, -1))
                drugs_ids.append(drug_id)
            except:
                print(drug_id)
                continue

        sample["sanger_id"] = sanger_id
        sample["ic50"] = torch.from_numpy(ic50_values).to(torch.float32)
        sample["cosmic_id"] = cosmic_id
        sample["drug_ids"] = drugs_ids
        sample["drugs_embeddings"] = torch.vstack(drugs_embeddings)
        try:
            idx = molecular_data["identifiers"].index(sanger_id)
        except:
            continue
        sample["rna_input_ids"] = molecular_data["rna_input_ids"][idx]
        sample["cnv_input_ids"] = molecular_data["cnv_input_ids"][idx]
        dataset.append(sample)
    return dataset


# %%


base_dir_transcdr = "storage/transcdr/warm_start/CV10/fold1"
train_dataset = convert_from_transcdr(os.path.join(base_dir_transcdr, "train.txt"))
val_dataset = convert_from_transcdr(os.path.join(base_dir_transcdr, "val.txt"))
test_dataset = convert_from_transcdr(os.path.join(base_dir_transcdr, "test.txt"))

torch.save(
    train_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/train.pt",
)
torch.save(
    val_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/val.pt",
)
torch.save(
    test_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/test.pt",
)
