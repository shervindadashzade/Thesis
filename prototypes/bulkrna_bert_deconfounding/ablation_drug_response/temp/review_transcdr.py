import os
import torch
from tqdm import tqdm
import pandas as pd


train_split = pd.read_csv("storage/transcdr/warm_start/CV10/fold1/train.txt", sep="\t")
val_split = pd.read_csv("storage/transcdr/warm_start/CV10/fold1/val.txt", sep="\t")
test_split = pd.read_csv("storage/transcdr/warm_start/CV10/fold1/test.txt", sep="\t")

gdsc = pd.read_excel("/home/user/storage/Thesis/storage/GDSC/GDSC2.xlsx")

# %%
pairs = []
for idx, row in gdsc[["COSMIC_ID", "SANGER_MODEL_ID"]].iterrows():
    pairs.append((row["COSMIC_ID"], row["SANGER_MODEL_ID"]))

pairs = list(set(pairs))

len(pairs)


cosmic_id_to_sanger_id_mapping = {pair[0]: pair[1] for pair in pairs}
# %%

train_cosmic_ids = list(set(train_split["COSMIC_ID"].apply(int).tolist()))

assert len(
    set(train_cosmic_ids).intersection(set(cosmic_id_to_sanger_id_mapping.keys()))
) == len(train_cosmic_ids)

# %%

val_cosmic_ids = list(set(val_split["COSMIC_ID"].apply(int).tolist()))

assert len(
    set(val_cosmic_ids).intersection(set(cosmic_id_to_sanger_id_mapping.keys()))
) == len(val_cosmic_ids)

# %%

test_cosmic_ids = list(set(test_split["COSMIC_ID"].apply(int).tolist()))

assert len(
    set(test_cosmic_ids).intersection(set(cosmic_id_to_sanger_id_mapping.keys()))
) == len(test_cosmic_ids)

# %%

molecular_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt"
)

# %%


def create_data(split_df):
    data = {
        "embeddings": [],
        "identifiers": [],
        "smiles": [],
        "lnic50": [],
        "cancer_type": [],
    }
    for idx, row in tqdm(split_df.iterrows(), total=len(split_df)):
        sanger_id = cosmic_id_to_sanger_id_mapping[row["COSMIC_ID"]]
        if sanger_id in molecular_embeddings["identifiers"]:
            idx = molecular_embeddings["identifiers"].index(sanger_id)
            _embeddings = molecular_embeddings["embeddings"][idx].reshape(1, -1)
            data["embeddings"].append(_embeddings)
            data["smiles"].append(row["smiles"])
            data["cancer_type"].append(row["cancer_type"])
            data["lnic50"].append(row["lnIC50"])
            data["identifiers"].append(sanger_id)

    data["embeddings"] = torch.cat(data["embeddings"])
    return data


train_data = create_data(train_split)
val_data = create_data(val_split)
test_data = create_data(test_split)


# %%

from transformers import AutoModel, AutoTokenizer

repo = "seyonec/ChemBERTa-zinc-base-v1"
chemberta_model = AutoModel.from_pretrained(repo)
tokenizer = AutoTokenizer.from_pretrained(repo)

chemberta_model.eval()
chemberta_model.to("cuda:0")
# %%

all_smiles = list(set(train_data["smiles"] + val_data["smiles"] + test_data["smiles"]))

# %%

smiles_embeddings = {}
with torch.no_grad():
    for smile in tqdm(all_smiles):
        inputs = tokenizer(smile, return_tensors="pt").to("cuda:0")

        embedding = chemberta_model(**inputs).pooler_output.cpu()
        smiles_embeddings[smile] = embedding

# %%
smiles = []
for smile in train_data["smiles"]:
    smiles.append(smiles_embeddings[smile])
train_data["smiles"] = torch.cat(smiles)

# %%

smiles = []
for smile in val_data["smiles"]:
    smiles.append(smiles_embeddings[smile])
val_data["smiles"] = torch.cat(smiles)

smiles = []
for smile in test_data["smiles"]:
    smiles.append(smiles_embeddings[smile])
test_data["smiles"] = torch.cat(smiles)

# %%

torch.save(
    train_data,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response/data/warm_start/cv1/train_dataset.pt",
)

torch.save(
    val_data,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response/data/warm_start/cv1/val_dataset.pt",
)

torch.save(
    test_data,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response/data/warm_start/cv1/test_dataset.pt",
)
