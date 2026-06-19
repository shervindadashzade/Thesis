import pandas as pd
from tqdm import tqdm
import torch
import numpy as np
import os


base_data_dir = "prototypes/bulkrna_bert_deconfounding/report/data"

train_data = torch.load(os.path.join(base_data_dir, "train_dataset.pt"))
val_data = torch.load(os.path.join(base_data_dir, "val_dataset.pt"))
test_data = torch.load(os.path.join(base_data_dir, "test_dataset.pt"))

gdsc_train_indices = torch.where(train_data["dataset_labels"] == 2)[0]
gdsc_val_indices = torch.where(val_data["dataset_labels"] == 2)[0]
gdsc_test_indices = torch.where(test_data["dataset_labels"] == 2)[0]


# %%

gdsc_train_data = {}
for key in train_data:
    if key in ["rna_masked_indices", "cnv_masked_indices", "dataset_labels"]:
        continue
    if key == "identifiers":
        temp = np.array(train_data[key])
        temp = temp[gdsc_train_indices]
        gdsc_train_data[key] = temp.tolist()
    else:
        gdsc_train_data[key] = train_data[key][gdsc_train_indices]


gdsc_val_data = {}
for key in val_data:
    if key in ["rna_masked_indices", "cnv_masked_indices", "dataset_labels"]:
        continue
    if key == "identifiers":
        temp = np.array(val_data[key])
        temp = temp[gdsc_val_indices]
        gdsc_val_data[key] = temp.tolist()
    else:
        gdsc_val_data[key] = val_data[key][gdsc_val_indices]


gdsc_test_data = {}
for key in test_data:
    if key in ["rna_masked_indices", "cnv_masked_indices", "dataset_labels"]:
        continue
    if key == "identifiers":
        temp = np.array(test_data[key])
        temp = temp[gdsc_test_indices]
        gdsc_test_data[key] = temp.tolist()
    else:
        gdsc_test_data[key] = test_data[key][gdsc_test_indices]

# %%
save_dir = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data"
torch.save(gdsc_train_data, os.path.join(save_dir, "train_molecudar.pt"))
torch.save(gdsc_val_data, os.path.join(save_dir, "val_molecudar.pt"))
torch.save(gdsc_test_data, os.path.join(save_dir, "test_molecudar.pt"))

# %%

drugs_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs.pt"
)

gdsc_df = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")


drug_names = drugs_data["names"]


len(gdsc_df["DRUG_NAME"])
gdsc_df_drug_filtered = gdsc_df[gdsc_df["DRUG_NAME"].isin(drug_names)]
len(gdsc_df_drug_filtered)
# %%

gdsc_train_interactions = gdsc_df_drug_filtered[
    gdsc_df_drug_filtered["SANGER_MODEL_ID"].isin(gdsc_train_data["identifiers"])
]
gdsc_val_interactions = gdsc_df_drug_filtered[
    gdsc_df_drug_filtered["SANGER_MODEL_ID"].isin(gdsc_val_data["identifiers"])
]
gdsc_test_interactions = gdsc_df_drug_filtered[
    gdsc_df_drug_filtered["SANGER_MODEL_ID"].isin(gdsc_test_data["identifiers"])
]
# %%

train_dataset = []

for i, sanger_id in tqdm(
    enumerate(gdsc_train_data["identifiers"]), total=len(gdsc_train_data["identifiers"])
):
    sample = {}
    cell_line_interactions_df = gdsc_train_interactions[
        gdsc_train_interactions["SANGER_MODEL_ID"] == sanger_id
    ]
    sample["identifier"] = sanger_id
    sample["rna_input_ids"] = gdsc_train_data["rna_input_ids"][i]
    sample["cnv_input_ids"] = gdsc_train_data["cnv_input_ids"][i]

    sample["drug_names"] = []
    sample["drug_embeddings"] = []
    sample["ic50"] = []
    for drug_name, ic50 in zip(
        cell_line_interactions_df["DRUG_NAME"].tolist(),
        cell_line_interactions_df["LN_IC50"],
    ):
        if drug_name in drugs_data["names"]:
            sample["drug_names"].append(drug_name)
            sample["ic50"].append(ic50)
            drug_embedding = drugs_data["embeddings"][
                drugs_data["names"].index(drug_name)
            ].reshape(1, -1)
            sample["drug_embeddings"].append(drug_embedding)

    sample["drug_embeddings"] = torch.vstack(sample["drug_embeddings"])
    sample["ic50"] = torch.Tensor(sample["ic50"])
    train_dataset.append(sample)
# %%

val_dataset = []

for i, sanger_id in tqdm(
    enumerate(gdsc_val_data["identifiers"]), total=len(gdsc_val_data["identifiers"])
):
    sample = {}
    cell_line_interactions_df = gdsc_val_interactions[
        gdsc_val_interactions["SANGER_MODEL_ID"] == sanger_id
    ]
    sample["identifier"] = sanger_id
    sample["rna_input_ids"] = gdsc_val_data["rna_input_ids"][i]
    sample["cnv_input_ids"] = gdsc_val_data["cnv_input_ids"][i]

    sample["drug_names"] = []
    sample["drug_embeddings"] = []
    sample["ic50"] = []
    for drug_name, ic50 in zip(
        cell_line_interactions_df["DRUG_NAME"].tolist(),
        cell_line_interactions_df["LN_IC50"],
    ):
        if drug_name in drugs_data["names"]:
            sample["drug_names"].append(drug_name)
            sample["ic50"].append(ic50)
            drug_embedding = drugs_data["embeddings"][
                drugs_data["names"].index(drug_name)
            ].reshape(1, -1)
            sample["drug_embeddings"].append(drug_embedding)

    sample["drug_embeddings"] = torch.vstack(sample["drug_embeddings"])
    sample["ic50"] = torch.Tensor(sample["ic50"])
    val_dataset.append(sample)
# %%

test_dataset = []

for i, sanger_id in tqdm(
    enumerate(gdsc_test_data["identifiers"]), total=len(gdsc_test_data["identifiers"])
):
    sample = {}
    cell_line_interactions_df = gdsc_test_interactions[
        gdsc_test_interactions["SANGER_MODEL_ID"] == sanger_id
    ]
    sample["identifier"] = sanger_id
    sample["rna_input_ids"] = gdsc_test_data["rna_input_ids"][i]
    sample["cnv_input_ids"] = gdsc_test_data["cnv_input_ids"][i]

    sample["drug_names"] = []
    sample["drug_embeddings"] = []
    sample["ic50"] = []
    for drug_name, ic50 in zip(
        cell_line_interactions_df["DRUG_NAME"].tolist(),
        cell_line_interactions_df["LN_IC50"],
    ):
        if drug_name in drugs_data["names"]:
            sample["drug_names"].append(drug_name)
            sample["ic50"].append(ic50)
            drug_embedding = drugs_data["embeddings"][
                drugs_data["names"].index(drug_name)
            ].reshape(1, -1)
            sample["drug_embeddings"].append(drug_embedding)

    sample["drug_embeddings"] = torch.vstack(sample["drug_embeddings"])
    sample["ic50"] = torch.Tensor(sample["ic50"])
    test_dataset.append(sample)
# %%


torch.save(train_dataset, os.path.join(save_dir, "train_dataset.pt"))
torch.save(val_dataset, os.path.join(save_dir, "val_dataset.pt"))
torch.save(test_dataset, os.path.join(save_dir, "test_dataset.pt"))
