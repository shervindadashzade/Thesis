import torch
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np
import pandas as pd

train_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/report/data/train_dataset.pt"
)
val_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/report/data/val_dataset.pt"
)
test_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/report/data/test_dataset.pt"
)

# %%

dataset = {}

for key in train_dataset.keys():
    dataset[key] = []
    datasets = [train_dataset, val_dataset, test_dataset]
    if key == "identifiers":
        for ds in datasets:
            dataset[key].extend(ds[key])
    else:
        for ds in datasets:
            dataset[key].append(ds[key])
        dataset[key] = torch.concat(dataset[key])
# %%

gdsc_indices = torch.where(dataset["dataset_labels"] == 2)[0].tolist()

gdsc_dataset = {}

for key in dataset:
    if key == "identifiers":
        gdsc_dataset[key] = np.array(dataset[key])[gdsc_indices].tolist()
    else:
        gdsc_dataset[key] = dataset[key][gdsc_indices]

# %%

meta_gdsc = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")

# %%

meta_gdsc[["SANGER_MODEL_ID", "TCGA_DESC"]].groupby(by="SANGER_MODEL_ID").nunique()

# %%

cancer_types = []

for identifier in tqdm(gdsc_dataset["identifiers"]):
    a = meta_gdsc[meta_gdsc["SANGER_MODEL_ID"] == identifier]
    cancer_type = a.iloc[0]["TCGA_DESC"]
    if cancer_type in ["UNCLASSIFIED", "ALL", "OTHER"] or pd.isna(cancer_type):
        cancer_type = None

    cancer_types.append(cancer_type)

gdsc_dataset["cancer_types"] = cancer_types
# %%

indices = [
    idx for idx, cancer_type in enumerate(cancer_types) if cancer_type is not None
]

_gdsc_dataset = {}

for key in gdsc_dataset:
    print(key)
    if key in ["identifiers", "cancer_types"]:
        _gdsc_dataset[key] = [gdsc_dataset[key][i] for i in indices]

    else:
        _gdsc_dataset[key] = gdsc_dataset[key][indices]


gdsc_dataset = _gdsc_dataset

# %%

Counter(gdsc_dataset["cancer_types"])

# %%

torch.save(
    gdsc_dataset,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/gdsc.pt",
)

# %%


# constructing 5 coherts dataset
indices = [
    i
    for i, cancer_type in enumerate(gdsc_dataset["cancer_types"])
    if cancer_type in ["BRCA", "LUAD", "GBM", "LGG", "BLCA", "UCEC"]
]

gdsc_5_coherts_dataset = {}

for key in gdsc_dataset:
    print(key)
    if key in ["identifiers", "cancer_types"]:
        gdsc_5_coherts_dataset[key] = [gdsc_dataset[key][i] for i in indices]
    else:
        gdsc_5_coherts_dataset[key] = gdsc_dataset[key][indices]

gdsc_5_coherts_dataset["cancer_types"] = [
    "GBMLGG" if cancer_type in ["GBM", "LGG"] else cancer_type
    for cancer_type in gdsc_5_coherts_dataset["cancer_types"]
]
# %%

Counter(gdsc_5_coherts_dataset["cancer_types"])

# %%

torch.save(
    gdsc_5_coherts_dataset,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/transfer_gdsc_to_tcga_5_coherts/gdsc_5_coherts.pt",
)
