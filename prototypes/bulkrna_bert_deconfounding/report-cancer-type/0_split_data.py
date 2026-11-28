import torch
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
for key in train_dataset:
    print(key, type(train_dataset[key]))

# %%

tcga_indices = torch.where(dataset["dataset_labels"] == 0)[0].tolist()

tcga_dataset = {}

for key in dataset:
    if key == "identifiers":
        tcga_dataset[key] = np.array(dataset[key])[tcga_indices].tolist()
    else:
        tcga_dataset[key] = dataset[key][tcga_indices]

# %%
# adding cancer types

tcga_meta = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv")

# %%

cancer_types = []
for patient_id in tqdm(tcga_dataset["identifiers"]):
    a = tcga_meta[tcga_meta["patient_id"] == patient_id]
    if len(a) == 0:
        cancer_types.append(None)
    else:
        cancer_types.append(a.iloc[0]["cancer_type"])

# %%
tcga_dataset["cancer_types"] = cancer_types

# %%

indices = [
    idx for idx, cancer_type in enumerate(cancer_types) if cancer_type is not None
]

_tcga_dataset = {}

for key in tcga_dataset:
    print(key)
    if key in ["identifiers", "cancer_types"]:
        _tcga_dataset[key] = [tcga_dataset[key][i] for i in indices]

    else:
        _tcga_dataset[key] = tcga_dataset[key][indices]

# %%

tcga_dataset = _tcga_dataset

# %%

torch.save(
    tcga_dataset,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/tcga.pt",
)
# %%

# constructing 5 coherts dataset
indices = [
    i
    for i, cancer_type in enumerate(tcga_dataset["cancer_types"])
    if cancer_type
    in ["TCGA-BRCA", "TCGA-LUAD", "TCGA-GBM", "TCGA-LGG", "TCGA-BLCA", "TCGA-UCEC"]
]

Counter([tcga_dataset["cancer_types"][i] for i in indices])

tcga_5_coherts_dataset = {}

for key in tcga_dataset:
    print(key)
    if key in ["identifiers", "cancer_types"]:
        tcga_5_coherts_dataset[key] = [tcga_dataset[key][i] for i in indices]
    else:
        tcga_5_coherts_dataset[key] = tcga_dataset[key][indices]

tcga_5_coherts_dataset["cancer_types"] = [
    "GBMLGG" if cancer_type in ["TCGA-GBM", "TCGA-LGG"] else cancer_type[len("TCGA-") :]
    for cancer_type in tcga_5_coherts_dataset["cancer_types"]
]

# %%

Counter(tcga_5_coherts_dataset["cancer_types"])

# %%

torch.save(
    tcga_5_coherts_dataset,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/tcga_5_coherts/all.pt",
)

# %%

n = len(tcga_5_coherts_dataset["cancer_types"])
indices = list(range(n))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    stratify=tcga_5_coherts_dataset["cancer_types"],
    random_state=42,
)

train_5_coherts = {}

for key in tcga_5_coherts_dataset:
    if key in ["identifiers", "cancer_types"]:
        train_5_coherts[key] = [tcga_5_coherts_dataset[key][i] for i in train_idx]
    else:
        train_5_coherts[key] = tcga_5_coherts_dataset[key][train_idx]


test_5_coherts = {}

for key in tcga_5_coherts_dataset:
    if key in ["identifiers", "cancer_types"]:
        test_5_coherts[key] = [tcga_5_coherts_dataset[key][i] for i in test_idx]
    else:
        test_5_coherts[key] = tcga_5_coherts_dataset[key][test_idx]

# %%

Counter(train_5_coherts["cancer_types"])
Counter(test_5_coherts["cancer_types"])

# %%

torch.save(
    train_5_coherts,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/tcga_5_coherts/train.pt",
)
torch.save(
    test_5_coherts,
    "prototypes/bulkrna_bert_deconfounding/report-cancer-type/data/tcga_5_coherts/test.pt",
)

# %%
