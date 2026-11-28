import torch
from collections import Counter
from tqdm import tqdm
import pandas as pd


train_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv-gdsc/data/train_dataset.pt"
)
val_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv-gdsc/data/val_dataset.pt"
)
test_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv-gdsc/data/test_dataset.pt"
)

# %%

gdsc_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv"
)
tcga_meta_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/meta_data.csv"
)

# %%


def assign_cancer_types(subset):
    cancer_types = []
    for identifier, dataset_label in tqdm(
        zip(subset["identifiers"], subset["dataset_labels"].to(torch.int8).tolist()),
        total=len(subset["identifiers"]),
    ):
        if dataset_label == 1:
            cancer_types.append(None)
        elif dataset_label == 0:
            # process tcga
            a = tcga_meta_data[tcga_meta_data["patient_id"] == identifier]
            if len(a) == 0:
                cancer_type = None
            else:
                cancer_type = a.iloc[0]["cancer_type"][len("TCGA-") :]
                if cancer_type in ["READ", "COAD"]:
                    cancer_type = "COREAD"
            cancer_types.append(cancer_type)
        elif dataset_label == 2:
            # process GDSC
            a = gdsc_meta_data[gdsc_meta_data["SANGER_MODEL_ID"] == identifier]
            if len(a) == 0:
                cancer_type = None
            else:
                cancer_type = a.iloc[0]["TCGA_DESC"]

            if cancer_type in ["UNCLASSIFIED", "ALL", "OTHER"] or pd.isna(cancer_type):
                cancer_type = None

            cancer_types.append(cancer_type)
    return cancer_types


# %%
train_cancer_types = assign_cancer_types(train_dataset)
val_cancer_types = assign_cancer_types(val_dataset)
test_cancer_types = assign_cancer_types(test_dataset)

# %%

train_dataset["cancer_types"] = train_cancer_types
val_dataset["cancer_types"] = val_cancer_types
test_dataset["cancer_types"] = test_cancer_types

# %%

torch.save(
    train_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/train_dataset.pt",
)
torch.save(
    val_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/val_dataset.pt",
)
torch.save(
    test_dataset,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/test_dataset.pt",
)

# %%

subset = train_dataset
tcga_indices = [idx for idx, label in enumerate(subset["dataset_labels"]) if label == 0]
gdsc_indices = [idx for idx, label in enumerate(subset["dataset_labels"]) if label == 2]

a = [subset["cancer_types"][idx] for idx in tcga_indices]
Counter(a)

b = [subset["cancer_types"][idx] for idx in gdsc_indices]
Counter(b)

# %%

labels_for_mmd = sorted(list(set(a).intersection(set(b)) - {None}))

# %%

labels_for_mmd = [
    "BLCA",
    "BRCA",
    "CESC",
    "COREAD",
    "ESCA",
    "GBM",
    "HNSCA",
    "KIRC",
    "LAML",
    "LGG",
    "LIHC",
    "LUAD",
    "LUSC",
    "OV",
    "PAAD",
    "SKCM",
    "STAD",
    "THCA",
    "UCEC",
]

# %%
