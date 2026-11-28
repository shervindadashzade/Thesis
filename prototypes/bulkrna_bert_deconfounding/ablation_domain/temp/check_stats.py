import torch
from prototypes.bulkrna_bert_deconfounding.ablation_domain.constants import (
    ALLOWED_CANCER_TYPES,
)
import numpy as np

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/train_dataset.pt"
)


data.keys()

data["dataset_labels"]
data["cancer_types"]


# %%
all_cancer_types = np.array(data["cancer_types"])
all_dataset_labels = np.array(data["dataset_labels"])

tcga_sample_sizes = []
gdsc_sample_sizes = []
for cancer_type in ALLOWED_CANCER_TYPES:
    cancer_type_mask = all_cancer_types == cancer_type
    tcga_mask = all_dataset_labels == 0
    gdsc_mask = all_dataset_labels == 2
    print("Cancer Type", cancer_type)
    tcga_sample_size = (cancer_type_mask & tcga_mask).sum()
    gdsc_sample_size = (cancer_type_mask & gdsc_mask).sum()
    print("TCGA samples", tcga_sample_size)
    print("GDSC samples", gdsc_sample_size)
    print("#" * 70)
    tcga_sample_sizes.append(tcga_sample_size)
    gdsc_sample_sizes.append(gdsc_sample_size)

# %%

min(gdsc_sample_sizes)
min(tcga_sample_sizes)
