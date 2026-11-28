import torch
from sklearn.model_selection import train_test_split
import pickle

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/all_dataset.pt",
    weights_only=False,
)


indices = list(range(len(data["cancer_types"])))


train_indices, test_indices = train_test_split(
    indices, test_size=0.2, stratify=data["dataset_labels"]
)

with open(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/dataset_label_indices.pkl",
    "wb",
) as f:
    pickle.dump({"train_indices": train_indices, "test_indices": test_indices}, f)

# %%

indices = [
    idx
    for idx, cancer_type in enumerate(data["cancer_types"])
    if cancer_type is not None
]
cancer_types = [
    cancer_type for cancer_type in data["cancer_types"] if cancer_type is not None
]

train_indices, test_indices = train_test_split(
    indices, test_size=0.2, stratify=cancer_types
)

with open(
    "prototypes/bulkrna_bert_deconfounding/results/domain_adaptation/data/cancer_type_indices.pkl",
    "wb",
) as f:
    pickle.dump({"train_indices": train_indices, "test_indices": test_indices}, f)
