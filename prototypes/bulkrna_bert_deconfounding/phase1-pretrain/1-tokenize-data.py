from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import (
    BinnedOmicTokenizer,
    REPO_NAME,
    mask_input_ids,
)
import pandas as pd
import numpy as np
import torch
# %%

tcga_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)
tcga_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv"
)
tcga_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv"
)
# %%

tcga_train_identifiers = tcga_train_rna_data["identifier"].values
tcga_train_rna_data = tcga_train_rna_data.iloc[:, 1:].values
tcga_val_identifiers = tcga_val_rna_data["identifier"].values
tcga_val_rna_data = tcga_val_rna_data.iloc[:, 1:].values
tcga_test_identifiers = tcga_test_rna_data["identifier"].values
tcga_test_rna_data = tcga_test_rna_data.iloc[:, 1:].values
# %%

tcga_train_rna_data = np.log10(tcga_train_rna_data + 1)
tcga_val_rna_data = np.log10(tcga_val_rna_data + 1)
tcga_test_rna_data = np.log10(tcga_test_rna_data + 1)
# %%

tokenizer = BinnedOmicTokenizer.from_pretrained(REPO_NAME)

tcga_train_rna_ids = tokenizer.batch_encode_plus(
    tcga_train_rna_data, return_tensors="pt"
)["input_ids"]

tcga_val_rna_ids = tokenizer.batch_encode_plus(tcga_val_rna_data, return_tensors="pt")[
    "input_ids"
]
tcga_test_rna_ids = tokenizer.batch_encode_plus(
    tcga_test_rna_data, return_tensors="pt"
)["input_ids"]


# %% TCGA Review information loss

for actual_expression, binned_expression in zip(
    tcga_train_rna_data, tcga_train_rna_ids.numpy()
):
    sample_corr = np.corrcoef(actual_expression, binned_expression)[0, 1]
    print(sample_corr)
# %%

ccle_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv", index_col=0
)
ccle_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv", index_col=0
)
ccle_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv", index_col=0
)
# %%

ccle_train_identifiers = ccle_train_rna_data["identifier"].values
ccle_train_rna_data = ccle_train_rna_data.iloc[:, 1:].values
ccle_val_identifiers = ccle_val_rna_data["identifier"].values
ccle_val_rna_data = ccle_val_rna_data.iloc[:, 1:].values
ccle_test_identifiers = ccle_test_rna_data["identifier"].values
ccle_test_rna_data = ccle_test_rna_data.iloc[:, 1:].values
# %% we divide them to log2(10) since they are already log2(tpm+1)

ccle_train_rna_data = ccle_train_rna_data / np.log2(10)
ccle_val_rna_data = ccle_val_rna_data / np.log2(10)
ccle_test_rna_data = ccle_test_rna_data / np.log2(10)
# %%

ccle_train_rna_ids = tokenizer.batch_encode_plus(
    ccle_train_rna_data, return_tensors="pt"
)["input_ids"]
ccle_val_rna_ids = tokenizer.batch_encode_plus(ccle_val_rna_data, return_tensors="pt")[
    "input_ids"
]
ccle_test_rna_ids = tokenizer.batch_encode_plus(
    ccle_test_rna_data, return_tensors="pt"
)["input_ids"]
# %% merge TCGA and CCLE train data, I need their identifiers, dataset_label and input_ids
# 0 -> TCGA, 1 -> CCLE

train_rna_ids = torch.concat([tcga_train_rna_ids, ccle_train_rna_ids], dim=0).to(
    torch.int8
)
dataset_labels = torch.zeros((train_rna_ids.shape[0],), dtype=torch.int8)
dataset_labels[tcga_train_rna_ids.shape[0] :] = 1
train_identifiers = np.concat([tcga_train_identifiers, ccle_train_identifiers], axis=0)

torch.save(
    {
        "input_ids": train_rna_ids,
        "dataset_labels": dataset_labels,
        "identifiers": train_identifiers,
    },
    "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data/train_dataset.pt",
)
# %%

val_rna_ids = torch.concat([tcga_val_rna_ids, ccle_val_rna_ids], dim=0).to(torch.int8)
dataset_labels = torch.zeros((val_rna_ids.shape[0],), dtype=torch.int8)
dataset_labels[tcga_val_rna_ids.shape[0] :] = 1
val_identifiers = np.concat([tcga_val_identifiers, ccle_val_identifiers], axis=0)

# %%
masked_indices = []
for input_ids in tqdm(val_rna_ids):
    _masked_indices = mask_input_ids(
        input_ids,
        mask_percentage=0.15,
        mask_token_id=tokenizer.vocab["<mask>"],
        max_bin_id=63,
        only_mask=True,
        return_indices=True,
    )["selected_indices"]
    masked_indices.append(_masked_indices)

masked_indices
# %%
torch.save(
    {
        "input_ids": val_rna_ids,
        "dataset_labels": dataset_labels,
        "identifiers": val_identifiers,
        "masked_indices": masked_indices,
    },
    "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data/val_dataset.pt",
)

# %%
test_rna_ids = torch.concat([tcga_test_rna_ids, ccle_test_rna_ids], dim=0).to(
    torch.int8
)
dataset_labels = torch.zeros((test_rna_ids.shape[0],), dtype=torch.int8)
dataset_labels[tcga_test_rna_ids.shape[0] :] = 1
test_identifiers = np.concat([tcga_test_identifiers, ccle_test_identifiers], axis=0)

# %%
masked_indices = []
for input_ids in tqdm(test_rna_ids):
    _masked_indices = mask_input_ids(
        input_ids,
        mask_percentage=0.15,
        mask_token_id=tokenizer.vocab["<mask>"],
        max_bin_id=63,
        only_mask=True,
        return_indices=True,
    )["selected_indices"]
    masked_indices.append(_masked_indices)

masked_indices
# %%
torch.save(
    {
        "input_ids": test_rna_ids,
        "dataset_labels": dataset_labels,
        "identifiers": test_identifiers,
        "masked_indices": masked_indices,
    },
    "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data/test_dataset.pt",
)
