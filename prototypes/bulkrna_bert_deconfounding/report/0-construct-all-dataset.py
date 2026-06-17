import torch
from tqdm import tqdm
import numpy as np
import pandas as pd
from prototypes.bulkrna_bert_deconfounding.modules import (
    BinnedOmicTokenizer,
    REPO_NAME,
    mask_input_ids,
)


RNA_MASK_ID = 65
CNV_MASK_ID = 5

train_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
)
val_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
)
test_dataset = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"
)

gdsc_train_rna_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_rna_data.csv"
)
gdsc_val_rna_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_rna_data.csv"
)
gdsc_test_rna_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_rna_data.csv"
)

gdsc_train_cnv_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/train_cnv_data.csv"
)
gdsc_val_cnv_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/val_cnv_data.csv"
)
gdsc_test_cnv_df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/GDSC/test_cnv_data.csv"
)


tokenizer = BinnedOmicTokenizer.from_pretrained(REPO_NAME)

gdsc_train_identities = sorted(
    list(
        set(
            gdsc_train_rna_df["identifier"].tolist()
            + gdsc_train_cnv_df["identifier"].tolist()
        )
    )
)
gdsc_val_identities = sorted(
    list(
        set(
            gdsc_val_rna_df["identifier"].tolist()
            + gdsc_val_cnv_df["identifier"].tolist()
        )
    )
)
gdsc_test_identities = sorted(
    list(
        set(
            gdsc_test_rna_df["identifier"].tolist()
            + gdsc_test_cnv_df["identifier"].tolist()
        )
    )
)

gdsc_train_identities = np.array(gdsc_train_identities)
gdsc_val_identities = np.array(gdsc_val_identities)
gdsc_test_identities = np.array(gdsc_test_identities)

gdsc_train_rna_ids = tokenizer.batch_encode_plus(gdsc_train_rna_df.values[:, 1:])[
    "input_ids"
]
gdsc_val_rna_ids = tokenizer.batch_encode_plus(gdsc_val_rna_df.values[:, 1:])[
    "input_ids"
]
gdsc_test_rna_ids = tokenizer.batch_encode_plus(gdsc_test_rna_df.values[:, 1:])[
    "input_ids"
]

gdsc_train_cnv_ids = torch.from_numpy(
    gdsc_train_cnv_df.values[:, 1:].astype(np.int8) + 2
)

gdsc_val_cnv_ids = torch.from_numpy(gdsc_val_cnv_df.values[:, 1:].astype(np.int8) + 2)

gdsc_test_cnv_ids = torch.from_numpy(gdsc_test_cnv_df.values[:, 1:].astype(np.int8) + 2)

# %%
gdsc_train = {
    "rna_input_ids": [],
    "cnv_input_ids": [],
    "identifiers": [],
    "dataset_labels": [],
}

gdsc_rna_identifiers = gdsc_train_rna_df["identifier"].values
gdsc_cnv_identifiers = gdsc_train_cnv_df["identifier"].values
for identifier in tqdm(gdsc_train_identities.tolist()):
    rna_input_id = torch.ones((19062,), dtype=torch.int8) * RNA_MASK_ID
    if identifier in gdsc_rna_identifiers:
        rna_idx = np.where(gdsc_rna_identifiers == identifier)[0].item()
        rna_input_id = gdsc_train_rna_ids[rna_idx]

    cnv_input_id = torch.ones((19062,), dtype=torch.int8) * CNV_MASK_ID
    if identifier in gdsc_cnv_identifiers:
        cnv_idx = np.where(gdsc_cnv_identifiers == identifier)[0].item()
        cnv_input_id = gdsc_train_cnv_ids[cnv_idx]

    gdsc_train["rna_input_ids"].append(rna_input_id)
    gdsc_train["cnv_input_ids"].append(cnv_input_id)
    gdsc_train["identifiers"].append(identifier)
    gdsc_train["dataset_labels"].append(2)

# %%

gdsc_val = {
    "rna_input_ids": [],
    "cnv_input_ids": [],
    "identifiers": [],
    "dataset_labels": [],
    "rna_masked_indices": [],
    "cnv_masked_indices": [],
}

MASK_PERCENTAGE = 0.15
RNA_MASK_TOKEN_ID = 65
CNV_MASK_TOKEN_ID = 5

gdsc_rna_identifiers = gdsc_val_rna_df["identifier"].values
gdsc_cnv_identifiers = gdsc_val_cnv_df["identifier"].values
for identifier in tqdm(gdsc_val_identities.tolist()):
    rna_input_id = torch.ones((19062,), dtype=torch.int8) * RNA_MASK_ID
    if identifier in gdsc_rna_identifiers:
        rna_idx = np.where(gdsc_rna_identifiers == identifier)[0].item()
        rna_input_id = gdsc_val_rna_ids[rna_idx]
        rna_input_id = torch.from_numpy(rna_input_id)

    cnv_input_id = torch.ones((19062,), dtype=torch.int8) * CNV_MASK_ID
    if identifier in gdsc_cnv_identifiers:
        cnv_idx = np.where(gdsc_cnv_identifiers == identifier)[0].item()
        cnv_input_id = gdsc_val_cnv_ids[cnv_idx]

    rna_masked_indices = mask_input_ids(
        rna_input_id,
        mask_percentage=MASK_PERCENTAGE,
        only_mask=True,
        mask_token_id=RNA_MASK_ID,
        return_indices=True,
    )["selected_indices"]

    cnv_masked_indices = mask_input_ids(
        cnv_input_id,
        mask_percentage=MASK_PERCENTAGE,
        mask_token_id=CNV_MASK_ID,
        max_bin_id=4,
        do_not_use_zeros=False,
        only_mask=True,
        return_indices=True,
    )["selected_indices"]

    gdsc_val["rna_input_ids"].append(rna_input_id)
    gdsc_val["cnv_input_ids"].append(cnv_input_id)
    gdsc_val["identifiers"].append(identifier)
    gdsc_val["dataset_labels"].append(2)
    gdsc_val["rna_masked_indices"].append(rna_masked_indices)
    gdsc_val["cnv_masked_indices"].append(cnv_masked_indices)
# %%

gdsc_test = {
    "rna_input_ids": [],
    "cnv_input_ids": [],
    "identifiers": [],
    "dataset_labels": [],
    "rna_masked_indices": [],
    "cnv_masked_indices": [],
}

gdsc_rna_identifiers = gdsc_test_rna_df["identifier"].values
gdsc_cnv_identifiers = gdsc_test_cnv_df["identifier"].values
for identifier in tqdm(gdsc_test_identities.tolist()):
    rna_input_id = torch.ones((19062,), dtype=torch.int8) * RNA_MASK_ID
    if identifier in gdsc_rna_identifiers:
        rna_idx = np.where(gdsc_rna_identifiers == identifier)[0].item()
        rna_input_id = gdsc_test_rna_ids[rna_idx]
        rna_input_id = torch.from_numpy(rna_input_id)

    cnv_input_id = torch.ones((19062,), dtype=torch.int8) * CNV_MASK_ID
    if identifier in gdsc_cnv_identifiers:
        cnv_idx = np.where(gdsc_cnv_identifiers == identifier)[0].item()
        cnv_input_id = gdsc_test_cnv_ids[cnv_idx]

    rna_masked_indices = mask_input_ids(
        rna_input_id,
        mask_percentage=MASK_PERCENTAGE,
        only_mask=True,
        mask_token_id=RNA_MASK_ID,
        return_indices=True,
    )["selected_indices"]

    cnv_masked_indices = mask_input_ids(
        cnv_input_id,
        mask_percentage=MASK_PERCENTAGE,
        mask_token_id=CNV_MASK_ID,
        max_bin_id=4,
        do_not_use_zeros=False,
        only_mask=True,
        return_indices=True,
    )["selected_indices"]

    gdsc_test["rna_input_ids"].append(rna_input_id)
    gdsc_test["cnv_input_ids"].append(cnv_input_id)
    gdsc_test["identifiers"].append(identifier)
    gdsc_test["dataset_labels"].append(2)
    gdsc_test["rna_masked_indices"].append(rna_masked_indices)
    gdsc_test["cnv_masked_indices"].append(cnv_masked_indices)

# %%

new_train_dataset = {}
for key in train_dataset:
    if key in ["rna_input_ids", "cnv_input_ids"]:
        gdsc_train[key] = torch.from_numpy(np.vstack(gdsc_train[key]))
        new_train_dataset[key] = torch.cat([train_dataset[key], gdsc_train[key]])
    elif key == "identifiers":
        new_train_dataset[key] = train_dataset[key] + gdsc_train[key]
    else:
        new_train_dataset[key] = torch.cat(
            [train_dataset[key], torch.tensor(gdsc_train[key])]
        )

# %%

new_val_dataset = {}
for key in val_dataset:
    if key in ["rna_input_ids", "cnv_input_ids"]:
        gdsc_val[key] = torch.from_numpy(np.vstack(gdsc_val[key]))
        new_val_dataset[key] = torch.cat([val_dataset[key], gdsc_val[key]])
    elif key in ["identifiers", "rna_masked_indices", "cnv_masked_indices"]:
        new_val_dataset[key] = val_dataset[key] + gdsc_val[key]
    else:
        new_val_dataset[key] = torch.cat(
            [val_dataset[key], torch.tensor(gdsc_val[key])]
        )

# %%

new_test_dataset = {}
for key in test_dataset:
    if key in ["rna_input_ids", "cnv_input_ids"]:
        gdsc_test[key] = torch.from_numpy(np.vstack(gdsc_test[key]))
        new_test_dataset[key] = torch.cat([test_dataset[key], gdsc_test[key]])
    elif key in ["identifiers", "rna_masked_indices", "cnv_masked_indices"]:
        new_test_dataset[key] = test_dataset[key] + gdsc_test[key]
    else:
        new_test_dataset[key] = torch.cat(
            [test_dataset[key], torch.tensor(gdsc_test[key])]
        )

# %%

torch.save(
    new_train_dataset,
    "prototypes/bulkrna_bert_deconfounding/report/data/train_dataset.pt",
)
torch.save(
    new_val_dataset,
    "prototypes/bulkrna_bert_deconfounding/report/data/val_dataset.pt",
)
torch.save(
    new_test_dataset,
    "prototypes/bulkrna_bert_deconfounding/report/data/test_dataset.pt",
)
