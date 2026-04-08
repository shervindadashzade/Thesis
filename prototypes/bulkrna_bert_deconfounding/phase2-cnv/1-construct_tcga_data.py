import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import BinnedOmicTokenizer, REPO_NAME
# %%

rna_tokenizer = BinnedOmicTokenizer.from_pretrained(REPO_NAME)

# loading rna data
rna_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)
rna_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv"
)
rna_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv"
)

# loading cnv data
cnv_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_cnv_data.csv"
)
cnv_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_cnv_data.csv"
)
cnv_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_cnv_data.csv"
)

# %%


def merge_and_process_data(rna_data, cnv_data):
    rna_patient_ids = (
        rna_data["identifier"].apply(lambda x: "-".join(x.split("-")[:-1])).values
    )
    cnv_patient_ids = cnv_data["identifier"].values

    all_patient_ids = sorted(list(set(np.concat([rna_patient_ids, cnv_patient_ids]))))

    cnv_tokenized_values = cnv_data.iloc[:, 1:].values + 2
    rna_log_transformed_values = np.log10(rna_data.iloc[:, 1:].values + 1)
    rna_tokenized_values = rna_tokenizer.batch_encode_plus(rna_log_transformed_values)[
        "input_ids"
    ]

    cnv_tensor = []
    rna_tensor = []
    identifiers = []
    rna_mask_id = 65
    cnv_mask_id = 5

    for patient_id in tqdm(all_patient_ids):
        cnv_indices = np.where(cnv_patient_ids == patient_id)[0]
        rna_indices = np.where(rna_patient_ids == patient_id)[0]
        max_number_rows = max(cnv_indices.shape[0], rna_indices.shape[0])

        _cnv_tensor = cnv_tokenized_values[cnv_indices]
        _rna_tensor = rna_tokenized_values[rna_indices]

        _cnv_pad = np.full(
            (max_number_rows - _cnv_tensor.shape[0], _cnv_tensor.shape[1]), cnv_mask_id
        )
        _rna_pad = np.full(
            (max_number_rows - _rna_tensor.shape[0], _rna_tensor.shape[1]), rna_mask_id
        )

        _cnv_tensor = np.concat([_cnv_tensor, _cnv_pad])
        _rna_tensor = np.concat([_rna_tensor, _rna_pad])

        cnv_tensor.append(_cnv_tensor)
        rna_tensor.append(_rna_tensor)
        identifiers.extend([patient_id] * max_number_rows)

    cnv_tensor = np.concat(cnv_tensor)
    rna_tensor = np.concat(rna_tensor)

    data = {
        "cnv_input_ids": torch.from_numpy(cnv_tensor.astype(np.int8)),
        "rna_input_ids": torch.from_numpy(rna_tensor.astype(np.int8)),
        "identifiers": identifiers,
    }

    return data


# %%

train_data = merge_and_process_data(rna_train_data, cnv_train_data)
val_data = merge_and_process_data(rna_val_data, cnv_val_data)
test_data = merge_and_process_data(rna_test_data, cnv_test_data)

# %%

# save data
torch.save(
    train_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_train.pt"
)
torch.save(
    val_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_val.pt"
)
torch.save(
    test_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_test.pt"
)

# %%

# test the hypothesis of correlation between CNV and GE on train subset
correlations = []
for idx in tqdm(range(train_data["cnv_input_ids"].shape[0])):
    cnv_row = train_data["cnv_input_ids"][idx]
    rna_row = train_data["rna_input_ids"][idx]
    if (cnv_row == 5).sum() == cnv_row.shape[0] or (
        rna_row == 65
    ).sum() == rna_row.shape[0]:
        continue
    corr = np.corrcoef(cnv_row, rna_row)[0, 1].item()
    if not pd.isna(corr):
        correlations.append(corr)
print(np.mean(correlations))
