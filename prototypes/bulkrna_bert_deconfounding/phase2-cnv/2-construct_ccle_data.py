import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import BinnedOmicTokenizer, REPO_NAME
# %%

rna_tokenizer = BinnedOmicTokenizer.from_pretrained(REPO_NAME)

rna_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_rna_data.csv"
)
rna_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_rna_data.csv"
)
rna_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_rna_data.csv"
)

cnv_train_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/train_cnv_data.csv"
)
cnv_val_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/val_cnv_data.csv"
)
cnv_test_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/CCLE/test_cnv_data.csv"
)

# %%


def process_and_merge_data(rna_data, cnv_data):
    rna_identifiers = rna_data.apply(
        lambda x: f"{x['model_id']}_{x['sanger_id']}_{x['is_default']}", axis=1
    ).values
    cnv_identifiers = cnv_data.apply(
        lambda x: f"{x['model_id']}_{x['sanger_id']}_{x['is_default']}", axis=1
    ).values

    all_identifiers = sorted(list(set(np.concat([cnv_identifiers, rna_identifiers]))))

    cnv_data_values = cnv_data.iloc[:, 3:].values + 2
    rna_data_values = rna_data.iloc[:, 3:].values / np.log2(10)
    rna_data_values = rna_tokenizer.batch_encode_plus(rna_data_values)["input_ids"]

    cnv_tensor = []
    rna_tensor = []
    identifiers = []
    rna_mask_id = 65
    cnv_mask_id = 5

    for identifier in tqdm(all_identifiers):
        cnv_indices = np.where(cnv_identifiers == identifier)[0]
        rna_indices = np.where(rna_identifiers == identifier)[0]
        max_number_rows = max(cnv_indices.shape[0], rna_indices.shape[0])

        _cnv_tensor = cnv_data_values[cnv_indices]
        _rna_tensor = rna_data_values[rna_indices]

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
        identifiers.extend([identifier] * max_number_rows)

    cnv_tensor = np.concat(cnv_tensor)
    rna_tensor = np.concat(rna_tensor)

    data = {
        "cnv_input_ids": torch.from_numpy(cnv_tensor.astype(np.int8)),
        "rna_input_ids": torch.from_numpy(rna_tensor.astype(np.int8)),
        "identifiers": identifiers,
    }

    return data


# %%

train_data = process_and_merge_data(rna_train_data, cnv_train_data)
val_data = process_and_merge_data(rna_val_data, cnv_val_data)
test_data = process_and_merge_data(rna_test_data, cnv_test_data)

# %%

# save data
torch.save(
    train_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_train.pt"
)
torch.save(
    val_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_val.pt"
)
torch.save(
    test_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_test.pt"
)
