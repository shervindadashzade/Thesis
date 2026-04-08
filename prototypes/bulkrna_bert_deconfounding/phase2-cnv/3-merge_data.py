import torch
from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import mask_input_ids
# %%

tcga_train = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_train.pt"
)
ccle_train = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_train.pt"
)

train_data = {}
train_data["rna_input_ids"] = torch.concat(
    [tcga_train["rna_input_ids"], ccle_train["rna_input_ids"]]
)
train_data["cnv_input_ids"] = torch.concat(
    [tcga_train["cnv_input_ids"], ccle_train["cnv_input_ids"]]
)
train_data["identifiers"] = tcga_train["identifiers"] + ccle_train["identifiers"]
train_data["dataset_labels"] = torch.concat(
    [
        torch.zeros(len(tcga_train["identifiers"])),
        torch.ones(len(ccle_train["identifiers"])),
    ]
)

# %%

tcga_val = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_val.pt"
)
ccle_val = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_val.pt"
)

val_data = {}
val_data["rna_input_ids"] = torch.concat(
    [tcga_val["rna_input_ids"], ccle_val["rna_input_ids"]]
)
val_data["cnv_input_ids"] = torch.concat(
    [tcga_val["cnv_input_ids"], ccle_val["cnv_input_ids"]]
)
val_data["identifiers"] = tcga_val["identifiers"] + ccle_val["identifiers"]
val_data["dataset_labels"] = torch.concat(
    [
        torch.zeros(len(tcga_val["identifiers"])),
        torch.ones(len(ccle_val["identifiers"])),
    ]
)

# %%

tcga_test = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/tcga_test.pt"
)
ccle_test = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/ccle_test.pt"
)

test_data = {}
test_data["rna_input_ids"] = torch.concat(
    [tcga_test["rna_input_ids"], ccle_test["rna_input_ids"]]
)
test_data["cnv_input_ids"] = torch.concat(
    [tcga_test["cnv_input_ids"], ccle_test["cnv_input_ids"]]
)
test_data["identifiers"] = tcga_test["identifiers"] + ccle_test["identifiers"]
test_data["dataset_labels"] = torch.concat(
    [
        torch.zeros(len(tcga_test["identifiers"])),
        torch.ones(len(ccle_test["identifiers"])),
    ]
)

# %%
rna_masked_indices = []
cnv_masked_indices = []

for idx in tqdm(range(val_data["rna_input_ids"].shape[0])):
    rna_row = val_data["rna_input_ids"][idx]
    cnv_row = val_data["cnv_input_ids"][idx]

    _rna_masked_indices = mask_input_ids(
        rna_row,
        mask_percentage=0.15,
        mask_token_id=65,
        max_bin_id=63,
        only_mask=True,
        return_indices=True,
        do_not_use_zeros=True,
    )["selected_indices"]

    _cnv_masked_indices = mask_input_ids(
        cnv_row,
        mask_percentage=0.15,
        mask_token_id=5,
        max_bin_id=4,
        only_mask=True,
        return_indices=True,
        do_not_use_zeros=False,
    )["selected_indices"]

    rna_masked_indices.append(_rna_masked_indices)
    cnv_masked_indices.append(_cnv_masked_indices)

val_data["rna_masked_indices"] = rna_masked_indices
val_data["cnv_masked_indices"] = cnv_masked_indices
# %%

rna_masked_indices = []
cnv_masked_indices = []

for idx in tqdm(range(test_data["rna_input_ids"].shape[0])):
    rna_row = test_data["rna_input_ids"][idx]
    cnv_row = test_data["cnv_input_ids"][idx]

    _rna_masked_indices = mask_input_ids(
        rna_row,
        mask_percentage=0.15,
        mask_token_id=65,
        max_bin_id=63,
        only_mask=True,
        return_indices=True,
        do_not_use_zeros=True,
    )["selected_indices"]

    _cnv_masked_indices = mask_input_ids(
        cnv_row,
        mask_percentage=0.15,
        mask_token_id=5,
        max_bin_id=4,
        only_mask=True,
        return_indices=True,
        do_not_use_zeros=False,
    )["selected_indices"]

    rna_masked_indices.append(_rna_masked_indices)
    cnv_masked_indices.append(_cnv_masked_indices)

test_data["rna_masked_indices"] = rna_masked_indices
test_data["cnv_masked_indices"] = cnv_masked_indices

# %%

torch.save(
    train_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
)
torch.save(
    val_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
)
torch.save(
    test_data, "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"
)
