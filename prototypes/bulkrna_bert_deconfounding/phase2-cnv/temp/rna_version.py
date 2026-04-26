import torch

train_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"

train_data = torch.load(train_path)
val_data = torch.load(val_path)
test_data = torch.load(test_path)


def remove_cnv_data(data):
    new_data = {}
    new_data["input_ids"] = data["rna_input_ids"]
    new_data["identifiers"] = data["identifiers"]
    new_data["dataset_labels"] = data["dataset_labels"]

    if "rna_masked_indices" in data:
        new_data["masked_indices"] = data["rna_masked_indices"]

    return new_data


train_rna_data = remove_cnv_data(train_data)
val_rna_data = remove_cnv_data(val_data)
test_rna_data = remove_cnv_data(test_data)

torch.save(
    train_rna_data,
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/train_dataset.pt",
)
torch.save(
    val_rna_data,
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/val_dataset.pt",
)
torch.save(
    test_rna_data,
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/test_dataset.pt",
)
