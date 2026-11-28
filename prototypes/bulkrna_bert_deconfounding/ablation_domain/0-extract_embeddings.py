import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
import os
from prototypes.bulkrna_bert_deconfounding.modules import BulkRNACNVBertModel
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset


checkpoint = (
    "checkpoints/phase2-cnv-gdsc/best_rna_all_f1_epoch=48_rna_ALL_F1=0.4020.ckpt"
)


model = BulkRNACNVBertModel.load_from_checkpoint(checkpoint)

base_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data"
)

train_dataset = RNASeqCNVDataset(
    os.path.join(base_path, "train_dataset.pt"),
    mask_percentage=0,
)

val_dataset = RNASeqCNVDataset(
    os.path.join(base_path, "val_dataset.pt"),
    mask_percentage=0,
)

test_dataset = RNASeqCNVDataset(
    os.path.join(base_path, "test_dataset.pt"),
    mask_percentage=0,
)


train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

device = "cuda:0"


model.to(device)
model.eval()

train_embeddings = []
val_embeddings = []
test_embeddings = []

with torch.no_grad():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in tqdm(train_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            train_embeddings.append(_embeddings)

        for batch in tqdm(val_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            val_embeddings.append(_embeddings)

        for batch in tqdm(test_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            test_embeddings.append(_embeddings)

# %%

train_embeddings = torch.cat(train_embeddings).cpu()
val_embeddings = torch.cat(val_embeddings).cpu()
test_embeddings = torch.cat(test_embeddings).cpu()

# %%

train_ds = {
    "embeddings": train_embeddings,
    "cancer_types": train_dataset.cancer_types,
    "dataset_labels": train_dataset.dataset_labels,
    "identifiers": train_dataset.identifiers,
}

val_ds = {
    "embeddings": val_embeddings,
    "cancer_types": val_dataset.cancer_types,
    "dataset_labels": val_dataset.dataset_labels,
    "identifiers": val_dataset.identifiers,
}

test_ds = {
    "embeddings": test_embeddings,
    "cancer_types": test_dataset.cancer_types,
    "dataset_labels": test_dataset.dataset_labels,
    "identifiers": test_dataset.identifiers,
}

# %%

torch.save(
    train_ds,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/train_dataset.pt",
)

torch.save(
    val_ds,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/val_dataset.pt",
)

torch.save(
    test_ds,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/test_dataset.pt",
)
