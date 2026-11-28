import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
import os
from prototypes.bulkrna_bert_deconfounding.modules import BulkRNACNVBertModel
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset


checkpoint = "checkpoints/phase3-deconfounding-mmd-cancer-type-sigma-0.1/last.ckpt"


model = BulkRNACNVBertModel.load_from_checkpoint(checkpoint)

base_path = (
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data"
)

train_dataset = RNASeqCNVDataset(
    os.path.join(base_path, "train_dataset.pt"),
    mask_percentage=0,
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False)
device = "cuda:0"


model.to(device)
model.eval()

train_embeddings = []

with torch.no_grad():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in tqdm(train_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            train_embeddings.append(_embeddings)

# %%

train_embeddings = torch.cat(train_embeddings).cpu()

# %%

train_ds = {
    "embeddings": train_embeddings,
    "cancer_types": train_dataset.cancer_types,
    "dataset_labels": train_dataset.dataset_labels,
}

# %%

torch.save(
    train_ds,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/train_dataset_mmd_2.pt",
)
