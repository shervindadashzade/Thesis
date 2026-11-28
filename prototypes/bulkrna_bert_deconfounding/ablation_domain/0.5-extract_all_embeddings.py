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

all_dataset = RNASeqCNVDataset(
    os.path.join(base_path, "all_dataset.pt"),
    mask_percentage=0,
)


all_loader = DataLoader(all_dataset, batch_size=16, shuffle=False)

device = "cuda:0"


model.to(device)
model.eval()

all_embeddings = []

with torch.no_grad():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in tqdm(all_loader):
            rna_input_ids = batch["rna_input_ids"].to(device)
            cnv_input_ids = batch["cnv_input_ids"].to(device)

            _embeddings = model(rna_input_ids, cnv_input_ids)["embeddings_4"].mean(
                dim=1
            )
            all_embeddings.append(_embeddings)

# %%

all_embeddings = torch.cat(all_embeddings).cpu()
# %%

all_ds = {
    "embeddings": all_embeddings,
    "cancer_types": all_dataset.cancer_types,
    "dataset_labels": all_dataset.dataset_labels,
    "identifiers": all_dataset.identifiers,
}

torch.save(
    all_ds,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/all_dataset.pt",
)

# %%
