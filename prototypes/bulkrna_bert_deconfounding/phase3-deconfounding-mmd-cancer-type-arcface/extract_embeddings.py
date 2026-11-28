from math import e
from tqdm import tqdm

from prototypes.bulkrna_bert_deconfounding.modules.deconfounding_arcface_mmd_module import (
    BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel,
)

# from prototypes.bulkrna_bert_deconfounding.modules.deconfounding_arcface_mmd_adaptation_head_module import (
#     BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel,
# )
from torch.utils.data import DataLoader
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset

CHECKPOINT = "checkpoints/phase3-deconfounding-mmd-cancer-type-arcface/best_rna_all_f1_epoch=7_rna_ALL_F1=0.3905.ckpt"
CHECKPOINT = "checkpoints/phase3-deconfounding-mmd-cancer-type-arcface_adaptation_head/best_rna_all_f1_epoch=7_rna_ALL_F1=0.3879.ckpt"
CHECKPOINT = "checkpoints/phase3-deconfounding-mmd-cancer-type-arcface_continue/best_rna_all_f1_epoch=14_rna_ALL_F1=0.3964.ckpt"

model = BulkRNACNVBertDeconfoundingArcFaceMMDCancerTypeAwareModel.load_from_checkpoint(
    CHECKPOINT
)
import torch

dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/all_dataset.pt",
    mask_percentage=0,
)

device = "cuda:0"

model.to(device)
model.to(torch.bfloat16)
model.eval()

loader = DataLoader(dataset, batch_size=12, shuffle=False, num_workers=0)


# %%

embeddings = []
with torch.no_grad():
    for batch in tqdm(loader):
        rna_input_ids = batch["rna_input_ids"].to(device)
        cnv_input_ids = batch["cnv_input_ids"].to(device)
        _embeddings = (
            model.backbone_forward(rna_input_ids, cnv_input_ids).mean(dim=1).cpu()
        )
        embeddings.append(_embeddings)

# embeddings = []
# with torch.no_grad():
#     for batch in tqdm(loader):
#         rna_input_ids = batch["rna_input_ids"].to(device)
#         cnv_input_ids = batch["cnv_input_ids"].to(device)
#         backbone_outputs = model.backbone_forward(rna_input_ids, cnv_input_ids)
#         sample_features = model._mean_pool_backbone_features(backbone_outputs)
#         _embeddings = model._encode_sample_features(sample_features)
#
#         embeddings.append(_embeddings)


# %%

embeddings = torch.cat(embeddings)

# %%

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/all_dataset.pt"
)

data["embeddings"] = embeddings

# %%

torch.save(
    data,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/all_embeddings.pt",
)
