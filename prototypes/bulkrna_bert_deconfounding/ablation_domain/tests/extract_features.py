from torch._prims_common import check
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.arcface_loss_network import (
    CancerTypeNetwork,
)
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.mmd_loss_network import (
    MMDNetworkDomains,
)
from prototypes.bulkrna_bert_deconfounding.ablation_domain.dataset import (
    EmbeddingDataset,
)
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.arcface_mmd_network import (
    MMDArcFaceNetwork,
)
from torch.utils.data import DataLoader
import torch
import os


device = "cuda:0"
# checkpoint_dir = "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_between_cancer_types_with_reconstruction/checkpoints/best_loss_epoch=152_train_loss=6.4818.ckpt"
checkpoint_dir = "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction/checkpoints/best_loss_epoch=164_train_loss=6.4815.ckpt"
# checkpoint_dir = "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/mmd_loss_between_domains_and_reconcstruction/checkpoints/best_loss_epoch=102_train_loss=0.0000.ckpt"
checkpoint_dir = "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/checkpoints/best_loss_epoch=151_train_loss=6.4918.ckpt"
dataset_path = (
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/all_dataset.pt"
)
weights = torch.load(checkpoint_dir)["state_dict"]

_weights = {}
for key in weights:
    if key.startswith("model."):
        _weights[key[len("model.") :]] = weights[key]

weights = _weights

dataset = EmbeddingDataset(dataset_path)

model = MMDArcFaceNetwork()
model.load_state_dict(weights)

loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=4)

# %%
model.eval()
model = model.to(device)

embeddings = []
with torch.no_grad():
    for batch in loader:
        input_embeddings = batch["embeddings"].to(device)
        out = model(input_embeddings)
        # embeddings.append(out["normalized_embedding"])
        embeddings.append(out["embedding"])

# %%

embeddings = torch.cat(embeddings).cpu()

# %%

data = torch.load(dataset_path)

data["embeddings"] = embeddings

torch.save(
    data,
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt",
)
