import torch
from torch.utils.data import DataLoader
from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from prototypes.bulkrna_bert_deconfounding.modules import BulkRNACNVBertModel
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    MultiHeadAttention,
)


# removing masks to extract embeddings...

train_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"

train_data = torch.load(train_path)
val_data = torch.load(val_path)
test_data = torch.load(test_path)

del val_data["rna_masked_indices"]
del val_data["cnv_masked_indices"]
del test_data["rna_masked_indices"]
del test_data["cnv_masked_indices"]


torch.save(
    train_data,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/train_dataset.pt",
)
torch.save(
    val_data,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/val_dataset.pt",
)
torch.save(
    test_data,
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/data/test_dataset.pt",
)

# %%
