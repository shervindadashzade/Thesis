from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset
from prototypes.bulkrna_bert_deconfounding.modules.samplers import (
    CancerTypeBalancedBatchSampler,
)
from torch.utils.data import DataLoader


train_dataset_with_masking = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/train_dataset.pt"
)


mlm_dataloader = DataLoader(train_dataset_with_masking, batch_size=10, shuffle=True)


# %%

for batch in mlm_dataloader:
    print(batch)
    break

# %%

train_dataset_without_masking = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type/data/test_dataset.pt",
    mask_percentage=0,
)

labels_for_mmd = [
    "BLCA",
    "BRCA",
    "CESC",
    "COREAD",
    "ESCA",
    "GBM",
    "HNSCA",
    "KIRC",
    "LAML",
    "LGG",
    "LIHC",
    "LUAD",
    "LUSC",
    "OV",
    "PAAD",
    "SKCM",
    "STAD",
    "THCA",
    "UCEC",
]
sampler = CancerTypeBalancedBatchSampler(
    train_dataset_without_masking,
    batch_size=12,
    num_batches=100,
    allowed_cancer_types=labels_for_mmd,
)
tcga_gdsc_loader = DataLoader(train_dataset_without_masking, batch_sampler=sampler)
# %%
for idx, batch in enumerate(tcga_gdsc_loader):
    print(batch["cancer_types"])
    print(batch["dataset_labels"])
    if idx == 8:
        break
