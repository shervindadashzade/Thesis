from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset


train_with_masking_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/train_dataset.pt"
)
train_without_masking_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/train_dataset.pt",
    mask_percentage=0,
)

# %%
