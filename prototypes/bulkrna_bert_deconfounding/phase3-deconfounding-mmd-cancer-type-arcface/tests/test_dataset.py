from prototypes.bulkrna_bert_deconfounding.modules.dataset import RNASeqCNVDataset


train_dataset = RNASeqCNVDataset(
    "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/train_dataset.pt",
    return_no_mask=True,
)


# %%

sample = train_dataset[0]
