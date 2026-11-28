from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqCNVDeconfoundingDataModule,
)
from tqdm import tqdm

train_path = "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase3-deconfounding-mmd-cancer-type-arcface/data/test_dataset.pt"


datamodule = RNASeqCNVDeconfoundingDataModule(
    train_path, val_path, test_path, batch_size=9, num_workers=0
)

datamodule.setup()

train_loader = datamodule.train_dataloader()


batch = next(iter(train_loader))


# %%


for batch in tqdm(train_loader):
    a = (batch["dataset_labels"] == 0).sum()
    b = (batch["dataset_labels"] == 1).sum()
    c = (batch["dataset_labels"] == 2).sum()

    assert a == b
    assert b == c
