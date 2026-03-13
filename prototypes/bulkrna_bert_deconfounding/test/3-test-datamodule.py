from prototypes.bulkrna_bert_deconfounding.modules import RNASeqDataModule
import os
from tqdm import tqdm

data_base_dir = "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data"
train_path = os.path.join(data_base_dir, "train_dataset.pt")
val_path = os.path.join(data_base_dir, "val_dataset.pt")
test_path = os.path.join(data_base_dir, "test_dataset.pt")


datamodule = RNASeqDataModule(
    train_path, val_path, test_path, batch_size=14, num_workers=2
)

datamodule.setup()
# %%
for b in tqdm(datamodule.train_dataloader()):
    input_ids = b["input_ids"]
    if input_ids.shape[0] != 14:
        break
# %%
for b in tqdm(datamodule.val_dataloader()):
    input_ids = b["input_ids"]
    if input_ids.shape[0] != 14:
        break
