from prototypes.bulkrna_bert_deconfounding.modules import RNASeqCNVDataModule
from tqdm import tqdm
import torch

train_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"
# %%

datamodule = RNASeqCNVDataModule(train_path, val_path, test_path, 4)
datamodule.setup()

train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
# %%
labels = []
for batch in tqdm(val_loader):
    labels.append(batch["cnv_labels"])
# %%
values = []
for label in tqdm(labels):
    for value in label[0]:
        values.append(value.item())
# %%
print(set(values))
