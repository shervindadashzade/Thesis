from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNABertModel,
    RNASeqDataModule,
)
import os
import lightning as L

base_dir = "prototypes/bulkrna_bert_deconfounding/phase1-pretrain/data"
train_path = os.path.join(base_dir, "train_dataset.pt")
val_path = os.path.join(base_dir, "val_dataset.pt")
test_path = os.path.join(base_dir, "test_dataset.pt")
datamodule = RNASeqDataModule(
    train_path, val_path, test_path, batch_size=14, num_workers=2
)

model = BulkRNABertModel()
# model.load_from_checkpoint(
#     "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_acc_ccle_epoch=55_CCLE_Accuracy=0.3704.ckpt"
# )

trainer = L.Trainer(accelerator="gpu", devices=[0], precision="bf16-mixed")

result = trainer.test(model, datamodule)

for key, val in result[0].items():
    print(key, round(val, 3))
