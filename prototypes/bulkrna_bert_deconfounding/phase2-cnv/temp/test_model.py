from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertModel,
    RNASeqCNVDataModule,
)
import lightning as L

module = BulkRNACNVBertModel()

module.load_from_bulkrna_checkpoint(
    "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_acc_ccle_epoch=195_CCLE_Accuracy=0.3859.ckpt"
)

# %%
train_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"

val_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"
datamodule = RNASeqCNVDataModule(
    train_path, val_path, test_path, batch_size=14, num_workers=2
)

# %%

trainer = L.Trainer(accelerator="gpu", devices=[1], precision="bf16-mixed")
result = trainer.validate(module, datamodule)
