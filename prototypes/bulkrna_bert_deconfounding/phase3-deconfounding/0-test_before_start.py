from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNACNVBertModel,
    BulkRNABertModel,
    RNASeqDataModule,
    RNASeqCNVDataModule,
)

import lightning as L

train_path = (
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/train_dataset.pt"
)
val_path = (
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/val_dataset.pt"
)
test_path = (
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/rna_version/test_dataset.pt"
)

rna_datamodule = RNASeqDataModule(
    train_path, val_path, test_path, num_workers=0, batch_size=14
)

rna_model = BulkRNABertModel()
# rna_model = BulkRNABertModel.load_from_checkpoint(
#     "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_loss_epoch=199_val_loss=1.5795.ckpt"
# )

trainer = L.Trainer(accelerator="gpu", devices=[0], precision="bf16-mixed")


result = trainer.test(rna_model, rna_datamodule)


# let's see the RNA+CNV results

train_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt"

rna_cnv_datamodule = RNASeqCNVDataModule(
    train_path, val_path, test_path, num_workers=0, batch_size=14
)

rna_cnv_model = BulkRNACNVBertModel.load_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)

trainer = L.Trainer(accelerator="gpu", devices=[0], precision="bf16-mixed")


result = trainer.test(rna_model, rna_cnv_datamodule)
