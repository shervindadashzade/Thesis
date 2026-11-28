from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqCNVDataModule,
)
from prototypes.bulkrna_bert_deconfounding.report.module import BulkRNACNVBertModel
import lightning as L

train_path = "prototypes/bulkrna_bert_deconfounding/report/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/report/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/report/data/test_dataset.pt"

datamodule = RNASeqCNVDataModule(
    train_path, val_path, test_path, batch_size=14, num_workers=0
)

model = BulkRNACNVBertModel.load_from_checkpoint(
    # "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt",
    "checkpoints/phase2-cnv-gdsc/best_rna_all_f1_epoch=48_rna_ALL_F1=0.4020.ckpt",
    save_embeddings=True,
)


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    deterministic=True,
)


# trainer.validate(model, datamodule)
trainer.test(model, datamodule)
