import torch
from prototypes.bulkrna_bert_deconfounding.modules import (
    RNASeqDataModule,
)
from prototypes.bulkrna_bert_deconfounding.modules import BulkRNABertModel
import lightning as L

train_path = "prototypes/bulkrna_bert_deconfounding/report/data/train_dataset.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/report/data/val_dataset.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/report/data/test_dataset.pt"

datamodule = RNASeqDataModule(train_path, val_path, test_path, batch_size=14)

model = BulkRNABertModel(includes_gdsc=True, save_embeddings=True)

checkpoint_path = "checkpoints/phase1-pretrain-tcga-ccle-experiment-1/best_loss_epoch=199_val_loss=1.5795.ckpt"

checkpoint = torch.load(checkpoint_path)

model.load_state_dict(checkpoint["state_dict"])


trainer = L.Trainer(
    accelerator="gpu",
    devices=[0],
    precision="bf16-mixed",
    deterministic=True,
)


# trainer.validate(model, datamodule)
trainer.test(model, datamodule)
