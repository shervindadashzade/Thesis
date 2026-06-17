from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingMMD,
)
import torch

model = BulkRNACNVBertDeconfoundingMMD()

model.load_backbone_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)


# %%
device = "cuda:0"
model = model.to(device).to(torch.bfloat16)
dummy_rna_inputs = torch.randint(0, 64, (4, 19062)).to(device)
dummy_cnv_inputs = torch.randint(0, 5, (4, 19062)).to(device)
# %%
out = model(dummy_rna_inputs, dummy_cnv_inputs)

dataset_labels = torch.tensor([1, 1, 0, 0])

loss = model.loss_mmd(out, dataset_labels)
