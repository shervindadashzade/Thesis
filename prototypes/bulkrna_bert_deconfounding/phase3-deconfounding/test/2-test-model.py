from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingBase,
    BulkRNACNVBertDeconfoundingADV,
)
import torch

model = BulkRNACNVBertDeconfoundingADV()

model.load_backbone_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)

device = "cuda:0"

dummy_rna_inputs = torch.randint(0, 66, (5, 19062)).to(device)
dummy_cnv_inputs = torch.randint(0, 6, (5, 19062)).to(device)

model.to(device).to(torch.bfloat16)

out = model(dummy_rna_inputs, dummy_cnv_inputs)

base_loss = model.loss_base(out)
base_loss

dataset_labels = torch.tensor([0, 0, 1, 1])

model.loss_gen(out, dataset_labels)

critic_loss = model.loss_critic(out, dataset_labels)

print(out)
