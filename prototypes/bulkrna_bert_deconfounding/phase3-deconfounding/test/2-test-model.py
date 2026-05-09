from prototypes.bulkrna_bert_deconfounding.modules.bulrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingBase,
)
import torch

model = BulkRNACNVBertDeconfoundingBase()

model.load_backbone_from_checkpoint(
    "checkpoints/phase2-cnv/best_rna_all_f1_epoch=199_rna_ALL_F1=0.4157.ckpt"
)

device = "cuda:0"

dummy_rna_inputs = torch.randint(0, 66, (1, 19062)).to(device)
dummy_cnv_inputs = torch.randint(0, 6, (1, 19062)).to(device)

model.to(device).to(torch.bfloat16)

out = model(dummy_rna_inputs, dummy_cnv_inputs)

print(out)
