from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingBase,
)
import torch


model = BulkRNACNVBertDeconfoundingBase()

device = "cuda:0"
dummy_rna_input_ids = torch.randint(0, 66, (1, 19062)).to(device)
dummy_cnv_input_ids = torch.randint(0, 6, (1, 19062)).to(device)

model.to(device)

out = model(dummy_rna_input_ids, dummy_cnv_input_ids)

model.reconstruction_loss(out)

model.loss_orthogonality(out)
