from torchmetrics.classification import BinaryAUROC
import torch

a = torch.zeros(92)
b = torch.ones(8)

labels = torch.cat([a])

preds = torch.rand_like(labels) * 10

auc = BinaryAUROC()

auc(preds, labels)

from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_deconfounding_model import (
    BulkRNACNVBertDeconfoundingBase,
)

model = BulkRNACNVBertDeconfoundingBase()

model.config
