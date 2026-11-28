from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_drug_model import (
    BulkRNACNVBertDrugV3,
)
from prototypes.bulkrna_bert_deconfounding.modules.dataset import (
    DrugCellLineDataModuleV2,
)
import torch


model = BulkRNACNVBertDrugV3()

device = "cuda:0"


model.to(device).to(torch.bfloat16)

dummy_rna_input_ids = torch.randint(0, 60, (1, 19062)).to(torch.long).to(device)
dummy_cnv_input_ids = torch.randint(0, 3, (1, 19062)).to(torch.long).to(device)
drug_embedding = torch.rand(1, 768).to(device).to(torch.bfloat16)


out = model(dummy_rna_input_ids, dummy_cnv_input_ids, drug_embedding)


train_path = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start_new_format/train.pt"
val_path = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start_new_format/val.pt"
test_path = "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start_new_format/test.pt"

datamodule = DrugCellLineDataModuleV2(train_path, val_path, test_path)


datamodule.setup()


train_loader = datamodule.train_dataloader()


for batch in train_loader:
    break
# %%
out = model(
    batch["rna_input_ids"].to(device),
    batch["cnv_input_ids"].to(device),
    batch["drug_embedding"].to(device).to(torch.bfloat16),
)
