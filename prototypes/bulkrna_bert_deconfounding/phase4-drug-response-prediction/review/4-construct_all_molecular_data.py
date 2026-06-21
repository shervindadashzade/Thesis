import pandas as pd
import torch

gdsc2 = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")


molecular_train_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/train_molecudar.pt"
)
molecular_val_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/val_molecudar.pt"
)
molecular_test_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/test_molecudar.pt"
)
# %%

molecular_data = {}
for key in molecular_train_data:
    for ds in [molecular_train_data, molecular_val_data, molecular_test_data]:
        if key == "identifiers":
            if key in molecular_data:
                molecular_data[key] += ds[key]
            else:
                molecular_data[key] = ds[key]
        else:
            if key in molecular_data:
                molecular_data[key] = torch.vstack([molecular_data[key], ds[key]])
            else:
                molecular_data[key] = ds[key]
# %%
len(molecular_data["identifiers"])
molecular_data["rna_input_ids"].shape
molecular_data["cnv_input_ids"].shape
# %%

torch.save(
    molecular_data,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/molecular_data.pt",
)
