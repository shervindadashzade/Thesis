import torch
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.ablation_drug_response.models import (
    DrugResponseInteractionModel,
)

molecular_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/data/molecular_data.pt"
)
drug_data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/data/drug_data.pt"
)

weights = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/runs/final_run/best_loss_epoch=210_val_loss=1.2342.ckpt"
)["state_dict"]

model = DrugResponseInteractionModel()

_weights = {}

for key in weights:
    if key.startswith("model."):
        new_key = key[len("model.") :]
        _weights[new_key] = weights[key]

weights = _weights

model.load_state_dict(weights)

device = "cuda:0"
model.eval()
model.to(device)

# %%

identifiers = []
cancer_types = []
drug_names = []
preds = []
with torch.no_grad():
    for idx, molecular_embedding in tqdm(
        enumerate(molecular_data["embeddings"]), total=len(molecular_data["embeddings"])
    ):
        drug_embeddings = drug_data["embeddings"].to(device)
        molecular_embedding = molecular_embedding.repeat(
            drug_embeddings.shape[0], 1
        ).to(device)

        out = model(molecular_embedding, drug_embeddings)
        preds.extend(out["pred"].tolist())
        identifiers.extend(
            [molecular_data["identifiers"][idx]] * drug_embeddings.shape[0]
        )
        cancer_types.extend(
            [molecular_data["cancer_types"][idx]] * drug_embeddings.shape[0]
        )
        drug_names.extend(drug_data["names"])

# %%

df = pd.DataFrame(
    {
        "tcga_identifier": identifiers,
        "cancer_type": cancer_types,
        "drug_name": drug_names,
        "pred": preds,
    }
)

df.to_csv(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/plots/patient_drug_response.csv",
    index=False,
)
