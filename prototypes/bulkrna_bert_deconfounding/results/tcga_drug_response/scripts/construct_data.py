import torch
from tqdm import tqdm
import pandas as pd


molecular_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt"
)

molecular_embeddings.keys()

tcga_indices = torch.where(molecular_embeddings["dataset_labels"] == 0)[0]


tcga_data = {}
for key in molecular_embeddings:
    if isinstance(molecular_embeddings[key], list):
        tcga_data[key] = [
            molecular_embeddings[key][idx] for idx in tcga_indices.tolist()
        ]

    else:
        tcga_data[key] = molecular_embeddings[key][tcga_indices]

# %%

tcga_data.keys()

# %%

torch.save(
    tcga_data,
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/data/molecular_data.pt",
)

# %%

transcdr_data = pd.read_csv(
    "storage/transcdr/data/GDSC/data_processed/CDR_n156813.txt", sep="\t", index_col=0
)

transcdr_data.columns

drug_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/smiles_to_embeddings.pt"
)

# %%
drug_data = {}
drug_names = []
_drug_embeddings = []
drug_smiles = []
for smiles in tqdm(drug_embeddings):
    drug_name = transcdr_data[transcdr_data["smiles"] == smiles]["drug_name"].iloc[0]
    drug_names.append(drug_name)
    drug_smiles.append(smiles)
    _drug_embeddings.append(drug_embeddings[smiles])

# %%
drug_data["smiles"] = drug_smiles
drug_data["names"] = drug_names
drug_data["embeddings"] = torch.vstack(_drug_embeddings)

# %%

torch.save(
    drug_data,
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/data/drug_data.pt",
)
