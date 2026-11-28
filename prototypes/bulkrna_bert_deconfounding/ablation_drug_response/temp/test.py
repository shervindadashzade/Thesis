import pandas as pd
import torch

cosmic_id_to_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/cosmic_id_to_embeddings.pt"
)
smiles_to_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/smiles_to_embeddings.pt"
)


df = pd.read_csv(
    # "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_regression/warm_start/fold1/train.txt",
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_classification/cold_cell/fold1/train.txt",
    sep="\t",
)

df["COSMIC_ID"]


cosmic_id = int(df.iloc[0]["COSMIC_ID"])

cosmic_embedding = cosmic_id_to_embeddings[cosmic_id]

smile = df.iloc[0]["smiles"]
smile_embedding = smiles_to_embeddings[smile]

lnic50 = df.iloc[0]["lnIC50"].item()
