import os
import torch
from tqdm import tqdm
import pandas as pd
from transformers import AutoModel, AutoTokenizer


transcdr_data = pd.read_csv(
    "storage/transcdr/data/GDSC/data_processed/CDR_n156813.txt", sep="\t"
)

gdsc = pd.read_excel("/home/user/storage/Thesis/storage/GDSC/GDSC2.xlsx")

# %%

pairs = []
for idx, row in tqdm(
    gdsc[["COSMIC_ID", "SANGER_MODEL_ID"]].iterrows(), total=len(gdsc)
):
    pairs.append((row["COSMIC_ID"], row["SANGER_MODEL_ID"]))

pairs = list(set(pairs))

len(pairs)


cosmic_id_to_sanger_id_mapping = {pair[0]: pair[1] for pair in pairs}
sanger_id_to_cosmic_id_mapping = {
    value: key for key, value in cosmic_id_to_sanger_id_mapping.items()
}
# %%

molecular_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_domain/experiments/arcface_loss_mmd_reconstruction_v2/all_embeddings.pt"
)

# %%

molecular_embeddings["identifiers"]
# %%

len(set(cosmic_id_to_sanger_id_mapping.keys()))
len(set(cosmic_id_to_sanger_id_mapping.values()))

# %%

cosmic_id_to_embeddings = {}

for identifier, embedding in zip(
    molecular_embeddings["identifiers"], molecular_embeddings["embeddings"]
):
    if identifier in sanger_id_to_cosmic_id_mapping:
        cosmic_id = sanger_id_to_cosmic_id_mapping[identifier]
        cosmic_id_to_embeddings[cosmic_id] = embedding

# %%

len(cosmic_id_to_embeddings)

# %%

torch.save(
    cosmic_id_to_embeddings,
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/cosmic_id_to_embeddings.pt",
)

# %%

repo = "seyonec/ChemBERTa-zinc-base-v1"
chemberta_model = AutoModel.from_pretrained(repo)
tokenizer = AutoTokenizer.from_pretrained(repo)

chemberta_model.eval()
chemberta_model.to("cuda:0")

# %%

smiles = list(set(transcdr_data["smiles"].tolist()))
smiles_to_embeddings = {}
with torch.no_grad():
    for smile in tqdm(smiles):
        inputs = tokenizer(smile, return_tensors="pt").to("cuda:0")

        embedding = chemberta_model(**inputs).pooler_output.cpu()
        smiles_to_embeddings[smile] = embedding.squeeze()

# %%

torch.save(
    smiles_to_embeddings,
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/smiles_to_embeddings.pt",
)

# %%
