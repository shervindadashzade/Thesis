from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm
import json


with open(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs_smiles.json"
) as f:
    drugs_smiles_dict = json.load(f)

device = "cuda:1"
repo_name = "seyonec/ChemBERTa-zinc-base-v1"
tokenizer = AutoTokenizer.from_pretrained(repo_name, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_name, trust_remote_code=True).to(device)

# %%
drug_names = []
drug_embeddings = []

for drug_name, smiles in tqdm(drugs_smiles_dict.items()):
    if smiles is not None:
        drug_names.append(drug_name)
        inputs = tokenizer(smiles, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        embeddings = out["pooler_output"].cpu()
        drug_embeddings.append(embeddings)

# %%
drug_embeddings = torch.vstack(drug_embeddings)
# %%
data = {"names": drug_names, "embeddings": drug_embeddings}

torch.save(
    data,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs.pt",
)
