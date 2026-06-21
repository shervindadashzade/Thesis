from transformers import AutoTokenizer, AutoModel
import torch
from tqdm import tqdm
import json
import pandas as pd

gdsc2 = pd.read_csv(
    "storage/transcdr/data/GDSC/data_processed/CDR_n156813.txt", sep="\t", index_col=0
)

drug_ids = gdsc2["drug_id"].unique().tolist()
# %%

drug_id_to_smiles = {}
for drug_id in drug_ids:
    smiles = gdsc2[gdsc2["drug_id"] == drug_id].iloc[0]["smiles"]
    drug_id_to_smiles[drug_id] = smiles

# %%

repo_name = "seyonec/ChemBERTa-zinc-base-v1"
tokenizer = AutoTokenizer.from_pretrained(repo_name, trust_remote_code=True)
model = AutoModel.from_pretrained(repo_name, trust_remote_code=True)
model.eval()
# %%

drug_embeddings = {}
for drug_id, smiles in tqdm(drug_id_to_smiles.items()):
    inputs = tokenizer(smiles, return_tensors="pt").to("cpu")
    inputs.input_ids = inputs.input_ids.to("cpu")
    with torch.no_grad():
        out = model(**inputs)
    drug_embeddings[drug_id] = out["pooler_output"].squeeze()
# %%

torch.save(
    drug_embeddings,
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs_id_to_embeddings.pt",
)
