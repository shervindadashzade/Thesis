import pandas as pd
import json
from tqdm import tqdm
import pubchempy as pcp

gdsc2 = pd.read_csv("prototypes/bulkrna_bert_deconfounding/data/GDSC/GDSC2.csv")
drugs = gdsc2["DRUG_NAME"].unique()

drug_smiles_dict = {}


def get_smiles_robust(drug_name):
    # Try exact name
    try:
        compound = pcp.get_compounds(drug_name, "name")[0]
        return compound.canonical_smiles
    except:
        pass

    # Clean and retry (remove parentheses, extra info)
    clean_name = drug_name.split("(")[0].strip()
    if clean_name != drug_name:
        try:
            compound = pcp.get_compounds(clean_name, "name")[0]
            return compound.canonical_smiles
        except:
            pass

    # Try as PubChem CID if it looks numeric
    if drug_name.replace("-", "").isdigit():
        try:
            compound = pcp.Compound.from_cid(int(drug_name.replace("-", "")))
            return compound.canonical_smiles
        except:
            pass

    return None


progbar = tqdm(drugs)
for drug in progbar:
    try:
        progbar.set_description(drug)
        smiles = get_smiles_robust(drug)
        drug_smiles_dict[drug] = smiles
    except Exception as e:
        print(f"Drug {drug} failed due to {e}")
        drug_smiles_dict[drug] = None


for drug_name, smiles in drug_smiles_dict.items():
    if smiles is None:
        print(drug_name)
with open(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs_smiles.json",
    "w",
) as f:
    json.dump(drug_smiles_dict, f)
