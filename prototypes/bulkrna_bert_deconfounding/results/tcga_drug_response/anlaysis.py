import pandas as pd
from tqdm import tqdm
import numpy as np
import json

df = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/plots/patient_drug_response.csv"
)

df


drugs = df["drug_name"].unique().tolist()

# filtered_drugs = ['SL 0101-1','SB 216763', 'AZD8055', 'ZM-447439', 'YK 4-279', 'BMS-754807','(5Z)-7-Oxozeaenol', 'Vorinostat', 'Temozolomide','PD-173074','Sunitinib', 'AICAR', 'BX-795', 'PF-4708671','LY317615','AZD7762','AZD6482','Sorafenib','Nilotinib', 'JNK Inhibitor VIII','PLX4720', 'Axitinib', 'AG-014699', 'Tamoxifen', 'TW 37', 'AZ628', 'Camptothecin','PD-0325901','PD-0332991', 'RO-3306', 'Paclitaxel',''

cancer_types = df["cancer_type"].unique().tolist()

# %%

cancer_type = "LUSC"
cancer_df = df[df["cancer_type"] == cancer_type]
# %%
drug_result = {}
for drug_name in tqdm(drugs):
    drug_df = df[df["drug_name"] == drug_name]
    q_5 = np.quantile(drug_df["pred"].tolist(), 0.05)
    cancer_drug_df = cancer_df[cancer_df["drug_name"] == drug_name]
    num = (cancer_drug_df["pred"] < q_5).sum()
    fraction = num / len(cancer_drug_df)
    drug_result[drug_name] = int(fraction * 100)

# %%
sorted(drug_result.values())

# %%

for drug in drug_result:
    if drug_result[drug] >= 27:
        print(drug, f"{drug_result[drug]}%")

# %%

thresholds = {
    "LUSC": 25,
    "GBM": 50,
    "OV": 8,
    "LUAD": 20,
    "PRAD": 30,
    "BLCA": 20,
    "TGCT": 25,
    "ESCA": 20,
    "PAAD": 40,
    "KIRP": 40,
    "LIHC": 80,
    "CESC": 40,
    "SARC": 30,
    "BRCA": 8,
    "THYM": 20,
    "MESO": 20,
    "COREAD": 8,
    "STAD": 25,
    "SKCM": 80,
    "THCA": 60,
    "UCEC": 20,
    "HNSC": 20,
    "KIRC": 20,
    "LAML": 95,
    "LGG": 60,
    "KICH": 20,
    "UCS": 40,
    "ACC": 30,
    "PCPG": 40,
    "UVM": 70,
    "CHOL": 20,
    "DLBC": 27,
}

# %%
results = {}
for cancer_type in tqdm(cancer_types[1:]):
    cancer_df = df[df["cancer_type"] == cancer_type]
    drug_result = {}
    for drug_name in drugs:
        drug_df = df[df["drug_name"] == drug_name]
        q_5 = np.quantile(drug_df["pred"].tolist(), 0.05)
        cancer_drug_df = cancer_df[cancer_df["drug_name"] == drug_name]
        num = (cancer_drug_df["pred"] < q_5).sum()
        fraction = num / len(cancer_drug_df)
        drug_result[drug_name] = int(fraction * 100)
    threshold = thresholds[cancer_type]
    results[cancer_type] = []
    for drug in drug_result:
        if drug_result[drug] >= threshold:
            results[cancer_type].append((drug, drug_result[drug]))

# %%

results

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%

all_drugs = sorted(
    {drug for cancer_results in results.values() for drug, value in cancer_results}
)

# Initialize missing predictions with zero
matrix = pd.DataFrame(0.0, index=results.keys(), columns=all_drugs)

# Fill observed values
for cancer_type, cancer_results in results.items():
    for drug, value in cancer_results:
        matrix.loc[cancer_type, drug] = value / 100.0

print(matrix.shape)
print(matrix)

# %%

plt.figure(figsize=(24, 12))

sns.heatmap(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=True,
    yticklabels=True,
    cbar_kws={"label": "Normalized score"},
)

plt.xlabel("Drug")
plt.ylabel("Cancer type")
plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/plots/drug_response.png"
)

# %%

with open(
    "prototypes/bulkrna_bert_deconfounding/results/tcga_drug_response/plots/results.json",
    "w",
) as f:
    json.dump(results, f)
