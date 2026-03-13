# %%
import pandas as pd
import numpy as np

# %%
ccle_model_info = pd.read_csv("storage/CCLE/Model.csv")
ccle_model_info

gdsc_dataset = pd.read_excel("storage/GDSC/GDSC2.xlsx")

gdsc_dataset.iloc[0, :]

passport_rna_data = pd.read_csv(
    "storage/GDSC/rna_seq_passports/rnaseq_merged_rsem_tpm_20250922.csv"
)

passport_rna_data_model_names = passport_rna_data.iloc[0, 3:].values
passport_rna_data_sanger_ids = passport_rna_data.columns[3:]

ccle_rna_data = pd.read_csv(
    "storage/CCLE/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
)

ccle_rna_data_model_ids = ccle_rna_data["ModelID"].values
ccle_rna_data_sanger_ids = list(
    map(
        lambda x: ccle_model_info[ccle_model_info["ModelID"] == x][
            "SangerModelID"
        ].values[0],
        ccle_rna_data_model_ids,
    )
)
# %%
# Intersection gdsc and passport rna which I used
a = set(gdsc_dataset["SANGER_MODEL_ID"])
len(a)  # 969
b = set(passport_rna_data_sanger_ids)
len(b)  # 1783

print(len(a.intersection(b)))  # 944
944 / 969 * 100
# %%
ccle_rna_data_sanger_ids
c = set(ccle_rna_data_sanger_ids)
len(c)  # 890

print(len(a.intersection(c)))  # 715
# %%

common_sanger_ids_gdsc_ccle = list(a.intersection(b))

sanger_id = common_sanger_ids_gdsc_ccle[0]
# %%
passport_index = np.where(passport_rna_data_sanger_ids == sanger_id)[0].item()
passport_rna_data[sanger_id]


passport_rna_data_sanger_ids
