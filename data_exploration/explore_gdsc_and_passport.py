# %%
import pandas as pd

gdsc_dataset = pd.read_excel("storage/GDSC/GDSC2.xlsx")

sanger_ids_in_gdsc_dataset = list(set(gdsc_dataset["SANGER_MODEL_ID"]))

passport_rna_data = pd.read_csv(
    "storage/GDSC/rna_seq_passports/rnaseq_merged_rsem_tpm_20250922.csv"
)
sanger_ids_in_passport = list(passport_rna_data.columns[3:])

sanger_ids_in_both = list(
    set(sanger_ids_in_passport).intersection(set(sanger_ids_in_gdsc_dataset))
)

len(sanger_ids_in_both) / len(sanger_ids_in_gdsc_dataset) * 100


len(sanger_ids_in_gdsc_dataset) - len(sanger_ids_in_both)

a = list(set(sanger_ids_in_gdsc_dataset) - set(sanger_ids_in_both))

gdsc_dataset["SANGER_MODEL_ID"].value_counts()[a]
