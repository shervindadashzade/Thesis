import pandas as pd
import numpy as np

# %%
path = "/mnt/hdd/Shervin/Thesis/code_ae/data/uq1000_feature.csv"

code_ae_inputs = pd.read_csv(path)
code_ae_inputs

samples = code_ae_inputs["Sample"]

tcga_samples = list(filter(lambda x: "TCGA" in x, samples))
ccle_samples = list(filter(lambda x: "ACH" in x, samples))

len(tcga_samples)
len(ccle_samples)

gene_symbols = code_ae_inputs.columns[1:]

gene_symbols

tcga_data = pd.read_csv(
    "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/tcga_all.csv", index_col=0
)

len(tcga_samples)
tcga_data["identifier"].apply(lambda x: x[:-1]).isin(tcga_samples).sum()

ccle_data = pd.read_csv(
    "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/ccle_all.csv", index_col=0
)

len(ccle_samples)

len(ccle_data)

ccle_data["identifier"].isin(ccle_samples).sum()

len(ccle_data)

len(ccle_samples)

len(set(ccle_data["identifier"]))

(ccle_data["identifier"].value_counts() > 1).sum()

ref = "ACH-002475"

a = ccle_data.loc[ccle_data["identifier"] == ref, :].iloc[0]
b = ccle_data.loc[ccle_data["identifier"] == ref, :].iloc[1]

a

b

ccle_data = ccle_data.groupby(by="identifier").mean()
ccle_data = ccle_data.reset_index()

ccle_data

len(ccle_samples)

ccle_data[ccle_data["identifier"].isin(ccle_samples)]
