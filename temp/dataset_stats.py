import pandas as pd
import numpy as np

import os

tcga_train = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)

tcga_train["identifier"].map(lambda x: "-".join(x.split("-")[:-1])).nunique()
tcga_train.shape[0]

expression_values = np.log10(tcga_train.iloc[:, 1:].values + 1)

round(expression_values.mean(), 3).item()
round(expression_values.max(), 3).item()
round(expression_values.std(), 3).item()

# %%
tcga_train = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)

tcga_train["identifier"].map(lambda x: "-".join(x.split("-")[:-1])).nunique()
tcga_train.shape[0]

expression_values = np.log10(tcga_train.iloc[:, 1:].values + 1)

round(expression_values.mean(), 3).item()
round(expression_values.max(), 3).item()
round(expression_values.std(), 3).item()
