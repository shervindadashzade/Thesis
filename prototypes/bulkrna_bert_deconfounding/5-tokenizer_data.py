# %%
import pandas as pd
from prototypes.bulkrna_bert_deconfounding.dataset import BinnedOmicTokenizer
import numpy as np
# %%

tcga_train_rna_data.iloc[:, 1:].values.max()
tcga_val_rna_data.iloc[:, 1:].values.max()
tcga_test_rna_data.iloc[:, 1:].values.max()

tokenizer = BinnedOmicTokenizer.from_pretrained("InstaDeepAI/BulkRNABert")
tokenizer.normalization_factor += 1e-4

# laoding tcga data
tcga_train_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/train_rna_data.csv"
)
tcga_val_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/val_rna_data.csv"
)
tcga_test_rna_data = pd.read_csv(
    "prototypes/bulkrna_bert_deconfounding/data/TCGA/test_rna_data.csv"
)

# log in numpy is with base e, so we can use the change base rule, using np.log and np.log1p because numerically is more stable
tcga_train_rna_data.iloc[:, 1:] = np.log1p(tcga_train_rna_data.iloc[:, 1:]) / np.log(10)
tcga_val_rna_data.iloc[:, 1:] = np.log1p(tcga_val_rna_data.iloc[:, 1:]) / np.log(10)
tcga_test_rna_data.iloc[:, 1:] = np.log1p(tcga_test_rna_data.iloc[:, 1:]) / np.log(10)


tcga_train_tokenized_rna_data = tokenizer.batch_encode_plus(
    tcga_train_rna_data.iloc[:, 1:].values
)["input_ids"]
tcga_val_tokenized_rna_data = tokenizer.batch_encode_plus(
    tcga_val_rna_data.iloc[:, 1:].values
)["input_ids"]
tcga_test_tokenized_rna_data = tokenizer.batch_encode_plus(
    tcga_test_rna_data.iloc[:, 1:].values
)["input_ids"]
