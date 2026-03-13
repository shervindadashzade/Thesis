#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#%%
ccle_path = 'bulkrna_bert/data/ccle_all.csv'
gdsc_path = 'bulkrna_bert/data/gdsc_all.csv'
tcga_path = 'bulkrna_bert/data/tcga_all.csv'
#%%
ccle_log2p1_expressions = pd.read_csv(ccle_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
gdsc_log2p1_expressions = pd.read_csv(gdsc_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
tcga_tpm_expressions = pd.read_csv(tcga_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
#%%
tcga_log2p1_expressions = np.log2(tcga_tpm_expressions + 1)
#%%
gdsc_log2p1_expressions = gdsc_log2p1_expressions[gdsc_log2p1_expressions > 0]
ccle_log2p1_expressions = ccle_log2p1_expressions[ccle_log2p1_expressions > 0]
tcga_log2p1_expressions = tcga_log2p1_expressions[tcga_log2p1_expressions > 0]
#%%
n_bins = 100
gdsc_hist, gdsc_bin = np.histogram(gdsc_log2p1_expressions, bins=n_bins)
ccle_hist, ccle_bin = np.histogram(ccle_log2p1_expressions, bins=n_bins)
tcga_hist, tcga_bin = np.histogram(tcga_log2p1_expressions, bins=n_bins)
# %%
gdsc_bin_centers = (gdsc_bin[:-1] + gdsc_bin[1:]) / 2
ccle_bin_centers = (ccle_bin[:-1] + ccle_bin[1:]) / 2
tcga_bin_centers = (tcga_bin[:-1] + tcga_bin[1:]) / 2
#%%
gdsc_hist = gdsc_hist / gdsc_hist.sum()
ccle_hist = ccle_hist / ccle_hist.sum()
tcga_hist = tcga_hist / tcga_hist.sum()
# %%
plt.figure(figsize=(8, 5))
plt.plot(gdsc_bin_centers, gdsc_hist, label='GDSC', alpha=0.8)
plt.plot(ccle_bin_centers, ccle_hist, label='CCLE', alpha=0.8)
plt.plot(tcga_bin_centers, tcga_hist, label='TCGA', alpha=0.8)
plt.xlabel("log2(TPM + 1) Expression")
plt.ylabel("Normalized Frequency")
plt.title("Expression Distribution Comparison: GDSC vs CCLE vs TCGA Log2p1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
#%%
ccle_log2p1_expressions = pd.read_csv(ccle_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
gdsc_log2p1_expressions = pd.read_csv(gdsc_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
tcga_tpm_expressions = pd.read_csv(tcga_path, index_col=0).drop(['identifier'], axis=1).values.astype(np.float32)
#%%
tcga_log10p1_expressions = np.log10(tcga_tpm_expressions + 1)
#%%
gdsc_log2p1_expressions = gdsc_log2p1_expressions[gdsc_log2p1_expressions > 0]
ccle_log2p1_expressions = ccle_log2p1_expressions[ccle_log2p1_expressions > 0]
tcga_log10p1_expressions = tcga_log10p1_expressions[tcga_log10p1_expressions > 0]
#%%
n_bins = 100
gdsc_hist, gdsc_bin = np.histogram(gdsc_log2p1_expressions, bins=n_bins)
ccle_hist, ccle_bin = np.histogram(ccle_log2p1_expressions, bins=n_bins)
tcga_hist, tcga_bin = np.histogram(tcga_log10p1_expressions, bins=n_bins)
# %%
gdsc_bin_centers = (gdsc_bin[:-1] + gdsc_bin[1:]) / 2
ccle_bin_centers = (ccle_bin[:-1] + ccle_bin[1:]) / 2
tcga_bin_centers = (tcga_bin[:-1] + tcga_bin[1:]) / 2
#%%
gdsc_hist = gdsc_hist / gdsc_hist.sum()
ccle_hist = ccle_hist / ccle_hist.sum()
tcga_hist = tcga_hist / tcga_hist.sum()
# %%
plt.figure(figsize=(8, 5))
plt.plot(gdsc_bin_centers, gdsc_hist, label='GDSC', alpha=0.8)
plt.plot(ccle_bin_centers, ccle_hist, label='CCLE', alpha=0.8)
plt.plot(tcga_bin_centers, tcga_hist, label='TCGA', alpha=0.8)
plt.xlabel("log2(TPM + 1) Expression")
plt.ylabel("Normalized Frequency")
plt.title("Expression Distribution Comparison: GDSC vs CCLE Log2p1 vs TCGA Log10p1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %%
