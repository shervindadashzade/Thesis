import torch
import plotext as plt
import pandas as pd
import numpy as np
import plotext as plt

# %%
tcga_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/tcga_input_ids.pt"
ccle_path = "/mnt/hdd/Shervin/Thesis/bulkrna_bert/data/ccle_input_ids.pt"
# %%
tcga_input_ids = torch.load(tcga_path)
ccle_input_ids = torch.load(ccle_path)
# %%
tcga_input_ids
ccle_input_ids
# %%
ccle_counts = []
tcga_counts = []
num_bins = 64
for i in range(num_bins):
    ccle_counts.append((ccle_input_ids == i).sum().item())
    tcga_counts.append((tcga_input_ids == i).sum().item())
# %%
ccle_counts = np.array(ccle_counts).astype(np.float32)
tcga_counts = np.array(tcga_counts).astype(np.float32)
# %%
# %%
ccle_counts /= ccle_input_ids.shape[0]
tcga_counts /= tcga_input_ids.shape[0]
# %%
plt.bar(np.arange(64), tcga_counts, label="TCGA")
plt.bar(np.arange(64), ccle_counts, label="CCLE")
plt.show()
plt.clear_figure()
