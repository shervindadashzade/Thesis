import torch
import numpy as np
from tqdm import tqdm, trange
import matplotlib.pyplot as plt

data = torch.load(
    "prototypes/bulkrna_bert_deconfounding/phase2-cnv-gdsc/data/train_dataset.pt",
    weights_only=False,
)


rna_input_ids = data["rna_input_ids"]

# %%

counts = {}
for i in trange(1, 65):
    c = (rna_input_ids == i).sum().item()
    counts[i] = c
# %%

plt.figure()
plt.plot(counts.keys(), counts.values())
plt.savefig(
    "prototypes/bulkrna_bert_deconfounding/results/cnv/plots/gdsc_train_dist.png"
)
