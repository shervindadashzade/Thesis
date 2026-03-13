import pandas as pd
import numpy as np
import torch
# %%

tcga_input_ids = torch.load("bulkrna_bert/data/tcga_input_ids.pt")
gdsc_input_ids = torch.load("bulkrna_bert/data/gdsc_input_ids.pt")
ccle_input_ids = torch.load("bulkrna_bert/data/ccle_input_ids.pt")

# %%

tcga_input_ids.shape
gdsc_input_ids.shape
ccle_input_ids.shape
# %%

