import numpy as np
import pandas as pd
from transformers import AutoConfig
import torch
from prototypes.bulkrna_bert_deconfounding.modules import (
    BulkRNABert,
    BinnedOmicTokenizer,
)

repo_name = "InstaDeepAI/BulkRNABert"
# Load model and tokenizer.

config = AutoConfig.from_pretrained(
    "InstaDeepAI/BulkRNABert",
    trust_remote_code=True,
)
config.embeddings_layers_to_save = (4,)  # last transformer layer

tokenizer = BinnedOmicTokenizer.from_pretrained(repo_name)
# %%

model = BulkRNABert.from_pretrained("InstaDeepAI/BulkRNABert", config=config)
# %%

gene_expression_array = (
    pd.read_csv("bulkrna_bert/data/tcga_sample.csv")
    .drop(["identifier"], axis=1)
    .to_numpy()[:1, :]
)
gene_expression_array

gene_expression_array = np.log10(1 + gene_expression_array)

assert gene_expression_array.shape[1] == config.n_genes

gene_expression_ids = tokenizer.batch_encode_plus(
    gene_expression_array, return_tensors="pt"
)["input_ids"]

gene_expression_ids

device = "cuda:0"
torch.cuda.get_device_name(device)

model = model.to(device)

gene_expression_ids = gene_expression_ids.to(device)
model.eval()
# %%
zero_tokens = gene_expression_ids == 0  # [B, L]

attn_mask = zero_tokens[:, None, None, :] | zero_tokens[:, None, :, None]


with torch.no_grad():
    out = model(gene_expression_ids, attention_mask=attn_mask)

# %%
mask_id = 65
selected_gene_idx = torch.randint(0, gene_expression_ids.shape[1], (1,)).item()
masked_gene_expression_ids = gene_expression_ids.clone()
masked_gene_expression_ids[0, selected_gene_idx] = mask_id
model.eval()
with torch.no_grad():
    out = model(masked_gene_expression_ids)
predicted = torch.argmax(out["logits"], dim=-1)
print(selected_gene_idx)
print("Original value", gene_expression_ids[0, selected_gene_idx])
print("Predicted value", predicted[0, selected_gene_idx])
