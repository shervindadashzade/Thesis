import pandas as pd
import numpy as np
from scipy.spatial import transform
from bulkrna_bert.tokenizer import BinnedOmicTokenizer
from bulkrna_bert.model import BulkRNABert
import torch

repo = "InstaDeepAI/BulkRNABert"
tokenizer = BinnedOmicTokenizer.from_pretrained(repo)
model = BulkRNABert.from_pretrained(repo, cache_dir="hf_cache")

sample_df = pd.read_csv("bulkrna_bert/data/tcga_sample.csv")
expressions = sample_df.values[:, :-1].astype(np.float32)
expressions = np.log10(1 + expressions)
input_ids = tokenizer.batch_encode_plus(expressions, return_tensors="pt")["input_ids"]


device = "cuda:0"
model.eval()
model.to(device).to(torch.bfloat16)
# %%

x = input_ids[0].to(device).unsqueeze(0)
target_attention_layer = 1
with torch.no_grad():
    x = model.expression_embedding_layer(x)
    gene_indices = torch.arange(x.shape[1], device=device)
    gene_embeddings = model.gene_embedding_layer(gene_indices)
    gene_embeddings = model.fc_gene_embedding(gene_embeddings)
    x = x + gene_embeddings

    for idx, transformer in enumerate(model.transformer_layers):
        if idx == target_attention_layer:
            x = transformer.layer_norm_self_attention(x)
            mha_layer = transformer.mha
            key_heads = mha_layer.w_k(x).reshape(
                *x.shape[:-1], mha_layer.num_heads, mha_layer.key_size
            )
            query_heads = mha_layer.w_q(x).reshape(
                *x.shape[:-1], mha_layer.num_heads, mha_layer.key_size
            )
            attn_weights = (
                torch.softmax(
                    torch.einsum("BLHD, BMHD -> BHLM", query_heads, key_heads)
                    / torch.sqrt(torch.tensor(mha_layer.key_size)),
                    dim=-1,
                )
                .mean(axis=1)
                .squeeze()
                .cpu()
            )
            print(attn_weights.shape)
            break
        else:
            x = transformer(x)
            x = x["embeddings"]
            print(f"MHA attention layer {idx + 1} passed.")
    # print(x.shape)
# %%
gene_ids = sample_df.columns[:-1].tolist()

attn_weights = attn_weights.to(torch.float32).numpy()
# %%
for i in range(attn_weights.shape[0]):
    attn_weights[i, i] = 0
# %%
thresh = np.quantile(attn_weights, 0.999)
(attn_weights > thresh).sum()

attn_weights[50, :].argmax()

gene_ids[50]
gene_ids[18801]
gene_ids[10043]
