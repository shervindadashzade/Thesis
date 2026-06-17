import torch


ds = torch.load("prototypes/bulkrna_bert_deconfounding/phase2-cnv/data/test_dataset.pt")

ds["rna_masked_indices"][0]
