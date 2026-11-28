from prototypes.bulkrna_bert_deconfounding.modules.dataset import DrugCellLineDataset


train_dataset = DrugCellLineDataset(
    "prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/warm_start/train.pt"
)


sample = train_dataset[0]

sample.keys()

sample["rna_input_ids"]
sample["cnv_input_ids"]

sample["drugs_embeddings"].dtype
sample["ic50"].dtype

len(train_dataset)
