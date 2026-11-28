#!/usr/bin/env fish

for fold in (seq 1 10)
    python -m prototypes.bulkrna_bert_deconfounding.ablation_drug_response.train_binary \
        --dataset_path prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/transcdr_classification/cold_scaffold/fold$fold \
        --batch_size 64 \
        --gpu_idx 1 &

    sleep 2
end

wait
