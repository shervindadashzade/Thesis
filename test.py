import torch
from tqdm import tqdm
from prototypes.bulkrna_bert_deconfounding.modules import mask_input_ids


for subset in ["test", "val"]:
    path = f"prototypes/bulkrna_bert_deconfounding/phase3-deconfounding/all_data/{subset}_dataset.pt"
    data = torch.load(path)

    MASK_RNA_ID = 65
    CNV_MASK_ID = 5

    masking_percentage = 0.15
    rna_masked_indices = []
    cnv_masked_indices = []

    for rna_input_ids, cnv_input_ids in tqdm(
        zip(data["rna_input_ids"], data["cnv_input_ids"])
    ):
        rna_out = mask_input_ids(
            rna_input_ids,
            mask_percentage=masking_percentage,
            mask_token_id=MASK_RNA_ID,
            return_indices=True,
        )
        cnv_out = mask_input_ids(
            cnv_input_ids,
            mask_percentage=masking_percentage,
            mask_token_id=CNV_MASK_ID,
            max_bin_id=4,
            return_indices=True,
            do_not_use_zeros=False,
        )

        rna_masked_indices.append(rna_out["selected_indices"])
        cnv_masked_indices.append(cnv_out["selected_indices"])

    data["rna_masked_indices"] = rna_masked_indices
    data["cnv_masked_indices"] = cnv_masked_indices

    torch.save(data, path)

