import torch
import math


def mask_input_ids(
    input_ids: torch.Tensor,
    mask_percentage=0.15,
    mask_token_id=65,
    max_bin_id=63,
    only_mask=False,
    return_indices=False,
    do_not_use_zeros=True,
) -> dict:
    if mask_percentage == 0:
        return {
            "input_ids": input_ids,
            "labels": torch.full_like(input_ids, fill_value=-100),
        }
    input_ids = input_ids.clone()
    n_tokens = input_ids.size(0)

    # Randomly select positions
    if do_not_use_zeros:
        valid_indices = torch.nonzero(
            (input_ids != 0) & (input_ids != mask_token_id), as_tuple=False
        ).squeeze()
    else:
        valid_indices = torch.nonzero(
            input_ids != mask_token_id, as_tuple=False
        ).squeeze()

    num_to_mask = math.ceil(mask_percentage * valid_indices.size(0))

    selected_indices = valid_indices[
        torch.randperm(valid_indices.size(0))[:num_to_mask]
    ]
    # selected_indices = torch.randperm(n_tokens)[:num_to_mask]

    # 80% mask, 10% random, 10% unchanged
    n_mask = int(0.8 * num_to_mask)
    n_random = int(0.1 * num_to_mask)
    n_unchanged = num_to_mask - n_mask - n_random

    perm = torch.randperm(num_to_mask)
    mask_indices = selected_indices[perm[:n_mask]]
    random_indices = selected_indices[perm[n_mask : n_mask + n_random]]
    # unchanged_indices = selected_indices[perm[n_mask + n_random :]]

    # Prepare labels
    labels = torch.full_like(input_ids, -100)
    labels[selected_indices] = input_ids[selected_indices]

    if only_mask:
        input_ids[selected_indices] = mask_token_id
    else:
        # Apply masking
        input_ids[mask_indices] = mask_token_id
        input_ids[random_indices] = torch.randint(
            1, max_bin_id + 1, (n_random,), dtype=input_ids.dtype
        )

    output = {"input_ids": input_ids, "labels": labels}
    if return_indices:
        output["selected_indices"] = selected_indices
    return output
