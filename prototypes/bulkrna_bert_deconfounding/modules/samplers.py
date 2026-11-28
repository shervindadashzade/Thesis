from collections import defaultdict
import random
from torch.utils.data import Sampler


from collections import defaultdict
from torch.utils.data import Sampler
import random


class CancerTypeBalancedBatchSampler(Sampler):
    """
    Creates exactly `num_batches` batches where:

      - every batch belongs to exactly one cancer type
      - every batch contains equal numbers of TCGA and GDSC
      - only allowed cancer types are used
      - samples can be oversampled
      - TCGA samples come first, GDSC samples second
    """

    def __init__(
        self,
        dataset,
        batch_size,
        num_batches,
        allowed_cancer_types=None,
        tcga_label=0,
        gdsc_label=2,
        shuffle=True,
        seed=42,
    ):
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even.")

        if num_batches <= 0:
            raise ValueError("num_batches must be greater than 0.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batches = num_batches

        self.samples_per_dataset = batch_size // 2

        self.tcga_label = tcga_label
        self.gdsc_label = gdsc_label

        self.allowed_cancer_types = (
            set(allowed_cancer_types) if allowed_cancer_types is not None else None
        )

        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self._build_groups()

    def _build_groups(self):
        """
        groups[cancer_type][dataset_label] = [sample indices]
        """

        self.groups = defaultdict(lambda: defaultdict(list))

        for idx in range(len(self.dataset)):
            cancer_type = str(self.dataset.cancer_types[idx])
            dataset_label = int(self.dataset.dataset_labels[idx])

            if (
                self.allowed_cancer_types is not None
                and cancer_type not in self.allowed_cancer_types
            ):
                continue

            if dataset_label not in (
                self.tcga_label,
                self.gdsc_label,
            ):
                continue

            self.groups[cancer_type][dataset_label].append(idx)

        # Keep only cancer types that exist in both datasets
        self.groups = {
            cancer_type: groups
            for cancer_type, groups in self.groups.items()
            if (
                self.tcga_label in groups
                and self.gdsc_label in groups
                and len(groups[self.tcga_label]) > 0
                and len(groups[self.gdsc_label]) > 0
            )
        }

        if len(self.groups) == 0:
            raise ValueError("No cancer type contains samples from both TCGA and GDSC.")

        self.cancer_types = list(self.groups.keys())

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        for _ in range(self.num_batches):
            # Select one cancer type for this batch
            cancer_type = rng.choice(self.cancer_types)

            groups = self.groups[cancer_type]

            tcga_indices = groups[self.tcga_label]
            gdsc_indices = groups[self.gdsc_label]

            # Sample with replacement
            tcga_batch = rng.choices(
                tcga_indices,
                k=self.samples_per_dataset,
            )

            gdsc_batch = rng.choices(
                gdsc_indices,
                k=self.samples_per_dataset,
            )

            # IMPORTANT:
            # TCGA first, GDSC second.
            batch = tcga_batch + gdsc_batch

            yield batch

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        self.epoch = epoch
