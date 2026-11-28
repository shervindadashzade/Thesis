import torch
from torch.utils.data import Sampler


class BalancedDomainBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        batch_size,
        shuffle=True,
    ):
        super().__init__()

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Convert 0.0, 1.0, 2.0 -> 0, 1, 2
        self.labels = dataset.dataset_labels.long()

        # Actual domain IDs
        self.domains = torch.unique(self.labels).tolist()

        self.num_domains = len(self.domains)

        if self.num_domains != 3:
            raise ValueError(
                f"Expected 3 domains, found {self.num_domains}: {self.domains}"
            )

        if batch_size % self.num_domains != 0:
            raise ValueError(
                f"batch_size={batch_size} must be divisible by {self.num_domains}"
            )

        self.samples_per_domain = batch_size // self.num_domains

        # Global dataset indices for each domain
        self.domain_indices = {}

        for domain in self.domains:
            indices = torch.where(self.labels == domain)[0].tolist()

            self.domain_indices[domain] = indices

            print(f"Domain {domain}: {len(indices)} samples")

        # Number of batches per epoch.
        #
        # The largest domain determines the epoch length.
        # Smaller domains are sampled with replacement after
        # their indices have been exhausted.
        self.num_batches = max(
            len(indices) // self.samples_per_domain
            for indices in self.domain_indices.values()
        )

    def __iter__(self):
        # Create shuffled pools
        pools = {}

        for domain in self.domains:
            pool = self.domain_indices[domain].copy()

            if self.shuffle:
                permutation = torch.randperm(len(pool)).tolist()

                pool = [pool[i] for i in permutation]

            pools[domain] = pool

        pointers = {domain: 0 for domain in self.domains}

        for _ in range(self.num_batches):
            batch = []

            for domain in self.domains:
                pool = pools[domain]
                pointer = pointers[domain]

                remaining = len(pool) - pointer

                if remaining >= self.samples_per_domain:
                    # Take consecutive GLOBAL dataset indices
                    selected = pool[pointer : pointer + self.samples_per_domain]

                    pointers[domain] += self.samples_per_domain

                else:
                    # Domain exhausted.
                    #
                    # IMPORTANT:
                    # Sample POSITIONS from the pool and then
                    # convert those positions to GLOBAL indices.
                    random_positions = torch.randint(
                        low=0,
                        high=len(pool),
                        size=(self.samples_per_domain,),
                    ).tolist()

                    selected = [pool[i] for i in random_positions]

                batch.extend(selected)

            # Shuffle order within batch
            if self.shuffle:
                permutation = torch.randperm(len(batch)).tolist()

                batch = [batch[i] for i in permutation]

            # ------------------------------------------------
            # Safety check
            # ------------------------------------------------

            batch_tensor = torch.tensor(
                batch,
                dtype=torch.long,
            )

            batch_labels = self.labels[batch_tensor]

            counts = torch.stack(
                [(batch_labels == domain).sum() for domain in self.domains]
            )

            assert torch.all(counts == self.samples_per_domain), (
                f"Invalid batch!\n"
                f"Domains: {self.domains}\n"
                f"Counts: {counts.tolist()}\n"
                f"Expected: {self.samples_per_domain}"
            )

            yield batch

    def __len__(self):
        return self.num_batches
