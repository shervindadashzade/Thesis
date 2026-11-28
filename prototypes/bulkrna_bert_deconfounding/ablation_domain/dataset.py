import torch
from torch.utils.data import Dataset, DataLoader
from lightning import LightningDataModule
from prototypes.bulkrna_bert_deconfounding.ablation_domain.modules.samplers import (
    BalancedDomainBatchSampler,
)


class EmbeddingDataModule(LightningDataModule):
    def __init__(self, train_path, val_path, test_path, batch_size=64, num_workers=0):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str):
        self.train_dataset = EmbeddingDataset(self.train_path)
        self.val_dataset = EmbeddingDataset(self.val_path)
        self.test_dataset = EmbeddingDataset(self.test_path)

    def train_dataloader(self):
        sampler = BalancedDomainBatchSampler(
            self.train_dataset, batch_size=self.batch_size
        )
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_sampler=sampler,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class EmbeddingDataset(Dataset):
    def __init__(self, dataset_path):
        dataset = torch.load(dataset_path)
        self.cancer_types = dataset["cancer_types"]
        self.embeddings = dataset["embeddings"]
        self.dataset_labels = dataset["dataset_labels"]

    def __getitem__(self, idx):
        embeddings = self.embeddings[idx]
        cancer_types = str(self.cancer_types[idx])
        dataset_labels = self.dataset_labels[idx]

        sample = {
            "embeddings": embeddings,
            "cancer_types": cancer_types,
            "dataset_labels": dataset_labels,
        }

        return sample

    def __len__(self):
        return self.embeddings.shape[0]


# %%
if __name__ == "__main__":
    dataset = EmbeddingDataset(
        "prototypes/bulkrna_bert_deconfounding/ablation_domain/data/train_dataset.pt"
    )
    batch_sampler = BalancedDomainBatchSampler(dataset, batch_size=66)
    loader = DataLoader(dataset, batch_sampler=batch_sampler)

    for batch in loader:
        d1 = (batch["dataset_labels"] == 0).sum()
        d2 = (batch["dataset_labels"] == 1).sum()
        d3 = (batch["dataset_labels"] == 2).sum()
        assert d1 == d2
        assert d1 == d3
