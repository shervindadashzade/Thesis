import torch
import pandas as pd
import lightning as L
from torch.utils.data import Dataset, DataLoader


cosmic_id_to_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/cosmic_id_to_embeddings.pt"
)
smiles_to_embeddings = torch.load(
    "prototypes/bulkrna_bert_deconfounding/ablation_drug_response/data/smiles_to_embeddings.pt"
)


class DrugResponseDataset(Dataset):
    def __init__(self, path: str):
        self.path = path
        self.df = pd.read_csv(path, sep="\t")
        # Keep only COSMIC IDs for which we have molecular embeddings
        self.df["COSMIC_ID"] = self.df["COSMIC_ID"].astype(int)
        self.df = self.df[
            self.df["COSMIC_ID"].isin(cosmic_id_to_embeddings)
        ].reset_index(drop=True)

        self.task = "regression" if "regression" in self.path else "classification"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        smile = self.df.iloc[idx]["smiles"]
        cosmic_id = int(self.df.iloc[idx]["COSMIC_ID"])

        molecular_embedding = cosmic_id_to_embeddings[cosmic_id]
        drug_embedding = smiles_to_embeddings[smile]

        label_key = "lnIC50" if self.task == "regression" else "Label"

        label = self.df.iloc[idx][label_key].item()

        return {
            "molecular_embedding": molecular_embedding,
            "drug_embedding": drug_embedding,
            "label": label,
        }


class DrugResponseDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path: str,
        val_path: str,
        test_path: str,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
    ):
        super().__init__()

        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and num_workers > 0

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str | None = None):
        if stage in (None, "fit"):
            self.train_dataset = DrugResponseDataset(self.train_path)
            self.val_dataset = DrugResponseDataset(self.val_path)

        if stage in (None, "test"):
            self.test_dataset = DrugResponseDataset(self.test_path)

        if stage == "predict":
            self.test_dataset = DrugResponseDataset(self.test_path)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
