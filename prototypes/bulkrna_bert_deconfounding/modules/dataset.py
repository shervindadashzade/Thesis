from torch.utils.data import Dataset, Sampler, DataLoader
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from prototypes.bulkrna_bert_deconfounding.modules.samplers import (
    CancerTypeBalancedBatchSampler,
)
import torch
from prototypes.bulkrna_bert_deconfounding.modules.utils import mask_input_ids
import numpy as np
import lightning as L


class RNASeqDataset(Dataset):
    def __init__(self, dataset_path: str, mask_percentage=0.15, mask_token_id=65):
        self.dataset_path = dataset_path
        self.mask_percentage = mask_percentage
        self.mask_token_id = mask_token_id
        dataset = torch.load(dataset_path, weights_only=False)
        contains_cnv = sum(["cnv" in key for key in dataset]) > 0
        _dataset = {}
        if contains_cnv:
            for key in dataset:
                if "rna" in key:
                    compatible_key = key[len("rna_") :]
                    _dataset[compatible_key] = dataset[key]
                if key in ["dataset_labels", "identifiers"]:
                    _dataset[key] = dataset[key]
            dataset = _dataset

        self.input_ids = dataset["input_ids"]
        self.dataset_labels = dataset["dataset_labels"]
        self.identifiers = dataset["identifiers"]
        self.masked_indices = None
        if "masked_indices" in dataset:
            self.masked_indices = dataset["masked_indices"]

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        input_ids = self.input_ids[idx].long()
        dataset_label = self.dataset_labels[idx]
        identifier = self.identifiers[idx]
        if self.masked_indices is None:
            out = mask_input_ids(
                input_ids,
                mask_percentage=self.mask_percentage,
                mask_token_id=self.mask_token_id,
            )
        else:
            masked_indices = self.masked_indices[idx]
            input_ids = input_ids.clone()
            labels = torch.full_like(input_ids, fill_value=-100)
            labels[masked_indices] = input_ids[masked_indices]
            input_ids[masked_indices] = self.mask_token_id
            out = {"input_ids": input_ids, "labels": labels}

        out["dataset_labels"] = dataset_label
        out["identifiers"] = identifier
        return out

    def __repr__(self) -> str:
        return f"RNASeqDataset loaded: {self.dataset_path}"


class RNASeqCNVDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        mask_percentage=0.15,
        rna_mask_token_id=65,
        cnv_mask_token_id=5,
        return_no_mask=False,
    ):
        self.return_no_mask = return_no_mask
        self.dataset_path = dataset_path
        self.mask_percentage = mask_percentage
        self.rna_mask_token_id = rna_mask_token_id
        self.cnv_mask_token_id = cnv_mask_token_id
        dataset = torch.load(dataset_path, weights_only=False)
        self.rna_input_ids = dataset["rna_input_ids"]
        self.cnv_input_ids = dataset["cnv_input_ids"]
        self.dataset_labels = dataset["dataset_labels"]
        self.identifiers = dataset["identifiers"]
        self.rna_masked_indices = None
        self.cnv_masked_indices = None
        if "cancer_types" in dataset:
            self.cancer_types = dataset["cancer_types"]
        else:
            self.cancer_types = None

        if "rna_masked_indices" in dataset:
            self.rna_masked_indices = dataset["rna_masked_indices"]
            self.cnv_masked_indices = dataset["cnv_masked_indices"]

    def __len__(self):
        return self.rna_input_ids.shape[0]

    def __getitem__(self, idx):
        rna_input_ids = self.rna_input_ids[idx].long()
        cnv_input_ids = self.cnv_input_ids[idx].long()
        dataset_label = self.dataset_labels[idx]
        identifier = self.identifiers[idx]
        out = {}
        if self.rna_masked_indices is None:
            rna_out = mask_input_ids(
                rna_input_ids,
                mask_percentage=self.mask_percentage,
                mask_token_id=self.rna_mask_token_id,
            )
            cnv_out = mask_input_ids(
                cnv_input_ids,
                mask_percentage=self.mask_percentage,
                mask_token_id=self.cnv_mask_token_id,
                max_bin_id=4,
                do_not_use_zeros=False,
            )
            out["rna_input_ids"] = rna_out["input_ids"]
            out["rna_labels"] = rna_out["labels"]

            out["cnv_input_ids"] = cnv_out["input_ids"]
            out["cnv_labels"] = cnv_out["labels"]
            out["rna_input_ids_no_mask"] = rna_input_ids
            out["cnv_input_ids_no_mask"] = cnv_input_ids
        else:
            rna_masked_indices = self.rna_masked_indices[idx]
            cnv_masked_indices = self.cnv_masked_indices[idx]
            rna_input_ids = rna_input_ids.clone()
            cnv_input_ids = cnv_input_ids.clone()
            rna_labels = torch.full_like(rna_input_ids, fill_value=-100)
            cnv_labels = torch.full_like(cnv_input_ids, fill_value=-100)
            if self.mask_percentage > 0:
                rna_labels[rna_masked_indices] = rna_input_ids[rna_masked_indices]
                cnv_labels[cnv_masked_indices] = cnv_input_ids[cnv_masked_indices]
                rna_input_ids[rna_masked_indices] = self.rna_mask_token_id
                cnv_input_ids[cnv_masked_indices] = self.cnv_mask_token_id

            out = {
                "rna_input_ids": rna_input_ids,
                "rna_labels": rna_labels,
                "cnv_input_ids": cnv_input_ids,
                "cnv_labels": cnv_labels,
            }

        out["dataset_labels"] = dataset_label.reshape(1)
        out["identifiers"] = identifier
        out["cancer_types"] = (
            self.cancer_types[idx] if self.cancer_types is not None else None
        )
        out["cancer_types"] = str(out["cancer_types"])
        return out

    def __repr__(self) -> str:
        return f"RNASeqDataset loaded: {self.dataset_path}"


class CyclingBalancedBatchSampler(Sampler):
    def __init__(self, dataset_labels, batch_size):
        self.dataset_labels = dataset_labels
        self.batch_size = batch_size

        assert batch_size % 2 == 0

        self.half_batch = self.batch_size // 2

        self.tcga_indices = torch.where(self.dataset_labels == 0)[0]
        self.ccle_indices = torch.where(self.dataset_labels == 1)[0]

        self.ccle_pointer = 0

        self._shufle_ccle()

    def _shufle_ccle(self):
        self.ccle_perm = self.ccle_indices[torch.randperm(len(self.ccle_indices))]
        self.ccle_pointer = 0

    def __iter__(self):
        tcga_perm = self.tcga_indices[torch.randperm(len(self.tcga_indices))]

        num_batches = len(tcga_perm) // self.half_batch

        for i in range(num_batches):
            tcga_batch = tcga_perm[i * self.half_batch : (i + 1) * self.half_batch]

            if self.ccle_pointer + self.half_batch > len(self.ccle_perm):
                self._shufle_ccle()

            ccle_batch = self.ccle_perm[
                self.ccle_pointer : self.ccle_pointer + self.half_batch
            ]

            self.ccle_pointer += self.half_batch

            batch = torch.cat([tcga_batch, ccle_batch])
            batch = batch[torch.randperm(len(batch))]

            yield batch

    def __len__(self):
        return len(self.tcga_indices) // self.half_batch


class CyclingBalancedBatchSamplerThreeDataset(Sampler):
    def __init__(self, dataset_labels, batch_size):
        self.dataset_labels = dataset_labels
        self.batch_size = batch_size

        assert batch_size % 3 == 0, "Batch size must be divisible by 3"

        self.per_dataset = batch_size // 3

        self.tcga_indices = torch.where(self.dataset_labels == 0)[0]
        self.ccle_indices = torch.where(self.dataset_labels == 1)[0]
        self.gdsc_indices = torch.where(self.dataset_labels == 2)[0]

        self.ccle_pointer = 0
        self.gdsc_pointer = 0

        self._shuffle_ccle()
        self._shuffle_gdsc()

    def _shuffle_ccle(self):
        self.ccle_perm = self.ccle_indices[torch.randperm(len(self.ccle_indices))]
        self.ccle_pointer = 0

    def _shuffle_gdsc(self):
        self.gdsc_perm = self.gdsc_indices[torch.randperm(len(self.gdsc_indices))]
        self.gdsc_pointer = 0

    def __iter__(self):
        tcga_perm = self.tcga_indices[torch.randperm(len(self.tcga_indices))]

        num_batches = len(tcga_perm) // self.per_dataset

        for i in range(num_batches):
            tcga_batch = tcga_perm[i * self.per_dataset : (i + 1) * self.per_dataset]

            if self.ccle_pointer + self.per_dataset > len(self.ccle_perm):
                self._shuffle_ccle()

            ccle_batch = self.ccle_perm[
                self.ccle_pointer : self.ccle_pointer + self.per_dataset
            ]
            self.ccle_pointer += self.per_dataset

            if self.gdsc_pointer + self.per_dataset > len(self.gdsc_perm):
                self._shuffle_gdsc()

            gdsc_batch = self.gdsc_perm[
                self.gdsc_pointer : self.gdsc_pointer + self.per_dataset
            ]
            self.gdsc_pointer += self.per_dataset

            batch = torch.cat([tcga_batch, ccle_batch, gdsc_batch])
            batch = batch[torch.randperm(len(batch))]

            yield batch

    def __len__(self):
        return len(self.tcga_indices) // self.per_dataset


class RNASeqDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        batch_size=64,
        num_workers=4,
        balance_three_datasets=False,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balance_three_dataset = balance_three_datasets

    def setup(self, stage=None):
        self.train_dataset = RNASeqDataset(self.train_path)
        self.val_dataset = RNASeqDataset(self.val_path)
        self.test_dataset = RNASeqDataset(self.test_path)
        if self.balance_three_dataset:
            self.sampler = CyclingBalancedBatchSamplerThreeDataset(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )
        else:
            self.sampler = CyclingBalancedBatchSampler(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def state_dict(self):
        if self.sampler:
            if self.balance_three_dataset:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                    "gdsc_perm": self.sampler.gdsc_perm,
                    "gdsc_pointer": self.sampler.gdsc_pointer,
                }
            else:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                }
        else:
            return {}

    def load_state_dict(self, state_dict):
        if not self.sampler:
            self.setup()
        if state_dict:
            self.sampler.ccle_pointer = state_dict["ccle_pointer"]
            self.sampler.ccle_perm = state_dict["ccle_perm"]
            if "gdsc_perm" in state_dict:
                self.sampler.gdsc_perm = state_dict["gdsc_perm"]
                self.sampler.gdsc_pointer = state_dict["gdsc_pointer"]


class RNASeqCNVDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        batch_size=64,
        num_workers=4,
        balance_three_datasets=False,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balance_three_dataset = balance_three_datasets

    def setup(self, stage=None):
        self.train_dataset = RNASeqCNVDataset(self.train_path)
        self.val_dataset = RNASeqCNVDataset(self.val_path)
        self.test_dataset = RNASeqCNVDataset(self.test_path)
        if self.balance_three_dataset:
            self.sampler = CyclingBalancedBatchSamplerThreeDataset(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )
        else:
            self.sampler = CyclingBalancedBatchSampler(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def state_dict(self):
        if self.sampler:
            if self.balance_three_dataset:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                    "gdsc_perm": self.sampler.gdsc_perm,
                    "gdsc_pointer": self.sampler.gdsc_pointer,
                }
            else:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                }
        else:
            return {}

    def load_state_dict(self, state_dict):
        if not self.sampler:
            self.setup()
        if state_dict:
            self.sampler.ccle_pointer = state_dict["ccle_pointer"]
            self.sampler.ccle_perm = state_dict["ccle_perm"]
            if "gdsc_perm" in state_dict:
                self.sampler.gdsc_perm = state_dict["gdsc_perm"]
                self.sampler.gdsc_pointer = state_dict["gdsc_pointer"]


class RNASeqCNVDeconfoundingCancerTypeDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        batch_size=64,
        num_workers=4,
        balance_three_datasets=False,
        allowed_cancer_types=None,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balance_three_dataset = balance_three_datasets
        self.allowed_cancer_types = allowed_cancer_types

    def setup(self, stage=None):
        self.train_dataset = RNASeqCNVDataset(self.train_path)
        self.train_dataset_without_masking = RNASeqCNVDataset(
            self.train_path, mask_percentage=0
        )
        self.val_dataset = RNASeqCNVDataset(self.val_path)
        self.test_dataset = RNASeqCNVDataset(self.test_path)
        if self.balance_three_dataset:
            self.sampler = CyclingBalancedBatchSamplerThreeDataset(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )
        else:
            self.sampler = CyclingBalancedBatchSampler(
                self.train_dataset.dataset_labels, batch_size=self.batch_size
            )

    def train_dataloader(self):
        mlm_loader = DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        mmd_batch_sampler = CancerTypeBalancedBatchSampler(
            self.train_dataset_without_masking,
            self.batch_size,
            len(mlm_loader),
            self.allowed_cancer_types,
        )
        mmd_loader = DataLoader(
            self.train_dataset_without_masking,
            batch_sampler=mmd_batch_sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        return CombinedLoader(
            {
                "mlm": mlm_loader,
                "mmd": mmd_loader,
            },
            mode="min_size",
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def state_dict(self):
        if self.sampler:
            if self.balance_three_dataset:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                    "gdsc_perm": self.sampler.gdsc_perm,
                    "gdsc_pointer": self.sampler.gdsc_pointer,
                }
            else:
                return {
                    "ccle_pointer": self.sampler.ccle_pointer,
                    "ccle_perm": self.sampler.ccle_perm,
                }
        else:
            return {}

    def load_state_dict(self, state_dict):
        if not self.sampler:
            self.setup()
        if state_dict:
            self.sampler.ccle_pointer = state_dict["ccle_pointer"]
            self.sampler.ccle_perm = state_dict["ccle_perm"]
            if "gdsc_perm" in state_dict:
                self.sampler.gdsc_perm = state_dict["gdsc_perm"]
                self.sampler.gdsc_pointer = state_dict["gdsc_pointer"]


class RNASeqCNVDeconfoundingDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        predict_path=None,
        batch_size=64,
        num_workers=4,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        if predict_path is not None:
            self.predict_path = predict_path
        else:
            self.predict_path = test_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_dataset = RNASeqCNVDataset(self.train_path, return_no_mask=True)
        self.val_dataset = RNASeqCNVDataset(self.val_path, mask_percentage=0)
        self.test_dataset = RNASeqCNVDataset(self.test_path, mask_percentage=0)
        self.predict_dataset = RNASeqCNVDataset(self.predict_path, mask_percentage=0)
        self.sampler = CyclingBalancedBatchSamplerThreeDataset(
            self.train_dataset.dataset_labels, batch_size=self.batch_size
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def state_dict(self):
        if self.sampler:
            return {
                "ccle_pointer": self.sampler.ccle_pointer,
                "ccle_perm": self.sampler.ccle_perm,
            }
        else:
            return {}

    def load_state_dict(self, state_dict):
        if not self.sampler:
            self.setup()
        if state_dict:
            self.sampler.ccle_pointer = state_dict["ccle_pointer"]
            self.sampler.ccle_perm = state_dict["ccle_perm"]


class DrugCellLineDataset(Dataset):
    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.dataset = torch.load(dataset_path, weights_only=False)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        sample["rna_input_ids"] = sample["rna_input_ids"].to(torch.long)
        sample["cnv_input_ids"] = sample["cnv_input_ids"].to(torch.long)
        return sample

    def __repr__(self) -> str:
        return f"DrugCellLine dataset loaded: {self.dataset_path}"


class DrugCellLineDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        predict_path=None,
        batch_size=1,
        num_workers=4,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.predict_path = predict_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_dataset = DrugCellLineDataset(self.train_path)
        self.val_dataset = DrugCellLineDataset(self.val_path)
        self.test_dataset = DrugCellLineDataset(self.test_path)
        if self.predict_path:
            self.predict_dataset = DrugCellLineDataset(self.predict_path)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def predict_dataloader(self):
        if self.predict_path:
            return DataLoader(
                self.predict_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        else:
            return None


class DrugCellLineDatasetV2(Dataset):
    def __init__(
        self,
        dataset_path: str,
        cosmic_to_omics_path="prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/cosmic_id_to_omics.pt",
        drug_id_to_embeddings_path="prototypes/bulkrna_bert_deconfounding/phase4-drug-response-prediction/data/drugs_id_to_embeddings.pt",
    ):
        self.dataset_path = dataset_path
        self.dataset = torch.load(dataset_path, weights_only=False)
        self.cosmic_id_to_omics = torch.load(cosmic_to_omics_path)
        self.drug_id_to_embeddings = torch.load(drug_id_to_embeddings_path)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        interaction = self.dataset[idx]
        cosmic_id = interaction["cosmic_id"]
        drug_id = interaction["drug_id"]
        ic50 = torch.tensor(interaction["ic50"], dtype=torch.float32)

        omics_data = self.cosmic_id_to_omics[cosmic_id]
        rna_input_ids = omics_data["rna_input_ids"].to(torch.long)
        cnv_input_ids = omics_data["cnv_input_ids"].to(torch.long)
        drug_embedding = self.drug_id_to_embeddings[drug_id].to(torch.float32)

        sample = {}
        sample["rna_input_ids"] = rna_input_ids
        sample["cnv_input_ids"] = cnv_input_ids
        sample["drug_embedding"] = drug_embedding
        sample["ic50"] = ic50
        return sample

    def __repr__(self) -> str:
        return f"DrugCellLine dataset loaded: {self.dataset_path}"


class DrugCellLineDataModuleV2(L.LightningDataModule):
    def __init__(
        self,
        train_path,
        val_path,
        test_path,
        predict_path=None,
        batch_size=16,
        num_workers=4,
        pin_memory=True,
    ):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.predict_path = predict_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def setup(self, stage=None):
        self.train_dataset = DrugCellLineDatasetV2(self.train_path)
        self.val_dataset = DrugCellLineDatasetV2(self.val_path)
        self.test_dataset = DrugCellLineDatasetV2(self.test_path)
        if self.predict_path:
            self.predict_dataset = DrugCellLineDatasetV2(self.predict_path)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def predict_dataloader(self):
        if self.predict_path:
            return DataLoader(
                self.predict_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
        else:
            return None
