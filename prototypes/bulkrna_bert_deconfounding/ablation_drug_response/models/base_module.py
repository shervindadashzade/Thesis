import lightning as L
import torch
import torch.nn.functional as F


class DrugResponseLightningModule(L.LightningModule):
    def __init__(
        self,
        model,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
    ):
        super().__init__()

        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.save_hyperparameters(ignore=["model"])

    def forward(
        self,
        molecular_embedding: torch.Tensor,
        drug_embedding: torch.Tensor,
    ):
        return self.model(
            molecular_embedding=molecular_embedding,
            drug_embedding=drug_embedding,
        )

    def training_step(self, batch, batch_idx):
        output = self.model(
            molecular_embedding=batch["molecular_embedding"],
            drug_embedding=batch["drug_embedding"],
            labels=batch["label"],
        )

        loss = output["loss"]

        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["label"]),
        )

        return loss

    def validation_step(self, batch, batch_idx):
        output = self.model(
            molecular_embedding=batch["molecular_embedding"],
            drug_embedding=batch["drug_embedding"],
            labels=batch["label"],
        )

        loss = output["loss"]

        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["label"]),
        )

        return {
            "loss": loss,
            "predictions": output["pred"],
            "targets": batch["label"],
        }

    def test_step(self, batch, batch_idx):
        output = self.model(
            molecular_embedding=batch["molecular_embedding"],
            drug_embedding=batch["drug_embedding"],
            labels=batch["labels"],
        )

        loss = output["loss"]

        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["label"]),
        )

        return {
            "loss": loss,
            "predictions": output["pred"],
            "targets": batch["label"],
        }

    def predict_step(self, batch, batch_idx):
        output = self.model(
            molecular_embedding=batch["molecular_embedding"],
            drug_embedding=batch["drug_embedding"],
        )

        return {"predictions": output["pred"], "targets": batch["label"]}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        return optimizer
