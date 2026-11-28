import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugResponseInteractionModel(nn.Module):
    def __init__(
        self,
        molecular_dim: int = 128,
        drug_dim: int = 768,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.molecular_encoder = nn.Sequential(
            nn.Linear(molecular_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

        self.predictor = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        molecular_embedding,
        drug_embedding,
        labels=None,
    ):
        h_molecular = self.molecular_encoder(molecular_embedding)
        h_drug = self.drug_encoder(drug_embedding)

        interaction = h_molecular * h_drug

        x = torch.cat(
            [
                h_molecular,
                h_drug,
                interaction,
            ],
            dim=-1,
        )

        lnic50 = self.predictor(x).squeeze(-1)

        output = {"pred": lnic50}

        if labels is not None:
            labels = labels.float().view_as(lnic50)
            output["loss"] = F.mse_loss(lnic50, labels)

        return output


class DrugResponseInteractionWithABSModel(nn.Module):
    def __init__(
        self,
        molecular_dim=128,
        drug_dim=768,
        latent_dim=128,
        hidden_dim=128,
        dropout=0.2,
    ):
        super().__init__()

        self.molecular_encoder = nn.Sequential(
            nn.Linear(molecular_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.drug_encoder = nn.Sequential(
            nn.Linear(drug_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        interaction_dim = latent_dim * 4

        self.predictor = nn.Sequential(
            nn.Linear(interaction_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        molecular_embedding,
        drug_embedding,
        labels=None,
    ):
        molecular_embedding = F.normalize(molecular_embedding, p=2, dim=-1)
        drug_embedding = F.normalize(drug_embedding, p=2, dim=-1)

        h_molecular = self.molecular_encoder(molecular_embedding)
        h_drug = self.drug_encoder(drug_embedding)

        interaction = torch.cat(
            [
                h_molecular,
                h_drug,
                h_molecular * h_drug,
                torch.abs(h_molecular - h_drug),
            ],
            dim=-1,
        )

        lnic50 = self.predictor(interaction).squeeze(-1)

        output = {"lnic50": lnic50}

        if labels is not None:
            labels = labels.float().view_as(lnic50)
            output["loss"] = F.mse_loss(lnic50, labels)

        return output
