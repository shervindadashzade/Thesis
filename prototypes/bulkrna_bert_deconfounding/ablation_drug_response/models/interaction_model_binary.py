import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugResponseInteractionBinaryModel(nn.Module):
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
        # --------------------------------------------------
        # Encode molecular representation
        # --------------------------------------------------
        h_molecular = self.molecular_encoder(molecular_embedding)

        # --------------------------------------------------
        # Encode drug representation
        # --------------------------------------------------
        h_drug = self.drug_encoder(drug_embedding)

        # --------------------------------------------------
        # Multiplicative interaction
        # --------------------------------------------------
        interaction = h_molecular * h_drug

        # --------------------------------------------------
        # Combine representations
        # --------------------------------------------------
        x = torch.cat(
            [
                h_molecular,
                h_drug,
                interaction,
            ],
            dim=-1,
        )

        # --------------------------------------------------
        # Binary classification logit
        # --------------------------------------------------
        logits = self.predictor(x).squeeze(-1)

        output = {
            "logits": logits,
            "pred": (torch.sigmoid(logits) >= 0.5).long(),
            "prob": torch.sigmoid(logits),
        }

        # --------------------------------------------------
        # Binary classification loss
        # --------------------------------------------------
        if labels is not None:
            labels = labels.float().view_as(logits)

            output["loss"] = F.binary_cross_entropy_with_logits(
                logits,
                labels,
            )

        return output
