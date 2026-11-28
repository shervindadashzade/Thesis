import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugResponseLinearModel(nn.Module):
    def __init__(
        self,
        molecular_dim: int = 128,
        drug_dim: int = 768,
        hidden_dim: int | None = None,
    ):
        super().__init__()

        self.molecular_dim = molecular_dim
        self.drug_dim = drug_dim
        self.input_dim = molecular_dim + drug_dim

        if hidden_dim is None:
            self.predictor = nn.Sequential(nn.Linear(self.input_dim, 1))
        else:
            self.predictor = nn.Sequential(
                nn.Linear(self.input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(
        self,
        molecular_embedding: torch.Tensor,
        drug_embedding: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        x = torch.cat(
            [molecular_embedding, drug_embedding],
            dim=-1,
        )

        lnic50 = self.predictor(x).squeeze(-1)

        output = {
            "lnic50": lnic50,
        }

        if labels is not None:
            labels = labels.float().view_as(lnic50)

            output["loss"] = F.mse_loss(
                lnic50,
                labels,
            )

        return output
