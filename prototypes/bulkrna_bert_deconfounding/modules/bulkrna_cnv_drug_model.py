import torch.nn as nn
import torch
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBertConfig,
)
from prototypes.bulkrna_bert_deconfounding.modules.bulkrna_cnv_model import (
    BulkRNACNVBert,
    SelfAttentionBlock,
)
from prototypes.bulkrna_bert_deconfounding.modules.cross_attention import (
    CrossAttentionBlock,
)
from prototypes.bulkrna_bert_deconfounding.modules.model import SelfAttentionBlock


class BulkRNACNVBertDrug(nn.Module):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        drugs_embedding_dim=768,
        num_cross_attention_layers=2,
    ):
        super().__init__()
        self.config = BulkRNACNVBertConfig.from_pretrained(repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.backbone = BulkRNACNVBert(self.config)
        self.backbone.eval()
        self.drugs_embedding_dim = drugs_embedding_dim
        self.num_cross_attention_layers = num_cross_attention_layers

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.durgs_projection_layer = nn.Linear(
            self.drugs_embedding_dim, self.config.embed_dim
        )

        self.cross_attention_layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    num_heads=self.config.num_attention_heads,
                    embed_dim=self.config.embed_dim,
                    key_size=self.config.key_size,
                    ffn_embed_dim=self.config.ffn_embed_dim,
                )
                for _ in range(self.num_cross_attention_layers)
            ]
        )

        self.ic50_head = nn.Linear(self.config.embed_dim, 1)
        self.mse_loss = nn.MSELoss(reduction="mean")

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # always keep frozen backbone in eval
        return self

    def load_backbone_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"]
        new_state_dict = {}
        for key in state_dict:
            if key.startswith("model."):
                new_key = key[len("model.") :]
            else:
                new_key = key
            new_state_dict[new_key] = state_dict[key]

        self.backbone.load_state_dict(new_state_dict)

    def forward(self, rna_input_ids, cnv_input_ids, drugs_embeddings):
        with torch.no_grad():
            embeddings = self.backbone(rna_input_ids, cnv_input_ids)["embeddings_4"]

        attended_drugs_embeddings = self.durgs_projection_layer(drugs_embeddings)
        for cross_layer in self.cross_attention_layers:
            attended_drugs_embeddings = cross_layer(
                attended_drugs_embeddings, embeddings
            )["embeddings"]

        out = {}
        out["embeddings"] = attended_drugs_embeddings
        out["ic50"] = self.ic50_head(attended_drugs_embeddings)
        return out

    def loss(self, out, ic50_labels):
        return self.mse_loss(out["ic50"], ic50_labels.unsqueeze(-1))


class BulkRNACNVBertDrugV2(nn.Module):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        drugs_embedding_dim=768,
        num_cross_attention_layers=2,
    ):
        super().__init__()
        self.config = BulkRNACNVBertConfig.from_pretrained(repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.backbone = BulkRNACNVBert(self.config)
        self.backbone.eval()
        self.drugs_embedding_dim = drugs_embedding_dim
        self.num_cross_attention_layers = num_cross_attention_layers

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.genes_projection_layer = nn.Linear(
            self.config.embed_dim, self.drugs_embedding_dim
        )

        self.cross_attention_layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    num_heads=self.config.num_attention_heads,
                    embed_dim=self.drugs_embedding_dim,
                    key_size=self.config.key_size * 3,
                    ffn_embed_dim=self.drugs_embedding_dim * 2,
                )
                for _ in range(self.num_cross_attention_layers)
            ]
        )

        self.ic50_head = nn.Sequential(
            nn.Linear(
                self.drugs_embedding_dim + self.config.embed_dim,
                self.drugs_embedding_dim,
            ),
            nn.GELU(),
            nn.Linear(self.drugs_embedding_dim, 1),
        )
        self.mse_loss = nn.MSELoss(reduction="mean")

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # always keep frozen backbone in eval
        return self

    def load_backbone_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"]
        new_state_dict = {}
        for key in state_dict:
            if key.startswith("model."):
                new_key = key[len("model.") :]
            else:
                new_key = key
            new_state_dict[new_key] = state_dict[key]

        self.backbone.load_state_dict(new_state_dict)

    def forward(self, rna_input_ids, cnv_input_ids, drugs_embeddings):
        with torch.no_grad():
            embeddings = self.backbone(rna_input_ids, cnv_input_ids)["embeddings_4"]

        mean_embed = embeddings.mean(dim=1, keepdim=True)
        embeddings = self.genes_projection_layer(embeddings)

        attended_drugs_embeddings = drugs_embeddings
        for cross_layer in self.cross_attention_layers:
            attended_drugs_embeddings = cross_layer(
                attended_drugs_embeddings, embeddings
            )["embeddings"]

        out = {}
        concated_features = torch.concat(
            [
                attended_drugs_embeddings,
                mean_embed.expand(
                    1, attended_drugs_embeddings.shape[1], mean_embed.shape[-1]
                ),
            ],
            dim=-1,
        )

        out["ic50"] = self.ic50_head(concated_features)
        return out

    def loss(self, out, ic50_labels):
        return torch.sqrt(self.mse_loss(out["ic50"], ic50_labels.unsqueeze(-1)))


class BulkRNACNVBertDrugV3(nn.Module):
    def __init__(
        self,
        repo_name="InstaDeepAI/BulkRNABert",
        drugs_embedding_dim=768,
        num_layers=2,
    ):
        super().__init__()
        self.config = BulkRNACNVBertConfig.from_pretrained(repo_name)
        self.config.embeddings_layers_to_save = (4,)
        self.backbone = BulkRNACNVBert(self.config)
        self.backbone.eval()
        self.drugs_embedding_dim = drugs_embedding_dim
        self.num_layers = num_layers

        self.drug_token_bias = nn.Parameter(torch.zeros(self.config.embed_dim))

        self.drug_token = nn.Parameter(torch.randn(1, 1, self.config.embed_dim))

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.durgs_projection_layer = nn.Linear(
            self.drugs_embedding_dim, self.config.embed_dim
        )

        self.attention_layers = nn.ModuleList(
            [
                SelfAttentionBlock(
                    num_heads=self.config.num_attention_heads,
                    embed_dim=self.config.embed_dim,
                    ffn_embed_dim=self.config.ffn_embed_dim,
                    key_size=self.config.key_size,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.ic50_head = nn.Sequential(
            nn.Linear(self.config.embed_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
        )
        self.mse_loss = nn.MSELoss(reduction="mean")

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def load_backbone_from_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"]
        new_state_dict = {}
        for key in state_dict:
            if key.startswith("model."):
                new_key = key[len("model.") :]
            else:
                new_key = key
            new_state_dict[new_key] = state_dict[key]

        self.backbone.load_state_dict(new_state_dict)

    def forward(self, rna_input_ids, cnv_input_ids, drugs_embeddings):
        with torch.no_grad():
            embeddings = self.backbone(rna_input_ids, cnv_input_ids)["embeddings_4"]

        drugs_embeddings = self.durgs_projection_layer(drugs_embeddings)

        drugs_embeddings = drugs_embeddings.unsqueeze(1)
        drug_token = self.drug_token.expand(drugs_embeddings.size(0), -1, -1)
        drugs_embeddings = drugs_embeddings + drug_token

        # print("without drug token:", embeddings.shape)
        embeddings = torch.cat([drugs_embeddings, embeddings], dim=1)
        # print("with drug token:", embeddings.shape)

        for attn_layer in self.attention_layers:
            embeddings = attn_layer(embeddings, embeddings, embeddings)["embeddings"]

        out = {}
        # out["embeddings"] = embeddings
        out["ic50"] = self.ic50_head(embeddings[:, 0, :])
        return out

    def loss(self, out, ic50_labels):
        return torch.sqrt(self.mse_loss(out["ic50"], ic50_labels.unsqueeze(-1)))
