import torch
import torch.nn as nn
import torch.nn.functional as F


class MMDNetworkDomains(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        latent_dim=None,
        mmd_sigma=1.0,
    ):
        super().__init__()

        assert embedding_dim % 2 == 0

        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim or embedding_dim // 2
        self.mmd_sigma = mmd_sigma

        self.encoder = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(embedding_dim * 2, self.latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, embedding_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def rbf_kernel(self, x, y):
        """
        RBF/Gaussian kernel.

        x: [N, D]
        y: [M, D]

        returns: [N, M]
        """
        distances = torch.cdist(x, y).pow(2)

        return torch.exp(-distances / (2 * self.mmd_sigma**2))

    def mmd_loss(self, x, y):
        """
        Unbiased-ish empirical MMD^2 between two distributions.
        """
        if x.size(0) < 2 or y.size(0) < 2:
            return x.new_zeros(())

        k_xx = self.rbf_kernel(x, x)
        k_yy = self.rbf_kernel(y, y)
        k_xy = self.rbf_kernel(x, y)

        # Remove diagonal terms for the within-domain kernels
        n = x.size(0)
        m = y.size(0)

        k_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (n * (n - 1))
        k_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (m * (m - 1))
        k_xy = k_xy.mean()

        return k_xx + k_yy - 2.0 * k_xy

    def domain_mmd_loss(self, z, dataset_labels):
        """
        Calculate MMD between every pair of domains and
        return their average.

        z:
            [B, latent_dim]

        dataset_labels:
            [B]
        """

        unique_domains = torch.unique(dataset_labels)

        if len(unique_domains) < 2:
            return z.new_zeros(())

        mmd_losses = []

        for i in range(len(unique_domains)):
            for j in range(i + 1, len(unique_domains)):
                domain_i = unique_domains[i]
                domain_j = unique_domains[j]

                z_i = z[dataset_labels == domain_i]
                z_j = z[dataset_labels == domain_j]

                if z_i.size(0) < 2 or z_j.size(0) < 2:
                    continue

                mmd = self.mmd_loss(z_i, z_j)

                mmd_losses.append(mmd)

        if len(mmd_losses) == 0:
            return z.new_zeros(())

        return torch.stack(mmd_losses).mean()

    def forward(self, x, dataset_labels=None):
        # Encode
        z = self.encode(x)

        # Decode
        reconstruction = self.decode(z)

        # Reconstruction loss
        reconstruction_loss = F.mse_loss(
            reconstruction,
            x,
        )

        # MMD loss
        if dataset_labels is not None:
            mmd_loss = self.domain_mmd_loss(
                z,
                dataset_labels,
            )
        else:
            mmd_loss = x.new_zeros(())

        return {
            "reconstruction": reconstruction,
            "embedding": z,
            "reconstruction_loss": reconstruction_loss,
            "domain_loss": mmd_loss,
        }
