
import torch
import torch.nn as nn


class ConditionalVAE(nn.Module):

    def __init__(
        self,
        input_dim=2,
        condition_dim=3,
        latent_dim=8,
        hidden_dim=64
    ):
        super().__init__()

        self.latent_dim = latent_dim

        # Encoder receives features and cluster condition
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Latent distribution parameters
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder receives latent vector and condition
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x, condition):

        combined = torch.cat([x, condition], dim=1)

        hidden = self.encoder(combined)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def decode(self, z, condition):

        combined = torch.cat([z, condition], dim=1)

        return self.decoder(combined)

    def forward(self, x, condition):

        mu, logvar = self.encode(x, condition)

        z = self.reparameterize(mu, logvar)

        reconstructed = self.decode(z, condition)

        return reconstructed, mu, logvar
