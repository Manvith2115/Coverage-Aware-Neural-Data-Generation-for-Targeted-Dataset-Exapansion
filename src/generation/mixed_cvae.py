
import torch
import torch.nn as nn
import torch.nn.functional as F


class MixedTabularVAE(nn.Module):

    def __init__(
        self,
        numerical_dim,
        categorical_cardinalities,
        condition_dim,
        latent_dim=8,
        hidden_dim=64
    ):
        super().__init__()

        self.numerical_dim = numerical_dim
        self.categorical_cardinalities = categorical_cardinalities
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim

        # ==========================================
        # 1. ENCODER: q(z | x, c)
        # ==========================================

        categorical_input_dim = sum(categorical_cardinalities)

        encoder_input_dim = (
            numerical_dim +
            categorical_input_dim +
            condition_dim
        )

        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # ==========================================
        # 2. CONDITIONAL PRIOR: p(z | c)
        # ==========================================

        self.prior_network = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)

        # ==========================================
        # 3. DECODER: p(x | z, c)
        # ==========================================

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.numerical_head = nn.Linear(
            hidden_dim,
            numerical_dim
        )

        self.categorical_heads = nn.ModuleList([
            nn.Linear(hidden_dim, cardinality)
            for cardinality in categorical_cardinalities
        ])

    # ==============================================
    # ENCODER
    # ==============================================

    def encode(self, x_num, x_cat, condition):

        categorical_onehot = []

        for i, cardinality in enumerate(
            self.categorical_cardinalities
        ):

            encoded = F.one_hot(
                x_cat[:, i],
                num_classes=cardinality
            ).float()

            categorical_onehot.append(encoded)

        if categorical_onehot:
            categorical_input = torch.cat(
                categorical_onehot,
                dim=1
            )
        else:
            categorical_input = x_num.new_zeros(
                (x_num.shape[0], 0)
            )

        encoder_input = torch.cat(
            [x_num, categorical_input, condition],
            dim=1
        )

        hidden = self.encoder(encoder_input)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden).clamp(-8, 8)

        return mu, logvar

    # ==============================================
    # CONDITIONAL PRIOR
    # ==============================================

    def get_prior(self, condition):

        hidden = self.prior_network(condition)

        prior_mu = self.prior_mu(hidden)

        prior_logvar = self.prior_logvar(hidden).clamp(-8, 8)

        return prior_mu, prior_logvar

    # ==============================================
    # REPARAMETERIZATION
    # ==============================================

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    # ==============================================
    # SAMPLE FROM CONDITIONAL PRIOR
    # ==============================================

    def sample_prior(self, condition):

        prior_mu, prior_logvar = self.get_prior(condition)

        z = self.reparameterize(
            prior_mu,
            prior_logvar
        )

        return z

    # ==============================================
    # DECODER
    # ==============================================

    def decode(self, z, condition):

        decoder_input = torch.cat(
            [z, condition],
            dim=1
        )

        hidden = self.decoder(decoder_input)

        numerical_output = self.numerical_head(hidden)

        categorical_outputs = [
            head(hidden)
            for head in self.categorical_heads
        ]

        return numerical_output, categorical_outputs

    # ==============================================
    # FORWARD
    # ==============================================

    def forward(self, x_num, x_cat, condition):

        # Posterior distribution q(z | x, c)
        mu, logvar = self.encode(
            x_num,
            x_cat,
            condition
        )

        # Conditional prior p(z | c)
        prior_mu, prior_logvar = self.get_prior(
            condition
        )

        # Sample from posterior during training
        z = self.reparameterize(
            mu,
            logvar
        )

        numerical_output, categorical_outputs = self.decode(
            z,
            condition
        )

        return (
            numerical_output,
            categorical_outputs,
            mu,
            logvar,
            prior_mu,
            prior_logvar
        )


# ==================================================
# LOSS FUNCTION
# ==================================================

def mixed_vae_loss(
    x_num,
    x_cat,
    numerical_output,
    categorical_outputs,
    mu,
    logvar,
    prior_mu,
    prior_logvar,
    beta=0.01
):

    # Numerical reconstruction loss
    if x_num.shape[1] > 0:

        numerical_loss = F.mse_loss(
            numerical_output,
            x_num
        )

    else:
        numerical_loss = mu.new_tensor(0.0)

    # Categorical reconstruction loss
    if categorical_outputs:

        categorical_loss = torch.stack([
            F.cross_entropy(
                logits,
                x_cat[:, i]
            )
            for i, logits in enumerate(categorical_outputs)
        ]).mean()

    else:
        categorical_loss = mu.new_tensor(0.0)

    # ==============================================
    # KL divergence: q(z | x,c) || p(z | c)
    # ==============================================

    kl_per_dimension = 0.5 * (
        prior_logvar
        - logvar
        + (
            torch.exp(logvar)
            + (mu - prior_mu).pow(2)
        ) / torch.exp(prior_logvar)
        - 1
    )

    kl_loss = kl_per_dimension.sum(dim=1).mean()

    total_loss = (
        numerical_loss
        + categorical_loss
        + beta * kl_loss
    )

    return (
        total_loss,
        numerical_loss,
        categorical_loss,
        kl_loss
    )
