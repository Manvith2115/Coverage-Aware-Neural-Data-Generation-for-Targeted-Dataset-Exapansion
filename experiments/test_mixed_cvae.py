
import torch

from src.generation.mixed_cvae import (
    MixedTabularVAE,
    mixed_vae_loss
)


# Example dataset dimensions
batch_size = 16

numerical_dim = 2

# City has 4 categories
# Education has 2 categories
categorical_cardinalities = [4, 2]

condition_dim = 3

# Create sample inputs
x_num = torch.randn(batch_size, numerical_dim)

x_cat = torch.stack([
    torch.randint(0, 4, (batch_size,)),
    torch.randint(0, 2, (batch_size,))
], dim=1)

condition = torch.nn.functional.one_hot(
    torch.randint(0, condition_dim, (batch_size,)),
    num_classes=condition_dim
).float()


# Initialize model
model = MixedTabularVAE(
    numerical_dim=numerical_dim,
    categorical_cardinalities=categorical_cardinalities,
    condition_dim=condition_dim,
    latent_dim=8,
    hidden_dim=64
)


# Forward pass
numerical_output, categorical_outputs, mu, logvar = model(
    x_num,
    x_cat,
    condition
)


# Calculate loss
loss, num_loss, cat_loss, kl_loss = mixed_vae_loss(
    x_num,
    x_cat,
    numerical_output,
    categorical_outputs,
    mu,
    logvar
)


print("Numerical input shape:", x_num.shape)
print("Categorical input shape:", x_cat.shape)

print("Numerical output shape:", numerical_output.shape)

for i, output in enumerate(categorical_outputs):
    print(f"Categorical output {i + 1} shape:", output.shape)

print("\nTotal loss:", loss.item())
print("Numerical loss:", num_loss.item())
print("Categorical loss:", cat_loss.item())
print("KL loss:", kl_loss.item())

# Verify gradients and backward pass
loss.backward()

print("\nBackward pass successful!")
