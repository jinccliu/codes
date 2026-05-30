import torch
import torch.nn as nn

class StaticSinglePeakG:
    """Static Single Peak Fake Data Distribution which is non trainable and used as a baseline for experiments 1 and 2"""
    def __init__(self, mean=0.0, std=1.2):
        self.mean = mean
        self.std = std

    def get_pdf(self, x):
        import data
        return data.get_pdf_1d(x, self.mean, self.std)


class DoubleNeuronG(nn.Module):
    """Trainable Double Neuron Generator transforming standard Gaussian noise into fake data."""
    def __init__(self, output_dim=1):
        super().__init__()
        # Architecture: 1D Latent Noise to Hidden Layer with 2 neurons to ReLU to Output with output dim
        self.net = nn.Sequential(
            nn.Linear(1, 2),
            nn.ReLU(),
            nn.Linear(2, output_dim)
        )

    def forward(self, z):
        """Maps noise z to the generated data space."""
        out = self.net(z.unsqueeze(1))
        return out.squeeze(1) if out.shape[1] == 1 else out

    def sample_fake(self, num_samples):
        # Sample latent noise from a standard Gaussian and map it into data space.
        z = torch.randn(num_samples)
        fake_samples = self.forward(z)
        return fake_samples
