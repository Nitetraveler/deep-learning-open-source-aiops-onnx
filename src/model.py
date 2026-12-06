import torch
from torch import nn


class WindowAutoencoder(nn.Module):
    """Dense autoencoder over a (window x n_features) telemetry window."""

    def __init__(self, window: int = 32, n_features: int = 4,
                 hidden: int = 64, bottleneck: int = 16):
        super().__init__()
        self.window, self.n_features = window, n_features
        d = window * n_features

        self.encoder = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x.flatten(1))
        return self.decoder(z).view(-1, self.window, self.n_features)


class LSTMAutoencoder(nn.Module):
    """Sequence autoencoder with a repeated latent representation."""

    def __init__(self, window=32, n_features=4, hidden=32, bottleneck=16):
        super().__init__()
        self.window = window
        self.n_features = n_features
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.projection = nn.Linear(hidden, bottleneck)
        self.decoder = nn.LSTM(bottleneck, hidden, batch_first=True)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = self.projection(h[-1])
        repeated = z.unsqueeze(1).repeat(1, self.window, 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def build_model(arch="dense", window=32, n_features=4,
                hidden=64, bottleneck=16):
    if arch == "dense":
        return WindowAutoencoder(window, n_features, hidden, bottleneck)
    if arch == "lstm":
        return LSTMAutoencoder(window, n_features, hidden, bottleneck)
    raise ValueError(f"Unsupported architecture: {arch}")
