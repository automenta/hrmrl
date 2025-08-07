import torch
import torch.nn as nn
from typing import Sequence


class _MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron (MLP) network.
    """

    def __init__(
        self, input_dim: int, output_dim: int, hidden_layers: Sequence[int] = (256, 256)
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCriticMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_layers_actor: Sequence[int] = (64, 64),
        hidden_layers_critic: Sequence[int] = (64, 64),
    ):
        super().__init__()
        self.actor = _MLP(
            input_dim, action_dim, hidden_layers_actor
        )
        self.critic = _MLP(
            input_dim, 1, hidden_layers_critic
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return logits, value
