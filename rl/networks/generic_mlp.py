import torch
import torch.nn as nn
from typing import Sequence


class GenericMLP(nn.Module):
    """
    A simple Multi-Layer Perceptron (MLP) network.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: Sequence[int] = (256, 256),
    ):
        """
        :param input_dim: The dimension of the input.
        :param output_dim: The dimension of the output.
        :param hidden_layers: A sequence of integers representing the size of
                              each hidden layer.
        """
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
        """
        Performs a forward pass through the network.
        """
        return self.net(x)
