import torch
import torch.nn as nn
from typing import Tuple, Optional


class HybridActorCritic(nn.Module):
    def __init__(self, actor: nn.Module, critic: nn.Module):
        super().__init__()
        self.actor = actor
        self.critic = critic

    def forward(
        self, x: torch.Tensor, hidden_state: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple]]:
        if hasattr(self.actor, "is_recurrent") and self.actor.is_recurrent:
            actor_output, new_hidden_state = self.actor(x, hidden_state)
        else:
            actor_output = self.actor(x)
            new_hidden_state = None

        value = self.critic(x)

        return actor_output, value.squeeze(-1), new_hidden_state
