import torch
import torch.nn as nn


class ActorCriticWrapper(nn.Module):
    """A wrapper for separate actor and critic networks."""

    def __init__(self, actor_network: nn.Module, critic_network: nn.Module):
        super().__init__()
        self.actor = actor_network
        self.critic = critic_network
        self.stateful = getattr(self.actor, "stateful", False)

    def forward(self, obs: torch.Tensor, hidden_state: tuple | None = None):
        # Note: The original implementation had a bug where the stateless path
        # did not correctly unpack the tuple from a stateful actor. This is fixed here.
        if self.stateful:
            logits, new_hidden_state = self.actor(obs, hidden_state)
        else:
            # actor(obs) might return a tuple if it's a misconfigured stateful model
            actor_output = self.actor(obs)
            if isinstance(actor_output, tuple):
                logits = actor_output[0]
            else:
                logits = actor_output
            new_hidden_state = None

        value = self.critic(obs).squeeze(-1)

        if self.stateful:
            return (logits, value), new_hidden_state
        else:
            return (logits, value)

    def get_initial_carry(self, batch_size: int = 1):
        if self.stateful:
            return self.actor.get_initial_carry(batch_size)
        raise RuntimeError("Cannot get initial carry from a non-stateful network.")
