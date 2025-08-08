import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Optional, Tuple, Dict, Any

from .base.base_agent import BaseAgent
from ..utils.buffer import RolloutBuffer


class PPOAgent(BaseAgent):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        network: nn.Module,
        device: str,
        lr: float = 3e-4,
        gamma: float = 0.99,
        ppo_epochs: int = 10,
        ppo_clip: float = 0.2,
        gae_lambda: float = 0.95,
        batch_size: int = 64,
        sequence_length: int = 32,
        n_steps: int = 2048,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        grad_clip: float = 0.5,
        **kwargs,
    ):
        super().__init__(obs_space, action_space, network, device, lr, gamma)
        self.gae_lambda = gae_lambda
        self.ppo_clip = ppo_clip
        self.ppo_epochs = ppo_epochs
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.grad_clip = grad_clip

        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)

        if isinstance(self.obs_space, gym.spaces.Box):
            self.obs_dtype = torch.float32
        elif isinstance(
            self.obs_space, (gym.spaces.MultiDiscrete, gym.spaces.Discrete)
        ):
            self.obs_dtype = torch.int64
        else:
            raise ValueError(
                f"Unsupported observation space type: {type(self.obs_space)}"
            )

        hidden_state_shapes = None
        if self.is_recurrent:
            # This is a bit of a hack to get the hidden state shape.
            # A better way would be to have the network expose this.
            dummy_hidden_state = self.get_initial_hidden_state()
            if isinstance(dummy_hidden_state, tuple):
                hidden_state_shapes = [
                    tuple(s.shape[2:]) for s in dummy_hidden_state
                ]
            else:
                hidden_state_shapes = [tuple(dummy_hidden_state.shape[2:])]

        self.rollout_buffer = RolloutBuffer(
            self.n_steps,
            self.obs_space,
            self.action_space,
            self.device,
            self.gamma,
            self.gae_lambda,
            hidden_state_shapes=hidden_state_shapes,
        )

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path))

    def _get_action_and_value(
        self,
        obs_tensor: torch.Tensor,
        hidden_state: Optional[tuple] = None,
        action_tensor: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple | None
    ]:
        if self.is_recurrent:
            if hidden_state is not None and not isinstance(hidden_state, tuple):
                hidden_state = (hidden_state,)
            # The LSTM expects a tuple of (h, c) where each has shape (num_layers, batch, hidden_size)
            # The hidden state from the buffer will have shape (batch, num_layers, hidden_size)
            # so we need to permute it.
            if hidden_state is not None and hidden_state[0].dim() == 3:
                hidden_state = tuple(s.permute(1, 0, 2) for s in hidden_state)
            network_output = self.network(obs_tensor, hidden_state)
        else:
            network_output = self.network(obs_tensor)

        if self.is_recurrent:
            (logits, value), new_hidden_state = network_output
        else:
            (logits, value), new_hidden_state = network_output, None

        dist = Categorical(logits=logits)
        if action_tensor is None:
            action_tensor = (
                torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            )

        log_prob = dist.log_prob(action_tensor)
        entropy = dist.entropy()
        return action_tensor, log_prob, value, entropy, new_hidden_state

    def select_action(
        self,
        obs: np.ndarray,
        hidden_state: Optional[Tuple],
        deterministic: bool = False,
    ) -> Tuple[int, Optional[Tuple]]:
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).to(
                self.device, dtype=self.obs_dtype
            )
            obs_tensor = obs_tensor.unsqueeze(0)
            action, _, _, _, new_hidden_state = self._get_action_and_value(
                obs_tensor,
                hidden_state=hidden_state,
                deterministic=deterministic,
            )
        return action.item(), new_hidden_state

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ):
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).to(
                self.device, dtype=self.obs_dtype
            )
            obs_tensor = obs_tensor.unsqueeze(0)
            hidden_state = info.get("hidden_state", None)
            _, log_prob, value, _, next_hidden_state = self._get_action_and_value(
                obs_tensor,
                hidden_state=hidden_state,
                action_tensor=torch.tensor([action]).to(self.device),
            )
        self.rollout_buffer.add(
            obs,
            action,
            reward,
            done,
            value,
            log_prob,
            hidden_state,
            next_hidden_state,
        )

    def update(
        self, last_value: Optional[float] = None, last_done: Optional[bool] = None
    ) -> Optional[Dict[str, float]]:
        if self.rollout_buffer.pos < self.n_steps:
            return None

        with torch.no_grad():
            # Compute value for the last observation
            obs_tensor = torch.from_numpy(self.rollout_buffer.observations[-1]).to(
                self.device, dtype=self.obs_dtype
            )
            obs_tensor = obs_tensor.unsqueeze(0)
            hidden_state = None
            if self.is_recurrent:
                hidden_state = torch.from_numpy(
                    self.rollout_buffer.next_hidden_states[-1]
                ).to(self.device)
            _, _, last_value, _, _ = self._get_action_and_value(
                obs_tensor, hidden_state=hidden_state
            )

        self.rollout_buffer.compute_returns_and_advantages(last_value, last_done)

        for epoch in range(self.ppo_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                hidden_state = None
                if self.is_recurrent:
                    hidden_state = tuple(
                        s.permute(1, 0, 2) for s in rollout_data.hidden_states
                    )

                _, new_log_probs, new_values, entropy, _ = self._get_action_and_value(
                    rollout_data.observations,
                    hidden_state=hidden_state,
                    action_tensor=rollout_data.actions,
                )

                ratio = torch.exp(new_log_probs - rollout_data.old_log_probs)
                surr1 = ratio * rollout_data.advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip)
                    * rollout_data.advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.functional.mse_loss(
                    new_values, rollout_data.returns
                )
                loss = (
                    actor_loss
                    + self.vf_coef * critic_loss
                    - self.ent_coef * entropy.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip)
                self.optimizer.step()

        self.rollout_buffer.pos = 0

        return {
            "ppo/actor_loss": actor_loss.item(),
            "ppo/critic_loss": critic_loss.item(),
            "ppo/entropy": entropy.mean().item(),
        }
