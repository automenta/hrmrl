import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Optional, Tuple, Dict, Any

from .base.base_agent import BaseAgent


class VPGAgent(BaseAgent):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        network: nn.Module,
        device: str,
        lr: float = 1e-4,
        gamma: float = 0.99,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        **kwargs,
    ):
        super().__init__(obs_space, action_space, network, device, lr, gamma)
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef

        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)

        if isinstance(self.obs_space, gym.spaces.Box):
            self.obs_dtype = torch.float32
        elif isinstance(self.obs_space, gym.spaces.MultiDiscrete):
            self.obs_dtype = torch.int64
        else:
            raise ValueError(
                f"Unsupported observation space type: {type(self.obs_space)}"
            )

        self.memory = {"obs": [], "log_probs": [], "rewards": [], "dones": []}

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path))

    def clear_memory(self):
        for key in self.memory:
            self.memory[key] = []

    def _get_action_and_value(self, obs_tensor: torch.Tensor):
        logits, value = self.network(obs_tensor)
        return logits, value

    def select_action(
        self,
        obs: np.ndarray,
        hidden_state: Optional[Tuple],
        deterministic: bool = False,
    ) -> Tuple[int, Optional[Tuple]]:
        obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype)
        obs_tensor = obs_tensor.unsqueeze(0)
        logits, _ = self._get_action_and_value(obs_tensor)

        m = Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = m.sample()

        self.cached_log_prob = m.log_prob(action)
        self.cached_obs = obs_tensor

        return action.item(), None

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ):
        # In VPG, we store the log_prob and obs from the moment of action selection.
        self.memory["log_probs"].append(self.cached_log_prob)
        self.memory["obs"].append(self.cached_obs)
        self.memory["rewards"].append(reward)
        self.memory["dones"].append(done)

    def update(self, **kwargs) -> Optional[Dict[str, float]]:
        if not self.memory["rewards"]:
            return None

        returns = []
        R = 0
        for r, done in zip(self.memory["rewards"][::-1], self.memory["dones"][::-1]):
            if done:
                R = 0
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        log_probs = torch.cat(self.memory["log_probs"])
        obs_batch = torch.cat(self.memory["obs"])

        _, values = self._get_action_and_value(obs_batch)

        advantages = returns - values.detach()

        policy_loss = (-log_probs * advantages).mean()
        value_loss = nn.functional.mse_loss(values, returns)

        loss = policy_loss + self.vf_coef * value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.clear_memory()

        return {
            "vpg/policy_loss": policy_loss.item(),
            "vpg/value_loss": value_loss.item(),
        }
