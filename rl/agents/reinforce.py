import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Optional, Tuple, Dict, Any

from .base.base_agent import BaseAgent
from .hrm_rl_model import HRM_RL


class REINFORCEAgent(BaseAgent):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        network: nn.Module,
        device: str,
        lr: float = 1e-4,
        gamma: float = 0.99,
        **kwargs,
    ):
        super().__init__(obs_space, action_space, network, device, lr, gamma)
        self.policy_network = self.network
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=self.lr)

        if isinstance(self.obs_space, gym.spaces.Box):
            self.obs_dtype = torch.float32
        elif isinstance(self.obs_space, gym.spaces.MultiDiscrete):
            self.obs_dtype = torch.int64
        else:
            raise ValueError(
                f"Unsupported observation space type: {type(self.obs_space)}"
            )

        self.memory = {"log_probs": [], "rewards": []}

    def save(self, path: str):
        torch.save(self.policy_network.state_dict(), path)

    def load(self, path: str):
        self.policy_network.load_state_dict(torch.load(path))

    def clear_memory(self):
        for key in self.memory:
            self.memory[key] = []

    def select_action(
        self,
        obs: np.ndarray,
        hidden_state: Optional[Tuple],
        deterministic: bool = False,
    ) -> Tuple[int, Optional[Tuple]]:
        obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype)
        obs_tensor = obs_tensor.unsqueeze(0)

        logits = self.policy_network(obs_tensor)
        if isinstance(self.policy_network, HRM_RL):
            logits = logits[0]

        m = Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = m.sample()

        self.cached_log_prob = m.log_prob(action)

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
        self.memory["log_probs"].append(self.cached_log_prob)
        self.memory["rewards"].append(reward)

    def update(self, **kwargs) -> Optional[Dict[str, float]]:
        if not self.memory["log_probs"]:
            return None

        returns = []
        R = 0
        for r in self.memory["rewards"][::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        policy_loss = []
        for log_prob, R in zip(self.memory["log_probs"], returns):
            policy_loss.append(-log_prob * R)

        policy_loss = torch.cat(policy_loss).sum()

        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()

        self.clear_memory()

        return {"reinforce/policy_loss": policy_loss.item()}
