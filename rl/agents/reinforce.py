import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Dict, Optional

from .mlp import MLP
from .hrm_rl_model import HRM_RL

class REINFORCEAgent:
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        device: str,
        network_type: str = 'mlp',
        network_config: Optional[Dict] = None,
        gamma: float = 0.99,
        lr: float = 1e-4,
    ):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.gamma = gamma
        self.network_type = network_type

        if self.network_type == 'mlp':
            if not isinstance(obs_space, gym.spaces.Box):
                raise ValueError("MLP network requires a Box observation space.")
            mlp_config = network_config or {}
            hidden_layers = mlp_config.get('hidden_layers', (128,))
            self.policy_network = MLP(obs_space.shape[0], action_space.n, hidden_layers).to(device)
            self.obs_dtype = torch.float32
        elif self.network_type == 'hrm':
            if not isinstance(obs_space, gym.spaces.MultiDiscrete):
                raise ValueError("HRM network requires a MultiDiscrete observation space.")
            self.policy_network = HRM_RL(obs_space, action_space, hrm_config=network_config).to(device)
            self.obs_dtype = torch.int64
        else:
            raise ValueError(f"Unknown network_type: {self.network_type}")

        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=lr)
        self.rewards = []
        self.log_probs = []

    def select_action(self, obs: np.ndarray) -> int:
        obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype).unsqueeze(0)

        if self.network_type == 'mlp':
            logits = self.policy_network(obs_tensor)
        else: # hrm
            logits, _ = self.policy_network(obs_tensor)

        m = Categorical(logits=logits)
        action = m.sample()

        self.log_probs.append(m.log_prob(action))

        return action.item()

    def update(self):
        if not self.log_probs:
            return None

        returns = []
        R = 0
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        policy_loss = []
        for log_prob, R in zip(self.log_probs, returns):
            policy_loss.append(-log_prob * R)

        policy_loss = torch.cat(policy_loss).sum()

        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()

        self.rewards = []
        self.log_probs = []

        return policy_loss.item()
