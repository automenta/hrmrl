import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Dict, Optional

from .mlp import MLP
from .hrm_rl_model import HRM_RL

class VPGAgent:
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        device: str,
        network_type: str = 'mlp',
        network_config: Optional[Dict] = None,
        gamma: float = 0.99,
        lr: float = 1e-4,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01
    ):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.gamma = gamma
        self.network_type = network_type
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef

        if self.network_type == 'mlp':
            if not isinstance(obs_space, gym.spaces.Box):
                raise ValueError("MLP network requires a Box observation space.")
            mlp_config = network_config or {}
            hidden_layers_actor = mlp_config.get('hidden_layers_actor', (128,))
            hidden_layers_critic = mlp_config.get('hidden_layers_critic', (128,))

            self.actor = MLP(obs_space.shape[0], action_space.n, hidden_layers_actor).to(device)
            self.critic = MLP(obs_space.shape[0], 1, hidden_layers_critic).to(device)
            self.optimizer = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
            self.obs_dtype = torch.float32
        elif self.network_type == 'hrm':
            if not isinstance(obs_space, gym.spaces.MultiDiscrete):
                raise ValueError("HRM network requires a MultiDiscrete observation space.")
            self.network = HRM_RL(obs_space, action_space, hrm_config=network_config).to(device)
            self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
            self.obs_dtype = torch.int64
        else:
            raise ValueError(f"Unknown network_type: {self.network_type}")

        self.trajectory = []
        self.rewards = []
        self.dones = []

    def _get_action_and_value(self, obs_tensor: torch.Tensor):
        if self.network_type == 'mlp':
            logits = self.actor(obs_tensor)
            value = self.critic(obs_tensor).squeeze(-1)
        else: # hrm
            logits, value = self.network(obs_tensor)
        return logits, value

    def select_action(self, obs: np.ndarray) -> int:
        obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype).unsqueeze(0)
        logits, _ = self._get_action_and_value(obs_tensor)

        m = Categorical(logits=logits)
        action = m.sample()

        self.trajectory.append({'obs': obs_tensor, 'log_prob': m.log_prob(action)})

        return action.item()

    def update(self):
        if not self.trajectory:
            return None, None

        returns = []
        R = 0
        for r, done in zip(self.rewards[::-1], self.dones[::-1]):
            if done: R = 0
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        log_probs = torch.cat([t['log_prob'] for t in self.trajectory])
        obs_batch = torch.cat([t['obs'] for t in self.trajectory])

        _, values = self._get_action_and_value(obs_batch)

        advantages = returns - values.detach()

        policy_loss = (-log_probs * advantages).mean()
        value_loss = nn.functional.mse_loss(values, returns)

        loss = policy_loss + self.vf_coef * value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.trajectory = []
        self.rewards = []
        self.dones = []

        return policy_loss.item(), value_loss.item()
