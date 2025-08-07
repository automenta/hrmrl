import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from typing import Optional, Dict
import random
import math

from .mlp import MLP
from .hrm_rl_model import HRM_RL
from ..utils.replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        device: str,
        network_type: str = 'mlp',
        network_config: Optional[Dict] = None,
        gamma: float = 0.99,
        lr: float = 1e-4,
        replay_buffer_size: int = 10000,
        batch_size: int = 128,
        tau: float = 0.005,
        epsilon_start: float = 0.9,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 1000,
    ):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.network_type = network_type

        if self.network_type == 'mlp':
            if not isinstance(obs_space, gym.spaces.Box):
                raise ValueError("MLP network requires a Box observation space.")
            mlp_config = network_config or {}
            hidden_layers = mlp_config.get('hidden_layers', (256, 256))
            self.q_network = MLP(obs_space.shape[0], action_space.n, hidden_layers).to(device)
            self.target_q_network = MLP(obs_space.shape[0], action_space.n, hidden_layers).to(device)
            self.obs_dtype = np.float32
            self.tensor_obs_dtype = torch.float32
        elif self.network_type == 'hrm':
            if not isinstance(obs_space, gym.spaces.MultiDiscrete):
                raise ValueError("HRM network requires a MultiDiscrete observation space.")
            self.q_network = HRM_RL(obs_space, action_space, hrm_config=network_config).to(device)
            self.target_q_network = HRM_RL(obs_space, action_space, hrm_config=network_config).to(device)
            self.obs_dtype = np.int64
            self.tensor_obs_dtype = torch.int64
        else:
            raise ValueError(f"Unknown network_type: {self.network_type}")

        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(replay_buffer_size, obs_space.shape, 1, device, obs_dtype=self.obs_dtype)

        self.steps_done = 0

    def _get_q_values(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        if self.network_type == 'mlp':
            return self.q_network(obs_tensor)
        else: # hrm
            q_values, _ = self.q_network(obs_tensor)
            return q_values

    def select_action(self, obs: np.ndarray) -> int:
        sample = random.random()
        eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            math.exp(-1. * self.steps_done / self.epsilon_decay)
        self.steps_done += 1

        if sample > eps_threshold:
            with torch.no_grad():
                obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.tensor_obs_dtype).unsqueeze(0)
                q_values = self._get_q_values(obs_tensor)
                return q_values.argmax().item()
        else:
            return self.action_space.sample()

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size)

        with torch.no_grad():
            next_q_values = self._get_q_values(next_obs.to(self.tensor_obs_dtype)).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        current_q_values = self._get_q_values(obs.to(self.tensor_obs_dtype)).gather(1, actions.long()).squeeze(1)

        loss = nn.functional.smooth_l1_loss(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._update_target_network()

        return loss.item()

    def _update_target_network(self):
        target_net_state_dict = self.target_q_network.state_dict()
        q_net_state_dict = self.q_network.state_dict()
        for key in q_net_state_dict:
            target_net_state_dict[key] = q_net_state_dict[key] * self.tau + target_net_state_dict[key] * (1 - self.tau)
        self.target_q_network.load_state_dict(target_net_state_dict)

    def add_to_replay_buffer(self, obs, action, reward, next_obs, done):
        self.replay_buffer.add(obs, np.array([action]), reward, next_obs, done)
