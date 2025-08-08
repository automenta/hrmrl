import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
import random
import math
from typing import Optional, Tuple, Dict, Any

from .base.base_agent import BaseAgent
from ..utils.replay_buffer import ReplayBuffer
from .hrm_rl_model import HRM_RL
import copy


class DQNAgent(BaseAgent):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        network: nn.Module,
        device: str,
        lr: float = 1e-4,
        gamma: float = 0.99,
        replay_buffer_size: int = 10000,
        batch_size: int = 128,
        tau: float = 0.005,
        epsilon_start: float = 0.9,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 1000,
        **kwargs,
    ):
        super().__init__(obs_space, action_space, network, device, lr, gamma)
        self.q_network = self.network
        self.target_q_network = copy.deepcopy(self.network).to(self.device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()

        self.batch_size = batch_size
        self.tau = tau
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)

        if isinstance(self.obs_space, gym.spaces.Box):
            self.obs_dtype = np.float32
            self.tensor_obs_dtype = torch.float32
        elif isinstance(self.obs_space, gym.spaces.MultiDiscrete):
            self.obs_dtype = np.int64
            self.tensor_obs_dtype = torch.int64
        else:
            raise ValueError(
                f"Unsupported observation space type: {type(self.obs_space)}"
            )

        self.replay_buffer = ReplayBuffer(
            replay_buffer_size,
            self.obs_space.shape,
            1,
            self.device,
            self.obs_dtype,
        )
        self.steps_done = 0

    def save(self, path: str):
        torch.save(self.q_network.state_dict(), path)

    def load(self, path: str):
        self.q_network.load_state_dict(torch.load(path))
        self.target_q_network.load_state_dict(torch.load(path))

    def _get_q_values(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        q_values = self.q_network(obs_tensor)
        if isinstance(self.q_network, HRM_RL):
            q_values = q_values[0]
        return q_values

    def select_action(
        self,
        obs: np.ndarray,
        hidden_state: Optional[Tuple],
        deterministic: bool = False,
    ) -> Tuple[int, Optional[Tuple]]:
        if deterministic:
            eps_threshold = -1.0  # Never explore
        else:
            eps_threshold = self.epsilon_end + (
                self.epsilon_start - self.epsilon_end
            ) * math.exp(-1.0 * self.steps_done / self.epsilon_decay)
            self.steps_done += 1

        sample = random.random()

        if sample > eps_threshold:
            with torch.no_grad():
                obs_tensor = torch.from_numpy(obs).to(
                    self.device, dtype=self.tensor_obs_dtype
                )
                obs_tensor = obs_tensor.unsqueeze(0)
                q_values = self._get_q_values(obs_tensor)
                return q_values.argmax().item(), None
        else:
            return self.action_space.sample(), None

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ):
        self.replay_buffer.add(obs, np.array([action]), reward, next_obs, done)

    def update(self, **kwargs) -> Optional[Dict[str, float]]:
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(
            self.batch_size
        )

        with torch.no_grad():
            next_q = self._get_q_values(next_obs.to(self.tensor_obs_dtype))
            next_q_values = next_q.max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        current_q_values = self._get_q_values(obs.to(self.tensor_obs_dtype))
        current_q_values = current_q_values.gather(1, actions.long())
        current_q_values = current_q_values.squeeze(1)

        loss = nn.functional.smooth_l1_loss(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._update_target_network()

        return {"dqn/loss": loss.item()}

    def _update_target_network(self):
        target_net_state_dict = self.target_q_network.state_dict()
        q_net_state_dict = self.q_network.state_dict()
        for key in q_net_state_dict:
            target_net_state_dict[key] = (
                q_net_state_dict[key] * self.tau
                + target_net_state_dict[key] * (1 - self.tau)
            )
        self.target_q_network.load_state_dict(target_net_state_dict)
