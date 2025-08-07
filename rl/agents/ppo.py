import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Dict, Optional

from .mlp import MLP
from .hrm_rl_model import HRM_RL

class PPOAgent:
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        device: str,
        network_type: str = 'mlp',
        network_config: Optional[Dict] = None,
        gamma: float = 0.99,
        lr: float = 3e-4,
        ppo_epochs: int = 10,
        ppo_clip: float = 0.2,
        gae_lambda: float = 0.95,
        batch_size: int = 64,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        grad_clip: float = 0.5,
    ):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ppo_clip = ppo_clip
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.network_type = network_type
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.grad_clip = grad_clip

        if self.network_type == 'mlp':
            if not isinstance(obs_space, gym.spaces.Box):
                raise ValueError("MLP network requires a Box observation space.")
            mlp_config = network_config or {}
            hidden_layers_actor = mlp_config.get('hidden_layers_actor', (64, 64))
            hidden_layers_critic = mlp_config.get('hidden_layers_critic', (64, 64))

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

        self.memory = {
            'obs': [], 'actions': [], 'log_probs': [],
            'rewards': [], 'dones': [], 'values': []
        }

    def clear_memory(self):
        for key in self.memory:
            self.memory[key] = []

    def _get_action_and_value(self, obs_tensor: torch.Tensor, action_tensor: Optional[torch.Tensor] = None):
        if self.network_type == 'mlp':
            logits = self.actor(obs_tensor)
            value = self.critic(obs_tensor).squeeze(-1)
        else: # hrm
            logits, value = self.network(obs_tensor)

        dist = Categorical(logits=logits)

        if action_tensor is None:
            action_tensor = dist.sample()

        log_prob = dist.log_prob(action_tensor)
        entropy = dist.entropy()

        return action_tensor, log_prob, value, entropy

    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype).unsqueeze(0)
            action, log_prob, value, _ = self._get_action_and_value(obs_tensor)
        return action.item(), log_prob.item(), value.item()

    def store_transition(self, obs, action, log_prob, reward, done, value):
        self.memory['obs'].append(obs)
        self.memory['actions'].append(action)
        self.memory['log_probs'].append(log_prob)
        self.memory['rewards'].append(reward)
        self.memory['dones'].append(done)
        self.memory['values'].append(value)

    def update(self, last_value: float, last_done: bool):
        obs = torch.from_numpy(np.array(self.memory['obs'])).to(self.device, dtype=self.obs_dtype)
        actions = torch.tensor(self.memory['actions'], dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(self.memory['log_probs'], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            rewards = torch.tensor(self.memory['rewards'], dtype=torch.float32, device=self.device)
            dones = torch.tensor(self.memory['dones'], dtype=torch.float32, device=self.device)
            values = torch.tensor(self.memory['values'], dtype=torch.float32, device=self.device)

            advantages = torch.zeros_like(rewards)
            last_gae_lam = 0
            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    next_non_terminal = 1.0 - float(last_done)
                    next_value = last_value
                else:
                    next_non_terminal = 1.0 - dones[t+1]
                    next_value = values[t+1]
                delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
                advantages[t] = last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            returns = advantages + values

        for _ in range(self.ppo_epochs):
            idxs = torch.randperm(len(obs))
            for start in range(0, len(obs), self.batch_size):
                end = start + self.batch_size
                batch_idxs = idxs[start:end]

                batch_obs = obs[batch_idxs]
                batch_actions = actions[batch_idxs]
                batch_old_log_probs = old_log_probs[batch_idxs]
                batch_advantages = advantages[batch_idxs]
                batch_returns = returns[batch_idxs]

                _, new_log_probs, new_values, entropy = self._get_action_and_value(batch_obs, batch_actions)

                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = nn.functional.mse_loss(new_values, batch_returns)

                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                params = list(self.actor.parameters()) + list(self.critic.parameters()) if self.network_type == 'mlp' else self.network.parameters()
                nn.utils.clip_grad_norm_(params, self.grad_clip)
                self.optimizer.step()

        self.clear_memory()
        return actor_loss.item(), critic_loss.item()
