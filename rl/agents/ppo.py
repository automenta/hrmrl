import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Optional, Tuple

from .base.base_agent import BaseAgent


class PPOAgent(BaseAgent):
    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        device: str,
        network: nn.Module,
        gamma: float = 0.99,
        lr: float = 3e-4,
        ppo_epochs: int = 10,
        ppo_clip: float = 0.2,
        gae_lambda: float = 0.95,
        batch_size: int = 64,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        grad_clip: float = 0.5,
        **kwargs,
    ):
        super().__init__(obs_space, action_space, device, network, lr, gamma)
        self.gae_lambda = gae_lambda
        self.ppo_clip = ppo_clip
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.grad_clip = grad_clip

        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)

        if isinstance(self.obs_space, gym.spaces.Box):
            self.obs_dtype = torch.float32
        elif isinstance(self.obs_space, gym.spaces.MultiDiscrete):
            self.obs_dtype = torch.int64
        else:
            raise ValueError(f"Unsupported observation space type: {type(self.obs_space)}")

        self.memory = {
            "obs": [], "actions": [], "log_probs": [], "rewards": [],
            "dones": [], "values": [], "hidden_states": []
        }
        self.cached_log_prob = None
        self.cached_value = None

    def save(self, path: str):
        torch.save(self.network.state_dict(), path)

    def load(self, path: str):
        self.network.load_state_dict(torch.load(path))

    def clear_memory(self):
        for key in self.memory:
            self.memory[key] = []

    def _get_action_and_value(
        self,
        obs_tensor: torch.Tensor,
        hidden_state: Optional[tuple] = None,
        action_tensor: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]:

        network_output = self.network(obs_tensor, hidden_state) if self.is_recurrent else self.network(obs_tensor)

        if self.is_recurrent:
            (logits, value), new_hidden_state = network_output
        else:
            (logits, value), new_hidden_state = network_output, None

        dist = Categorical(logits=logits)
        if action_tensor is None:
            action_tensor = torch.argmax(logits, dim=-1) if deterministic else dist.sample()

        log_prob = dist.log_prob(action_tensor)
        entropy = dist.entropy()
        return action_tensor, log_prob, value, entropy, new_hidden_state

    def select_action(
        self, obs: np.ndarray, hidden_state: tuple | None, deterministic: bool = False
    ) -> Tuple[int, tuple | None]:
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).to(self.device, dtype=self.obs_dtype).unsqueeze(0)
            action, log_prob, value, _, new_hidden_state = self._get_action_and_value(
                obs_tensor, hidden_state=hidden_state, deterministic=deterministic
            )
        self.cached_log_prob = log_prob.item()
        self.cached_value = value.item()
        return action.item(), new_hidden_state

    def store_transition(self, obs, action, reward, done, hidden_state):
        self.memory["obs"].append(obs)
        self.memory["actions"].append(action)
        self.memory["log_probs"].append(self.cached_log_prob)
        self.memory["rewards"].append(reward)
        self.memory["dones"].append(done)
        self.memory["values"].append(self.cached_value)
        if self.is_recurrent:
            self.memory["hidden_states"].append(hidden_state)

    def update(self, last_value: float, last_done: bool):
        obs = torch.from_numpy(np.array(self.memory["obs"])).to(self.device, dtype=self.obs_dtype)
        actions = torch.tensor(self.memory["actions"], dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(self.memory["log_probs"], dtype=torch.float32, device=self.device)
        hidden_states = self.memory["hidden_states"] if self.is_recurrent else None

        with torch.no_grad():
            rewards = torch.tensor(self.memory["rewards"], dtype=torch.float32, device=self.device)
            dones = torch.tensor(self.memory["dones"], dtype=torch.float32, device=self.device)
            values = torch.tensor(self.memory["values"], dtype=torch.float32, device=self.device)
            advantages = torch.zeros_like(rewards)
            last_gae_lam = 0
            for t in reversed(range(len(rewards))):
                next_non_terminal = 1.0 - (float(last_done) if t == len(rewards) - 1 else dones[t + 1])
                next_value = last_value if t == len(rewards) - 1 else values[t + 1]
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

                batch_hidden_states = None
                if self.is_recurrent:
                    # NOTE: This is an approximation. We use the stored hidden state for each
                    # transition independently, because the batch is shuffled. A more correct
                    # implementation would require sequence-based batching, which is more complex.
                    batch_carries = [hidden_states[i] for i in batch_idxs]
                    batch_hidden_states = self.network.stack_carries(batch_carries)

                _, new_log_probs, new_values, entropy, _ = self._get_action_and_value(
                    batch_obs, batch_hidden_states, batch_actions
                )

                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.functional.mse_loss(new_values, batch_returns)
                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip)
                self.optimizer.step()

        self.clear_memory()
        return {"ppo/actor_loss": actor_loss.item(), "ppo/critic_loss": critic_loss.item(), "ppo/entropy": entropy.mean().item()}
