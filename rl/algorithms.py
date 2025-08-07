import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from collections import namedtuple

# A simple transition tuple, obs is not stored as it's not needed for training, only for model forward pass
Transition = namedtuple('Transition', ('action', 'log_prob', 'reward', 'done', 'value'))

class BaseAlgo:
    """Base class for all RL algorithms."""
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, gamma: float):
        self.model = model
        self.optimizer = optimizer
        self.gamma = gamma

    def train(self, batch: list[Transition]):
        """
        Train the model on a batch of transitions.
        This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def _calculate_returns(self, rewards: list[torch.Tensor]) -> torch.Tensor:
        """Calculates the discounted returns for a list of rewards."""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return torch.cat(returns)


class REINFORCE(BaseAlgo):
    """
    REINFORCE (Monte Carlo Policy Gradient) algorithm.
    """
    def train(self, batch: list[Transition]):
        # REINFORCE uses complete episodes, so the batch is a list of trajectories,
        # and each trajectory is a list of transitions.

        policy_loss = []

        for trajectory in batch:
            rewards = [t.reward for t in trajectory]
            log_probs = torch.stack([t.log_prob for t in trajectory])

            # Calculate discounted returns
            returns = self._calculate_returns(rewards)

            # Normalize returns for stability
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

            # Calculate policy loss
            policy_loss.append((-log_probs * returns).sum())

        # Sum losses from all trajectories
        self.optimizer.zero_grad()
        loss = torch.stack(policy_loss).sum()
        loss.backward()
        self.optimizer.step()

        return {"policy_loss": loss.item()}


class VPG(BaseAlgo):
    """
    Vanilla Policy Gradient (REINFORCE with Baseline) algorithm.
    """
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, gamma: float, value_loss_coef: float = 0.5, entropy_coef: float = 0.01):
        super().__init__(model, optimizer, gamma)
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

    def train(self, batch: list[list[Transition]]):
        policy_losses = []
        value_losses = []
        entropy_bonuses = []

        for trajectory in batch:
            rewards = [t.reward for t in trajectory]
            log_probs = torch.stack([t.log_prob for t in trajectory])
            values = torch.stack([t.value for t in trajectory])

            returns = self._calculate_returns(rewards)
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

            advantage = returns - values.detach()

            policy_losses.append((-log_probs * advantage).sum())
            value_losses.append(F.mse_loss(values, returns))

            # Entropy bonus for exploration
            dist = Categorical(logits=log_probs)
            entropy_bonuses.append(dist.entropy().sum())

        self.optimizer.zero_grad()
        policy_loss = torch.stack(policy_losses).sum()
        value_loss = torch.stack(value_losses).sum()
        entropy_bonus = torch.stack(entropy_bonuses).sum()

        loss = policy_loss - self.entropy_coef * entropy_bonus + self.value_loss_coef * value_loss
        loss.backward()
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_bonus.item()
        }


class A2C(BaseAlgo):
    """
    Advantage Actor-Critic (A2C) algorithm.
    This version uses n-step returns.
    """
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, gamma: float, n_steps: int, value_loss_coef: float = 0.5, entropy_coef: float = 0.01):
        super().__init__(model, optimizer, gamma)
        self.n_steps = n_steps
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

    def train(self, batch: list[Transition]):
        # A2C uses a batch of transitions collected over n_steps
        log_probs = torch.stack([t.log_prob for t in batch])
        values = torch.stack([t.value for t in batch])
        rewards = [t.reward for t in batch]

        # Calculate n-step returns
        returns = []
        R = batch[-1].value.detach() # Bootstrap from the last state
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = torch.cat(returns)

        advantage = returns - values.detach()

        policy_loss = (-log_probs * advantage).mean()
        value_loss = F.mse_loss(values, returns)

        dist = Categorical(logits=log_probs)
        entropy_bonus = dist.entropy().mean()

        self.optimizer.zero_grad()
        loss = policy_loss - self.entropy_coef * entropy_bonus + self.value_loss_coef * value_loss
        loss.backward()
        self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy_bonus.item()
        }


class PPO(BaseAlgo):
    """
    Proximal Policy Optimization (PPO) algorithm.
    This implementation is designed to work with a memory buffer collected by a runner.
    """
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, gamma: float,
                 ppo_epochs: int, ppo_clip: float, value_loss_coef: float = 0.5, entropy_coef: float = 0.01,
                 batch_size: int = 64):
        super().__init__(model, optimizer, gamma)
        self.ppo_epochs = ppo_epochs
        self.ppo_clip = ppo_clip
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size

    def train(self, memory_buffer: dict):
        """
        Train the model using the PPO algorithm on a buffer of experience.
        This version is adapted for recurrent models like HRM.
        """
        # Extract data from buffer
        obs_seq = memory_buffer['obs'] # Shape: (n_steps, num_envs, *obs_shape)
        actions = memory_buffer['actions'] # Shape: (n_steps, num_envs)
        old_log_probs = memory_buffer['log_probs'] # Shape: (n_steps, num_envs)
        returns = memory_buffer['returns'] # Shape: (n_steps, num_envs)
        advantages = memory_buffer['advantages'] # Shape: (n_steps, num_envs)
        initial_carry = memory_buffer['initial_carry']
        dones_seq = memory_buffer['dones'] # Shape: (n_steps, num_envs)

        # Flatten the batch for minibatch processing
        n_steps, num_envs = obs_seq.shape[:2]
        batch_size = n_steps * num_envs

        # The data is flattened from (n_steps, num_envs, ...) to (batch_size, ...)
        # This is a standard approach in libraries like Stable Baselines 3
        b_obs = obs_seq.reshape((batch_size, *obs_seq.shape[2:]))
        b_actions = actions.reshape(batch_size)
        b_old_log_probs = old_log_probs.reshape(batch_size)
        b_returns = returns.reshape(batch_size)
        b_advantages = advantages.reshape(batch_size)

        for epoch in range(self.ppo_epochs):
            print(f"  PPO Epoch {epoch + 1}/{self.ppo_epochs}")
            indices = torch.randperm(batch_size)

            for start in range(0, batch_size, self.batch_size):
                end = start + self.batch_size
                minibatch_indices = indices[start:end]

                # print(f"    Minibatch {start // self.batch_size + 1}/{(batch_size + self.batch_size - 1) // self.batch_size}")

                policy_logits, values = self.model.forward_actor_critic(b_obs[minibatch_indices])

                dist = Categorical(logits=policy_logits)
                log_probs = dist.log_prob(b_actions[minibatch_indices])
                entropy = dist.entropy().mean()

                ratio = torch.exp(log_probs - b_old_log_probs[minibatch_indices])

                adv = b_advantages[minibatch_indices]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(values.squeeze(), b_returns[minibatch_indices])

                loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item()
        }
