import pytest
import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional

from rl.networks.generic_mlp import GenericMLP
from rl.networks.wrappers import ActorCriticWrapper
from rl.agents.ppo import PPOAgent


class MemoryEnv(gym.Env):
    """
    A simple environment where the agent must remember the observation from the first step.
    - On reset, a goal (0 or 1) is chosen. The first observation is the goal.
    - Subsequent observations are 2 (a neutral value).
    - The episode has a fixed length of `episode_len`.
    - At the last step, the agent receives a reward of +1 if it chooses the action
      matching the goal, and 0 otherwise.
    """

    def __init__(self, episode_len=4):
        super().__init__()
        self.episode_len = episode_len
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(3)  # 0, 1 are goals, 2 is neutral
        self.goal = 0
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.goal = self.np_random.integers(0, 2)
        self.current_step = 0
        obs = self.goal
        return np.array([obs]), {}

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.episode_len

        if done:
            reward = 1.0 if action == self.goal else 0.0
        else:
            reward = 0.0

        obs = 2  # Neutral observation after the first step

        return np.array([obs]), reward, done, False, {}


def test_ppo_stateless_learning():
    """
    Tests that the PPO agent with a stateless network fails to solve the MemoryEnv.
    """
    device = "cpu"
    env = MemoryEnv(episode_len=4)

    # For the stateless agent, we create a simple MLP
    actor = GenericMLP(3, 2, [])
    critic = GenericMLP(3, 1, [])
    net = ActorCriticWrapper(actor, critic).to(device)
    net.stateful = False
    # Monkey-patch the forward pass to one-hot encode the input
    original_forward = net.forward

    def new_forward(self, obs):
        obs_one_hot = torch.nn.functional.one_hot(
            obs.squeeze(-1).long(), num_classes=3
        ).float()
        return original_forward(obs_one_hot)

    net.forward = new_forward.__get__(net, ActorCriticWrapper)

    agent = PPOAgent(
        obs_space=env.observation_space,
        action_space=env.action_space,
        device=device,
        network=net,
        n_steps=256,
        batch_size=8,
        sequence_length=16,
        ppo_epochs=10,
        lr=0.001,
    )

    total_timesteps = 100
    episode_rewards = []

    obs, _ = env.reset()
    hidden_state = agent.get_initial_hidden_state()

    for step in range(total_timesteps):
        action, new_hidden_state = agent.select_action(obs, hidden_state)
        next_obs, reward, done, _, info = env.step(action)

        info["hidden_state"] = hidden_state
        agent.store_transition(obs, action, reward, next_obs, done, info)

        obs = next_obs
        hidden_state = new_hidden_state

        if (step + 1) % agent.n_steps == 0:
            with torch.no_grad():
                obs_tensor = (
                    torch.from_numpy(next_obs)
                    .to(device, dtype=agent.obs_dtype)
                    .unsqueeze(0)
                )
                # The monkey-patched network handles the one-hot encoding
                logits, value = agent.network(obs_tensor)
                last_value = value.item()
            agent.update(last_value, done)

        if done:
            episode_rewards.append(reward)
            obs, _ = env.reset()
            hidden_state = agent.get_initial_hidden_state()

    # We expect the agent to fail to learn, so the average reward should be low.
    last_rewards = np.mean(episode_rewards[-20:])
    assert (
        last_rewards < 0.7
    ), f"Stateless agent learned unexpectedly, final avg reward: {last_rewards}"
