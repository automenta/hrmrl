import pytest
import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional

# Add root of the project to path, so we can import from `rl`
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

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
        self.observation_space = spaces.Discrete(3) # 0, 1 are goals, 2 is neutral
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

        obs = 2 # Neutral observation after the first step

        return np.array([obs]), reward, done, False, {}

class SimpleRecurrentNet(nn.Module):
    """A simple recurrent network for testing, using an LSTM."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.actor_head = nn.Linear(hidden_dim, output_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

        self.stateful = True
        self.hidden_dim = hidden_dim

    def forward(self, obs, hidden_state):
        # The observation is a single discrete value, so we one-hot encode it.
        obs_one_hot = torch.nn.functional.one_hot(obs.squeeze(-1).long(), num_classes=3).float()

        # LSTM expects input of shape (batch, seq_len, features)
        # Here, seq_len is 1 because we process one step at a time.
        if obs_one_hot.ndim == 2:
            obs_one_hot = obs_one_hot.unsqueeze(1)

        lstm_out, new_hidden_state = self.lstm(obs_one_hot, hidden_state)

        # We take the output of the last time step
        last_out = lstm_out[:, -1, :]

        logits = self.actor_head(last_out)
        value = self.critic_head(last_out).squeeze(-1)

        return (logits, value), new_hidden_state

    def get_initial_carry(self, batch_size=1):
        # The hidden state of an LSTM is a tuple of (hidden_state, cell_state)
        device = next(self.parameters()).device
        return (
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
            torch.zeros(1, batch_size, self.hidden_dim, device=device)
        )

    @staticmethod
    def stack_carries(carries: list):
        # Stacks a list of (h, c) tuples into a single batched (h, c) tuple.
        h_states = torch.cat([c[0] for c in carries], dim=1)
        c_states = torch.cat([c[1] for c in carries], dim=1)
        return (h_states, c_states)

@pytest.mark.parametrize("recurrent", [True, False])
def test_ppo_recurrent_learning(recurrent):
    """
    Tests that the PPO agent can solve the MemoryEnv with a recurrent network,
    and fails to solve it with a stateless network.
    """
    device = "cpu"
    env = MemoryEnv(episode_len=4)

    if recurrent:
        # For the recurrent agent, we use the simple LSTM network
        net = SimpleRecurrentNet(input_dim=3, hidden_dim=16, output_dim=2).to(device)
    else:
        # For the stateless agent, we create a simple MLP
        from rl.networks.generic_mlp import GenericMLP
        from rl.networks.wrappers import ActorCriticWrapper
        actor = GenericMLP(3, 2, [])
        critic = GenericMLP(3, 1, [])
        net = ActorCriticWrapper(actor, critic).to(device)
        net.stateful = False
        # Monkey-patch the forward pass to one-hot encode the input
        original_forward = net.forward
        def new_forward(self, obs):
            obs_one_hot = torch.nn.functional.one_hot(obs.squeeze(-1).long(), num_classes=3).float()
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

    total_timesteps = 10000
    episode_rewards = []

    obs, _ = env.reset()
    hidden_state = agent.get_initial_hidden_state()

    for step in range(total_timesteps):
        action, new_hidden_state = agent.select_action(obs, hidden_state)
        next_obs, reward, done, _, _ = env.step(action)

        agent.store_transition(obs, action, reward, done, hidden_state)

        obs = next_obs
        hidden_state = new_hidden_state

        if len(agent.memory['obs']) >= agent.n_steps:
            with torch.no_grad():
                obs_tensor = torch.from_numpy(next_obs).to(device, dtype=agent.obs_dtype).unsqueeze(0)
                if agent.is_recurrent:
                    (logits, value), _ = agent.network(obs_tensor, new_hidden_state)
                else:
                    # The monkey-patched network handles the one-hot encoding
                    logits, value = agent.network(obs_tensor)
                last_value = value.item()
            agent.update(last_value, done)

        if done:
            episode_rewards.append(reward)
            obs, _ = env.reset()
            hidden_state = agent.get_initial_hidden_state()

    # We expect learning to occur, so the average reward should be high.
    # The max possible reward is 1.0. Random chance is 0.5.
    # A successful agent should be getting close to 1.0.
    # We test if the average of the last 20 episodes is > 0.8 for recurrent, < 0.7 for stateless.
    last_rewards = np.mean(episode_rewards[-20:])

    if recurrent:
        assert last_rewards > 0.8, f"Recurrent agent failed to learn, final avg reward: {last_rewards}"
    else:
        assert last_rewards < 0.7, f"Stateless agent learned unexpectedly, final avg reward: {last_rewards}"
