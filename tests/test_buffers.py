import torch
import numpy as np
import gymnasium as gym

from rl.utils.buffer import ReplayBuffer, RolloutBuffer


def test_replay_buffer():
    obs_space = gym.spaces.Box(low=0, high=1, shape=(3,))
    action_space = gym.spaces.Discrete(2)
    buffer = ReplayBuffer(
        buffer_size=100,
        obs_space=obs_space,
        action_space=action_space,
        device="cpu",
    )

    for i in range(10):
        obs = obs_space.sample()
        action = action_space.sample()
        reward = float(i)
        next_obs = obs_space.sample()
        done = False
        info = {}
        buffer.add(obs, next_obs, action, reward, done, info)

    assert len(buffer.observations) == 100
    assert buffer.pos == 10

    samples = buffer.sample(batch_size=5)
    assert samples.observations.shape == (5, 3)
    assert samples.actions.shape == (5,)
    assert samples.rewards.shape == (5,)
    assert samples.next_observations.shape == (5, 3)
    assert samples.dones.shape == (5,)


def test_rollout_buffer():
    obs_space = gym.spaces.Box(low=0, high=1, shape=(3,))
    action_space = gym.spaces.Discrete(2)
    buffer = RolloutBuffer(
        buffer_size=10,
        obs_space=obs_space,
        action_space=action_space,
        device="cpu",
        gamma=0.99,
        gae_lambda=0.95,
    )

    for i in range(10):
        obs = obs_space.sample()
        action = action_space.sample()
        reward = float(i)
        done = False
        value = torch.randn(1)
        log_prob = torch.randn(1)
        buffer.add(obs, action, reward, done, value, log_prob)

    assert buffer.pos == 10

    last_values = torch.randn(1)
    dones = np.zeros(1)
    buffer.compute_returns_and_advantages(last_values, dones)

    for rollout_data in buffer.get(batch_size=5):
        assert rollout_data.observations.shape == (5, 3)
        assert rollout_data.actions.shape == (5,)
        assert rollout_data.old_log_probs.shape == (5,)
        assert rollout_data.advantages.shape == (5,)
        assert rollout_data.returns.shape == (5,)
        break
