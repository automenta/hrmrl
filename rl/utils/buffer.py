import numpy as np
import torch
from typing import NamedTuple, Optional, Dict, Any, Tuple, List


class ReplayBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor


class ReplayBuffer:
    def __init__(
        self,
        buffer_size: int,
        obs_space: np.ndarray,
        action_space: np.ndarray,
        device: str,
        n_envs: int = 1,
    ):
        self.buffer_size = buffer_size
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.n_envs = n_envs

        self.pos = 0
        self.full = False

        self.observations = np.zeros(
            (self.buffer_size, self.n_envs) + self.obs_space.shape,
            dtype=self.obs_space.dtype,
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs),
            dtype=self.action_space.dtype,
        )
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.next_observations = np.zeros(
            (self.buffer_size, self.n_envs) + self.obs_space.shape,
            dtype=self.obs_space.dtype,
        )

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: Dict[str, Any],
    ):
        self.observations[self.pos] = np.array(obs).copy()
        self.actions[self.pos] = np.array(action).copy()
        self.rewards[self.pos] = np.array(reward).copy()
        self.dones[self.pos] = np.array(done).copy()
        self.next_observations[self.pos] = np.array(next_obs).copy()

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def sample(self, batch_size: int) -> ReplayBufferSamples:
        upper_bound = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)
        return self._get_samples(batch_inds)

    def _get_samples(self, batch_inds: np.ndarray) -> ReplayBufferSamples:
        data = (
            self.observations[batch_inds, 0, :],
            self.actions[batch_inds, 0],
            self.next_observations[batch_inds, 0, :],
            self.dones[batch_inds].squeeze(),
            self.rewards[batch_inds].squeeze(),
        )
        return ReplayBufferSamples(*[self.to_torch(x) for x in data])

    def to_torch(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)


class RolloutBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    hidden_states: Optional[Tuple[torch.Tensor, ...]]
    next_hidden_states: Optional[Tuple[torch.Tensor, ...]]


class RolloutBuffer:
    def __init__(
        self,
        buffer_size: int,
        obs_space: np.ndarray,
        action_space: np.ndarray,
        device: str,
        gamma: float,
        gae_lambda: float,
        n_envs: int = 1,
        hidden_state_shapes: Optional[List[Tuple[int, ...]]] = None,
    ):
        self.buffer_size = buffer_size
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.n_envs = n_envs
        self.hidden_state_shapes = hidden_state_shapes

        self.pos = 0
        self.full = False

        self.observations = np.zeros(
            (self.buffer_size, self.n_envs) + self.obs_space.shape,
            dtype=self.obs_space.dtype,
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs) + self.action_space.shape,
            dtype=self.action_space.dtype,
        )
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        if self.hidden_state_shapes is not None:
            self.hidden_states = [
                np.zeros(
                    (self.buffer_size, self.n_envs) + shape,
                    dtype=np.float32,
                )
                for shape in self.hidden_state_shapes
            ]
            self.next_hidden_states = [
                np.zeros(
                    (self.buffer_size, self.n_envs) + shape,
                    dtype=np.float32,
                )
                for shape in self.hidden_state_shapes
            ]

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor,
        hidden_state: Optional[Tuple[torch.Tensor, ...]] = None,
        next_hidden_state: Optional[Tuple[torch.Tensor, ...]] = None,
    ):
        self.observations[self.pos] = np.array(obs).copy()
        self.actions[self.pos] = np.array(action).copy()
        self.rewards[self.pos] = np.array(reward).copy()
        self.dones[self.pos] = np.array(done).copy()
        self.values[self.pos] = value.clone().cpu().numpy()
        self.log_probs[self.pos] = log_prob.clone().cpu().numpy()
        if self.hidden_state_shapes is not None:
            for i, (h, h_next) in enumerate(zip(hidden_state, next_hidden_state)):
                self.hidden_states[i][self.pos] = h.clone().cpu().numpy()
                self.next_hidden_states[i][self.pos] = h_next.clone().cpu().numpy()
        self.pos += 1

    def compute_returns_and_advantages(self, last_values: torch.Tensor, dones: np.ndarray):
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]
            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )
            last_gae_lam = (
                delta
                + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            )
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values

    def get(self, batch_size: Optional[int] = None) -> RolloutBufferSamples:
        indices = np.random.permutation(self.buffer_size * self.n_envs)

        # Reshape to (n_steps * n_envs, ...)
        observations = self.observations.reshape((-1,) + self.obs_space.shape)
        actions = self.actions.reshape((-1,) + self.action_space.shape)
        log_probs = self.log_probs.reshape(-1)
        advantages = self.advantages.reshape(-1)
        returns = self.returns.reshape(-1)

        hidden_states_batch = None
        next_hidden_states_batch = None
        if self.hidden_state_shapes is not None:
            hidden_states_batch = tuple(
                s.reshape((-1,) + s.shape[2:]) for s in self.hidden_states
            )
            next_hidden_states_batch = tuple(
                s.reshape((-1,) + s.shape[2:]) for s in self.next_hidden_states
            )

        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(
                indices[start_idx : start_idx + batch_size],
                hidden_states_batch,
                next_hidden_states_batch,
            )
            start_idx += batch_size

    def _get_samples(
        self,
        batch_inds: np.ndarray,
        hidden_states: Optional[Tuple[np.ndarray, ...]] = None,
        next_hidden_states: Optional[Tuple[np.ndarray, ...]] = None,
    ) -> RolloutBufferSamples:
        data = (
            self.observations.reshape((-1,) + self.obs_space.shape)[batch_inds],
            self.actions.reshape((-1,) + self.action_space.shape)[batch_inds],
            self.log_probs.reshape(-1)[batch_inds],
            self.advantages.reshape(-1)[batch_inds],
            self.returns.reshape(-1)[batch_inds],
        )
        if self.hidden_state_shapes is not None:
            hidden_states_batch = tuple(
                s[batch_inds] for s in hidden_states
            )
            next_hidden_states_batch = tuple(
                s[batch_inds] for s in next_hidden_states
            )
            data += (hidden_states_batch, next_hidden_states_batch)
        else:
            data += (None, None)

        return RolloutBufferSamples(*[self.to_torch(x) for x in data])

    def to_torch(self, array: Any) -> Any:
        if isinstance(array, tuple):
            return tuple(self.to_torch(x) for x in array)
        if array is None:
            return None
        return torch.from_numpy(array).to(self.device)
