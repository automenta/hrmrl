import numpy as np
import torch


class ReplayBuffer:
    """
    A simple replay buffer for off-policy RL algorithms.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple,
        action_dim: int,
        device: str,
        obs_dtype=np.float32,
    ):
        """
        :param capacity: The maximum size of the buffer.
        :param obs_shape: The shape of the observations.
        :param action_dim: The dimension of the actions.
        :param device: The torch device to store the tensors on.
        :param obs_dtype: The data type of the observations.
        """
        self.capacity = capacity
        self.device = device

        self.obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((capacity, action_dim), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.dones = np.zeros((capacity,), dtype=np.float32)

        self.idx = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        """
        Adds a transition to the buffer.
        """
        self.obs[self.idx] = obs
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_obs[self.idx] = next_obs
        self.dones[self.idx] = float(done)

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Samples a batch of transitions from the buffer.
        """
        idxs = np.random.randint(0, self.size, size=batch_size)

        obs_tensor = torch.from_numpy(self.obs[idxs]).to(self.device)
        next_obs_tensor = torch.from_numpy(self.next_obs[idxs]).to(self.device)

        return (
            obs_tensor,
            torch.as_tensor(self.actions[idxs], device=self.device),
            torch.as_tensor(self.rewards[idxs], device=self.device),
            next_obs_tensor,
            torch.as_tensor(self.dones[idxs], device=self.device),
        )

    def __len__(self) -> int:
        return self.size
