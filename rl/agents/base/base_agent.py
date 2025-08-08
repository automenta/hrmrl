from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import gymnasium as gym
import numpy as np
import torch.nn as nn


class BaseAgent(ABC):
    """
    The base class for all reinforcement learning agents.
    """

    def __init__(
        self,
        obs_space: gym.spaces.Space,
        action_space: gym.spaces.Discrete,
        network: nn.Module,
        device: str,
        lr: float,
        gamma: float,
    ):
        """
        :param obs_space: The observation space of the environment.
        :param action_space: The action space of the environment.
        :param network: The neural network to use.
        :param device: The device to use for training (e.g., 'cpu', 'cuda').
        :param lr: The learning rate for the optimizer.
        :param gamma: The discount factor.
        """
        self.obs_space = obs_space
        self.action_space = action_space
        self.network = network
        self.device = device
        self.lr = lr
        self.gamma = gamma
        self.is_recurrent = (
            hasattr(self.network, "stateful") and self.network.stateful
        )

    def get_initial_hidden_state(self, batch_size: int = 1) -> Optional[Tuple]:
        """
        Returns the initial hidden state for the network.
        Returns None if the network is not recurrent.

        :param batch_size: The batch size for the initial hidden state.
        :return: The initial hidden state, or None.
        """
        if self.is_recurrent:
            if hasattr(self.network, "get_initial_carry"):
                return self.network.get_initial_carry(batch_size)
            else:
                raise NotImplementedError(
                    "Stateful network must implement get_initial_carry()"
                )
        return None

    @abstractmethod
    def select_action(
        self,
        obs: np.ndarray,
        hidden_state: Optional[Tuple],
        deterministic: bool = False,
    ) -> Tuple[int, Optional[Tuple]]:
        """
        Selects an action given the current observation and hidden state.

        :param obs: The current observation from the environment.
        :param hidden_state: The current hidden state of the agent.
        :param deterministic: Whether to select the action deterministically
                              (e.g., for evaluation).
        :return: A tuple of (action, new_hidden_state).
        """
        raise NotImplementedError

    @abstractmethod
    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Dict[str, Any],
    ):
        """
        Stores a transition in the agent's memory or buffer.

        :param obs: The observation.
        :param action: The action taken.
        :param reward: The reward received.
        :param next_obs: The next observation.
        :param done: Whether the episode has terminated.
        :param info: A dictionary of additional information from the environment.
        """
        raise NotImplementedError

    @abstractmethod
    def update(
        self, last_value: Optional[float] = None, last_done: Optional[bool] = None
    ) -> Optional[Dict[str, float]]:
        """
        Performs a learning update step for the agent.
        This method is responsible for sampling from a buffer (if applicable)
        and updating the network weights.

        :param last_value: The value of the last state in the rollout.
                           Used by on-policy algorithms like PPO.
        :param last_done: Whether the last state in the rollout was terminal.
                          Used by on-policy algorithms like PPO.
        :return: A dictionary of training metrics, or None if no update was
                 performed.
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str):
        """
        Saves the agent's network weights to a file.

        :param path: The path to save the weights to.
        """
        raise NotImplementedError

    @abstractmethod
    def load(self, path: str):
        """
        Loads the agent's network weights from a file.

        :param path: The path to load the weights from.
        """
        raise NotImplementedError
