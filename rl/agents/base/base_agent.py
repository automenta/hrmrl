import abc
import torch


class BaseAgent(abc.ABC):
    def __init__(self, obs_space, action_space, device, network, lr, gamma):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.network = network
        self.lr = lr
        self.gamma = gamma
        self.is_recurrent = (
            hasattr(self.network, "stateful") and self.network.stateful
        )

    def get_initial_hidden_state(self, batch_size=1) -> tuple | None:
        """
        Returns the initial hidden state for the network.
        Returns None if the network is not recurrent.
        """
        if self.is_recurrent:
            if hasattr(self.network, "get_initial_carry"):
                return self.network.get_initial_carry(batch_size)
            else:
                raise NotImplementedError(
                    "Stateful network must implement get_initial_carry()"
                )
        return None

    @abc.abstractmethod
    def select_action(self, obs, hidden_state, deterministic: bool = False):
        """
        Selects an action given the current observation and hidden state.
        Returns a tuple of (action, new_hidden_state).
        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(self, *args, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def save(self, path):
        raise NotImplementedError

    @abc.abstractmethod
    def load(self, path):
        raise NotImplementedError
