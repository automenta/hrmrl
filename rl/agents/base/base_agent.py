import abc


class BaseAgent(abc.ABC):
    def __init__(self, obs_space, action_space, device, network, lr, gamma):
        self.obs_space = obs_space
        self.action_space = action_space
        self.device = device
        self.network = network
        self.lr = lr
        self.gamma = gamma

    @abc.abstractmethod
    def select_action(self, obs, deterministic: bool = False):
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
