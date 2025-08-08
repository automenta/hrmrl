import gymnasium as gym
import numpy as np


class DiscretizingWrapper(gym.ObservationWrapper):
    def __init__(
        self, env: gym.Env, n_bins: int, default_clip_value: float = 10.0
    ):
        """
        A wrapper to discretize continuous observation spaces from a Box space
        to a MultiDiscrete space. It automatically handles infinite bounds by
        clipping them to a default value.

        :param env: The gymnasium environment.
        :param n_bins: The number of bins to discretize each dimension into.
        :param default_clip_value: The value to use for clipping infinite
            bounds.
        """
        super().__init__(env)

        if not isinstance(env.observation_space, gym.spaces.Box):
            raise ValueError(
                "DiscretizingWrapper only works with Box observation spaces."
            )

        self.n_bins = n_bins

        # Handle observation space bounds
        self.obs_low = self.observation_space.low.copy()
        self.obs_high = self.observation_space.high.copy()

        # Replace inf with a default large value
        self.obs_low[self.obs_low == -np.inf] = -default_clip_value
        self.obs_high[self.obs_high == np.inf] = default_clip_value

        # Define the new observation space
        self.observation_space = gym.spaces.MultiDiscrete(
            [self.n_bins] * len(self.obs_low)
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Discretizes the continuous observation.
        """
        discretized_obs = []
        for i, val in enumerate(obs):
            # Clip the value to be within the defined bounds
            clipped_val = np.clip(val, self.obs_low[i], self.obs_high[i])

            # Calculate bin index
            bin_width = (self.obs_high[i] - self.obs_low[i]) / self.n_bins

            if bin_width > 0:
                # Subtracting a small epsilon to handle the case where val is exactly at the upper bound
                bin_index = int((clipped_val - self.obs_low[i]) / bin_width)
            else:
                bin_index = 0

            # Clamp index to be within [0, n_bins-1]
            bin_index = max(0, min(bin_index, self.n_bins - 1))

            discretized_obs.append(bin_index)

        return np.array(discretized_obs, dtype=self.observation_space.dtype)
