import numpy as np
import gymnasium as gym
import os


class Evaluator:
    def __init__(
        self, agent, env_id: str, n_eval_episodes: int = 10, video_dir: str = None
    ):
        self.agent = agent
        self.env_id = env_id
        self.n_eval_episodes = n_eval_episodes
        self.video_dir = video_dir

        self.env = gym.make(env_id, render_mode="rgb_array")
        if self.video_dir:
            os.makedirs(self.video_dir, exist_ok=True)
            self.env = gym.wrappers.RecordVideo(
                self.env, self.video_dir, episode_trigger=lambda e: True
            )

    def evaluate(self) -> dict:
        episode_rewards = []
        episode_lengths = []

        for _ in range(self.n_eval_episodes):
            obs, _ = self.env.reset()
            done = False
            ep_reward = 0
            ep_len = 0
            while not done:
                # For evaluation, we want to take the best action, not a random one.
                # This requires a deterministic version of select_action.
                # I will need to add this to the agent interface.
                action = self.agent.select_action(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                ep_reward += reward
                ep_len += 1

            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_len)

        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)

        return {
            "eval/mean_reward": mean_reward,
            "eval/std_reward": std_reward,
            "eval/mean_length": np.mean(episode_lengths),
        }
