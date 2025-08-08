import time
import os
import torch
import numpy as np
from omegaconf import DictConfig
from typing import Optional, Dict, Any

from rl.agents.base.base_agent import BaseAgent


class Trainer:
    def __init__(self, cfg: DictConfig, agent: BaseAgent, env, logger):
        self.cfg = cfg
        self.agent = agent
        self.env = env
        self.logger = logger
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.run_name = f"{self.cfg.agent.name}_{self.cfg.network.name}_{self.cfg.env.id.replace('/', '_')}_{int(time.time())}"
        self.output_dir = os.path.join("outputs", self.run_name)
        self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        self.best_eval_reward = -np.inf

    def train(self):
        obs, _ = self.env.reset(seed=self.cfg.seed)
        hidden_state = self.agent.get_initial_hidden_state()
        episode_reward = 0
        episode_length = 0
        episode_count = 0

        for global_step in range(1, self.cfg.trainer.total_timesteps + 1):
            action, new_hidden_state = self.agent.select_action(obs, hidden_state)

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            info["hidden_state"] = hidden_state
            self.agent.store_transition(obs, action, reward, next_obs, done, info)

            obs = next_obs
            hidden_state = new_hidden_state
            episode_reward += reward
            episode_length += 1

            # The agent is responsible for deciding when to update.
            train_metrics = self.agent.update(last_value=None, last_done=done)
            if train_metrics:
                self.logger.log_metrics(train_metrics, global_step)

            if done:
                episode_count += 1
                self.logger.log_metrics(
                    {
                        "episode/reward": episode_reward,
                        "episode/length": episode_length,
                        "episode/count": episode_count,
                    },
                    global_step,
                )
                obs, _ = self.env.reset(seed=self.cfg.seed)
                hidden_state = self.agent.get_initial_hidden_state()
                episode_reward = 0
                episode_length = 0

    def save_checkpoint(self, eval_reward: float):
        self.agent.save(os.path.join(self.checkpoints_dir, "latest.pth"))
        if eval_reward > self.best_eval_reward:
            self.best_eval_reward = eval_reward
            self.agent.save(os.path.join(self.checkpoints_dir, "best.pth"))
            print(f"New best model saved with reward {eval_reward}")

    def close(self):
        self.env.close()
