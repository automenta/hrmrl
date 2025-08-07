import time
import os
import csv
import torch
import numpy as np
from omegaconf import DictConfig

from .evaluator import Evaluator


class Trainer:
    def __init__(self, cfg: DictConfig, agent, env):
        self.cfg = cfg
        self.agent = agent
        self.env = env
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Checkpointing and Logging
        self.run_name = f"{self.cfg.agent.name}_{self.cfg.network.name}_{self.cfg.env.id}_{int(time.time())}"
        self.output_dir = os.path.join("outputs", self.run_name)
        self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        self.results_dir = os.path.join(self.output_dir, "results")
        self.videos_dir = os.path.join(self.output_dir, "videos")
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Evaluation
        video_dir = self.videos_dir if self.cfg.trainer.record_video else None
        self.evaluator = Evaluator(
            agent,
            env_id=cfg.env.id,
            n_eval_episodes=cfg.trainer.get("n_eval_episodes", 10),
            video_dir=video_dir,
        )
        self.best_eval_reward = -np.inf

        # Episode log
        ep_log_path = os.path.join(self.results_dir, "ep_log.csv")
        self.ep_log_file = open(ep_log_path, "w", newline="")
        self.ep_log_writer = csv.writer(self.ep_log_file)
        self.ep_log_writer.writerow(
            [
                "global_step",
                "episode",
                "episode_reward",
                "episode_length",
                "eval/mean_reward",
                "eval/std_reward",
                "eval/mean_length",
            ]
        )

        # Training log
        self.train_log_path = os.path.join(self.results_dir, "train_log.csv")
        self.train_log_file = None
        self.train_log_writer = None

    def train(self):
        obs, _ = self.env.reset(seed=self.cfg.seed)
        episode_reward = 0
        episode_length = 0
        episode_count = 0

        last_eval_step = 0

        for global_step in range(1, self.cfg.trainer.total_timesteps + 1):
            action = self.agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # All agents should have a store_transition method
            self.agent.store_transition(obs, action, reward, done)

            obs = next_obs
            episode_reward += reward
            episode_length += 1

            # --- Agent-specific update logic ---
            train_metrics = None
            if (
                self.cfg.agent.name == "ppo"
                and global_step % self.cfg.agent.n_steps == 0
            ):
                with torch.no_grad():
                    obs_tensor = (
                        torch.from_numpy(next_obs)
                        .to(self.device, dtype=self.agent.obs_dtype)
                        .unsqueeze(0)
                    )
                    _, _, last_value, _ = self.agent._get_action_and_value(obs_tensor)
                train_metrics = self.agent.update(last_value.item(), done)
            elif self.cfg.agent.name == "dqn":
                if global_step > self.cfg.agent.get("learning_starts", 1000):
                    train_metrics = self.agent.update()

            if train_metrics:
                if self.train_log_writer is None:
                    self.train_log_file = open(self.train_log_path, "w", newline="")
                    self.train_log_writer = csv.DictWriter(
                        self.train_log_file,
                        fieldnames=["global_step"] + list(train_metrics.keys()),
                    )
                    self.train_log_writer.writeheader()
                train_metrics["global_step"] = global_step
                self.train_log_writer.writerow(train_metrics)

            # --- Evaluation ---
            if global_step - last_eval_step >= self.cfg.trainer.eval_interval:
                eval_metrics = self.evaluator.evaluate()
                print(f"Step: {global_step}, Eval metrics: {eval_metrics}")
                self.log_data(
                    global_step,
                    episode_count,
                    episode_reward,
                    episode_length,
                    eval_metrics,
                )
                if self.cfg.trainer.save_checkpoints:
                    self.save_checkpoint(eval_metrics["eval/mean_reward"])
                last_eval_step = global_step

            if done:
                if self.cfg.agent.name in ["vpg", "reinforce"]:
                    train_metrics = self.agent.update()
                    if train_metrics:
                        if self.train_log_writer is None:
                            self.train_log_file = open(
                                self.train_log_path, "w", newline=""
                            )
                            self.train_log_writer = csv.DictWriter(
                                self.train_log_file,
                                fieldnames=["global_step"] + list(train_metrics.keys()),
                            )
                            self.train_log_writer.writeheader()
                        train_metrics["global_step"] = global_step
                        self.train_log_writer.writerow(train_metrics)

                episode_count += 1
                print(
                    f"E: {episode_count}, S: {global_step}, Reward: {episode_reward}, Length: {episode_length}"
                )
                # We log training metrics at the end of an episode
                self.log_data(
                    global_step, episode_count, episode_reward, episode_length, {}
                )

                obs, _ = self.env.reset(seed=self.cfg.seed)
                episode_reward = 0
                episode_length = 0

    def log_data(self, step, episode, ep_reward, ep_len, eval_metrics: dict):
        self.ep_log_writer.writerow(
            [
                step,
                episode,
                ep_reward,
                ep_len,
                eval_metrics.get("eval/mean_reward", ""),
                eval_metrics.get("eval/std_reward", ""),
                eval_metrics.get("eval/mean_length", ""),
            ]
        )

    def save_checkpoint(self, eval_reward: float):
        self.agent.save(os.path.join(self.checkpoints_dir, "latest.pth"))
        if eval_reward > self.best_eval_reward:
            self.best_eval_reward = eval_reward
            self.agent.save(os.path.join(self.checkpoints_dir, "best.pth"))
            print(f"New best model saved with reward {eval_reward}")

    def close(self):
        self.ep_log_file.close()
        if self.train_log_file:
            self.train_log_file.close()
