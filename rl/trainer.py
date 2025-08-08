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

        # Create a robust run name
        if "actor" in self.cfg.network:
            net_name = f"{self.cfg.network.actor.name}_actor_{self.cfg.network.critic.name}_critic"
            if self.cfg.network.actor.get("stateful", False):
                net_name += "_stateful"
        else:
            net_name = self.cfg.network.name
            if self.cfg.network.get("stateful", False):
                net_name += "_stateful"
        self.run_name = f"{self.cfg.agent.name}_{net_name}_{self.cfg.env.id.replace('/', '_')}_{int(time.time())}"

        self.output_dir = os.path.join("outputs", self.run_name)
        self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        self.results_dir = os.path.join(self.output_dir, "results")
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        video_dir = os.path.join(self.output_dir, "videos") if self.cfg.trainer.record_video else None
        self.evaluator = Evaluator(
            agent,
            env_id=cfg.env.id,
            n_eval_episodes=cfg.trainer.get("n_eval_episodes", 10),
            video_dir=video_dir,
        )
        self.best_eval_reward = -np.inf

        ep_log_path = os.path.join(self.results_dir, "ep_log.csv")
        self.ep_log_file = open(ep_log_path, "w", newline="")
        self.ep_log_writer = csv.writer(self.ep_log_file)
        self.ep_log_writer.writerow(["global_step", "episode", "episode_reward", "episode_length", "eval/mean_reward", "eval/std_reward", "eval/mean_length"])

        self.train_log_path = os.path.join(self.results_dir, "train_log.csv")
        self.train_log_file = None
        self.train_log_writer = None
        # Pre-create the train_log file for agents that will definitely use it.
        if self.cfg.agent.name in ["ppo", "dqn"]:
            # This is a bit of a hack, we don't know the keys yet.
            # The file will be opened properly when the first metrics arrive.
            # Just creating an empty file is enough to prevent FileNotFoundError.
            open(self.train_log_path, "w").close()


    def train(self):
        obs, _ = self.env.reset(seed=self.cfg.seed)
        hidden_state = self.agent.get_initial_hidden_state()
        episode_reward = 0
        episode_length = 0
        episode_count = 0
        last_eval_step = 0

        for global_step in range(1, self.cfg.trainer.total_timesteps + 1):
            action, new_hidden_state = self.agent.select_action(obs, hidden_state)

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            self.agent.store_transition(obs, action, reward, done, hidden_state)

            obs = next_obs
            hidden_state = new_hidden_state
            episode_reward += reward
            episode_length += 1

            train_metrics = None
            if self.cfg.agent.name == "ppo" and global_step % self.cfg.agent.get("n_steps", 2048) == 0:
                with torch.no_grad():
                    obs_tensor = torch.from_numpy(next_obs).to(self.device, dtype=self.agent.obs_dtype).unsqueeze(0)
                    _, _, last_value, _, _ = self.agent._get_action_and_value(obs_tensor, hidden_state)
                train_metrics = self.agent.update(last_value.item(), done)
            elif self.cfg.agent.name == "dqn" and global_step > self.cfg.agent.get("learning_starts", 1000):
                train_metrics = self.agent.update()

            if train_metrics:
                if self.train_log_writer is None:
                    self.train_log_file = open(self.train_log_path, "w", newline="")
                    self.train_log_writer = csv.DictWriter(self.train_log_file, fieldnames=["global_step"] + list(train_metrics.keys()))
                    self.train_log_writer.writeheader()
                train_metrics["global_step"] = global_step
                self.train_log_writer.writerow(train_metrics)

            if global_step - last_eval_step >= self.cfg.trainer.eval_interval:
                eval_metrics = self.evaluator.evaluate()
                print(f"Step: {global_step}, Eval metrics: {eval_metrics}")
                self.log_data(global_step, episode_count, episode_reward, episode_length, eval_metrics)
                if self.cfg.trainer.save_checkpoints:
                    self.save_checkpoint(eval_metrics["eval/mean_reward"])
                last_eval_step = global_step

            if done:
                if self.cfg.agent.name in ["vpg", "reinforce"]:
                    train_metrics = self.agent.update()
                    if train_metrics:
                        if self.train_log_writer is None:
                            self.train_log_file = open(self.train_log_path, "w", newline="")
                            self.train_log_writer = csv.DictWriter(self.train_log_file, fieldnames=["global_step"] + list(train_metrics.keys()))
                            self.train_log_writer.writeheader()
                        train_metrics["global_step"] = global_step
                        self.train_log_writer.writerow(train_metrics)

                episode_count += 1
                print(f"E: {episode_count}, S: {global_step}, Reward: {episode_reward}, Length: {episode_length}")
                self.log_data(global_step, episode_count, episode_reward, episode_length, {})
                obs, _ = self.env.reset(seed=self.cfg.seed)
                hidden_state = self.agent.get_initial_hidden_state()
                episode_reward = 0
                episode_length = 0

    def log_data(self, step, episode, ep_reward, ep_len, eval_metrics: dict):
        self.ep_log_writer.writerow([step, episode, ep_reward, ep_len, eval_metrics.get("eval/mean_reward", ""), eval_metrics.get("eval/std_reward", ""), eval_metrics.get("eval/mean_length", "")])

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
