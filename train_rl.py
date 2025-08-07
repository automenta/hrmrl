import torch
import gymnasium as gym
import minigrid
import hydra
from omegaconf import DictConfig, OmegaConf
import random
import numpy as np
from collections import deque
import time

from rl.algorithms import PPO, A2C, VPG, REINFORCE
from models.hrm.hrm_rl_v1 import HRM_RL

import gymnasium as gym
from gymnasium.spaces import Box

class MinigridWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = env.observation_space['image']
        # Permute the observation space from (H, W, C) to (C, H, W)
        self.observation_space = Box(
            low=0,
            high=255,
            shape=(self.observation_space.shape[2], self.observation_space.shape[0], self.observation_space.shape[1]),
            dtype=self.observation_space.dtype
        )

    def observation(self, obs):
        img = obs['image']
        return np.transpose(img, (2, 0, 1))

def get_class_from_string(class_path: str):
    parts = class_path.split('.')
    module_path = ".".join(parts[:-1])
    class_name = parts[-1]
    module = __import__(module_path, fromlist=[class_name])
    return getattr(module, class_name)

@hydra.main(config_path="config/rl", config_name="config", version_base=None)
def main(cfg: DictConfig):
    # --- Initialization ---
    print(OmegaConf.to_yaml(cfg))

    # 1. Seed
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3. Environment
    def make_env():
        env = gym.make(cfg.env.name)
        if cfg.env.name.startswith("MiniGrid"):
            env = MinigridWrapper(env)
        return env

    envs = gym.vector.SyncVectorEnv([make_env for _ in range(cfg.num_envs)])
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "Only discrete action spaces are supported."

    # 4. Model
    model_class = get_class_from_string(cfg.model['class'])
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    model_config.pop('class')
    model_config.pop('name')
    model_config['batch_size'] = cfg.num_envs
    model_config['obs_space'] = envs.single_observation_space.shape
    model_config['action_space'] = envs.single_action_space.n

    model = model_class(model_config).to(device)

    # 5. Algorithm & Optimizer
    algo_class = get_class_from_string(cfg.algorithm['class'])
    optim_class = get_class_from_string(cfg.algorithm['optimizer_class'])

    optimizer = optim_class(model.parameters(), lr=cfg.algorithm.lr, weight_decay=cfg.algorithm.weight_decay)

    algo_config = OmegaConf.to_container(cfg.algorithm, resolve=True)
    algo_config.pop('class')
    algo_config.pop('name')
    algo_config.pop('optimizer_class')
    algo_config.pop('lr')
    algo_config.pop('weight_decay')

    # This is a bit manual, could be improved with a factory or by passing the whole config
    if cfg.algorithm.name == 'ppo':
        algo = algo_class(model=model, optimizer=optimizer, **algo_config)
    elif cfg.algorithm.name == 'a2c':
        algo_config['n_steps'] = cfg.n_steps
        algo = algo_class(model=model, optimizer=optimizer, **algo_config)
    else: # REINFORCE, VPG
        algo = algo_class(model=model, optimizer=optimizer, gamma=cfg.algorithm.gamma)

    # --- Training Loop ---
    obs = torch.tensor(envs.reset(seed=cfg.seed)[0]).to(device)
    carry = model.initial_carry(cfg.num_envs)
    # The `dones` signal for the first step is always True
    dones = torch.ones(cfg.num_envs, dtype=torch.bool).to(device)

    # Tracking
    ep_rewards = deque(maxlen=10)
    ep_lengths = deque(maxlen=10)

    num_updates = cfg.total_timesteps // (cfg.n_steps * cfg.num_envs)
    global_step = 0
    start_time = time.time()

    for update in range(1, num_updates + 1):
        # --- Experience Collection ---
        memory = []
        initial_carry_for_buffer = carry # Save the carry at the start of the rollout

        for step in range(cfg.n_steps):
            global_step += cfg.num_envs

            with torch.no_grad():
                new_carry, outputs = model(carry, obs, dones)
                policy_logits = outputs['policy_logits']
                dist = torch.distributions.Categorical(logits=policy_logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = outputs['value']

            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            dones = torch.tensor(terminated | truncated).to(device)

            memory.append({
                "obs": obs,
                "action": action,
                "log_prob": log_prob,
                "value": value,
                "reward": torch.tensor(reward).to(device),
                "done": dones,
            })

            obs = torch.tensor(next_obs).to(device)
            carry = new_carry

            if 'final_info' in info:
                for item in info['final_info']:
                    if item and 'episode' in item:
                        ep_rewards.append(item['episode']['r'])
                        ep_lengths.append(item['episode']['l'])

        # --- Learning Phase ---
        with torch.no_grad():
            _, next_outputs = model(carry, obs, dones)
            next_value = next_outputs['value']

        returns = torch.zeros(cfg.n_steps, cfg.num_envs).to(device)
        R = next_value
        for t in reversed(range(cfg.n_steps)):
            R = memory[t]['reward'] + cfg.algorithm.gamma * R * (1 - memory[t]['done'].float())
            returns[t] = R

        obs_seq = torch.stack([m['obs'] for m in memory])
        actions = torch.stack([m['action'] for m in memory])
        log_probs = torch.stack([m['log_prob'] for m in memory])
        values = torch.stack([m['value'] for m in memory])
        dones_seq = torch.stack([m['done'] for m in memory])

        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        memory_buffer = {
            "obs": obs_seq,
            "actions": actions,
            "log_probs": log_probs,
            "values": values,
            "returns": returns,
            "advantages": advantages,
            "dones": dones_seq,
            "initial_carry": initial_carry_for_buffer,
        }

        losses = algo.train(memory_buffer)

        # --- Logging ---
        if update % cfg.log_interval == 0 and len(ep_rewards) > 0:
            sps = int(global_step / (time.time() - start_time))
            print(f"Global Step: {global_step}, Update: {update}/{num_updates}, SPS: {sps}, Return: {np.mean(list(ep_rewards)):.2f}")

            log_data = {
                "global_step": global_step,
                "sps": sps,
                "episodic_return": np.mean(list(ep_rewards)),
                "episodic_length": np.mean(list(ep_lengths)),
            }
            for k, v in losses.items():
                log_data[f"loss_{k}"] = v

            # Simple print logging
            log_str = " | ".join([f"{k}: {v:.3f}" for k, v in log_data.items()])
            print(log_str)

    envs.close()

if __name__ == "__main__":
    main()
