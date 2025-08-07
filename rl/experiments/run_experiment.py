import time
import os
import csv
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import gymnasium as gym
import wandb

# Add root to path to allow imports
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from rl.agents.ppo import PPOAgent
from rl.agents.dqn import DQNAgent
from rl.agents.vpg import VPGAgent
from rl.agents.reinforce import REINFORCEAgent
from rl.environments.wrapper import DiscretizingWrapper

def setup_logging(cfg: DictConfig):
    run_name = f"{cfg.agent.name}_{cfg.network.name}_{cfg.env.id}_{int(time.time())}"
    if cfg.wandb.project:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
            name=run_name,
            monitor_gym=True,
            save_code=True
        )

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{run_name}.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["global_step", "episode", "episode_reward", "episode_length"])

    return run_name, csv_writer, csv_file

def log_data(writer, step, episode, ep_reward, ep_len, use_wandb: bool):
    writer.writerow([step, episode, ep_reward, ep_len])
    if use_wandb:
        wandb.log({
            "global_step": step,
            "rollout/episode": episode,
            "rollout/episode_reward": ep_reward,
            "rollout/episode_length": ep_len
        })

@hydra.main(config_path="../../config/rl", config_name="config", version_base=None)
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)

    # Workaround for file system issue where cartpole.yaml cannot be modified
    if 'env' not in cfg:
        cfg.env = cfg._group_
        del cfg['_group_']

    print(OmegaConf.to_yaml(cfg))

    run_name, csv_writer, csv_file = setup_logging(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Environment Setup ---
    env = gym.make(cfg.env.id, render_mode=None)
    if cfg.network.name == 'hrm':
        env = DiscretizingWrapper(env, n_bins=cfg.env.discretize.n_bins)

    # --- Agent Setup ---
    # This part will be refactored in a later step to decouple agent from network
    agent_class = {
        'ppo': PPOAgent,
        'dqn': DQNAgent,
        'vpg': VPGAgent,
        'reinforce': REINFORCEAgent
    }[cfg.agent.name]

    # This is a bit messy, we will clean this up in the next steps
    # by refactoring agents to accept a network object.
    agent_config = {
        'obs_space': env.observation_space,
        'action_space': env.action_space,
        'device': device,
        'network_type': cfg.network.name,
        'lr': cfg.agent.lr,
        'gamma': cfg.agent.gamma,
    }
    if cfg.agent.name == 'ppo':
        agent_config.update({
            'ppo_epochs': cfg.agent.ppo_epochs,
            'batch_size': cfg.agent.batch_size,
            'gae_lambda': cfg.agent.gae_lambda,
            'ppo_clip': cfg.agent.ppo_clip,
            'ent_coef': cfg.agent.ent_coef,
            'vf_coef': cfg.agent.vf_coef,
            'grad_clip': cfg.agent.grad_clip,
        })
    elif cfg.agent.name == 'dqn':
        # In a future step, I'll read the dqn agent to see what params it needs
        agent_config.update({'batch_size': cfg.agent.batch_size})

    agent = agent_class(**agent_config)

    # --- Training Loop ---
    # This will be moved to a Trainer class in the next step
    obs, _ = env.reset(seed=cfg.seed)
    episode_reward = 0
    episode_length = 0
    episode_count = 0

    for global_step in range(1, cfg.total_timesteps + 1):
        if cfg.agent.name == 'ppo':
            action, log_prob, value = agent.select_action(obs)
        else:
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if cfg.agent.name == 'ppo':
            agent.store_transition(obs, action, log_prob, reward, done, value)
        elif cfg.agent.name == 'dqn':
            # This logic will be moved into the agent class
            # agent.add_to_replay_buffer(obs, action, reward, next_obs, done)
            if global_step > 1000: # hardcoded value from old script
                agent.update()
        elif cfg.agent.name == 'vpg':
            agent.rewards.append(reward)
            agent.dones.append(done)
        elif cfg.agent.name == 'reinforce':
            agent.rewards.append(reward)

        obs = next_obs
        episode_reward += reward
        episode_length += 1

        if cfg.agent.name == 'ppo' and global_step % cfg.agent.n_steps == 0:
            with torch.no_grad():
                obs_tensor = torch.from_numpy(next_obs).to(device, dtype=agent.obs_dtype).unsqueeze(0)
                _, _, last_value, _ = agent._get_action_and_value(obs_tensor)
            agent.update(last_value.item(), done)

        if done:
            if cfg.agent.name in ['vpg', 'reinforce']:
                agent.update()

            episode_count += 1
            print(f"E: {episode_count}, S: {global_step}, Reward: {episode_reward}, Length: {episode_length}")
            log_data(csv_writer, global_step, episode_count, episode_reward, episode_length, cfg.wandb.project is not None)

            obs, _ = env.reset(seed=cfg.seed)
            episode_reward = 0
            episode_length = 0

    env.close()
    csv_file.close()
    if cfg.wandb.project:
        wandb.finish()

if __name__ == "__main__":
    main()
