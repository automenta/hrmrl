import argparse
import gymnasium as gym
import torch
import numpy as np
import time
import csv

# Add root to path to allow imports
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from rl.agents.ppo import PPOAgent
from rl.agents.dqn import DQNAgent
from rl.agents.vpg import VPGAgent
from rl.agents.reinforce import REINFORCEAgent
from rl.environments.wrapper import DiscretizingWrapper

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, default="CartPole-v1", help="Gymnasium environment ID")
    parser.add_argument("--agent", type=str, default="ppo", choices=['ppo', 'dqn', 'vpg', 'reinforce'], help="RL agent to use")
    parser.add_argument("--network_type", type=str, default="mlp", choices=['mlp', 'hrm'], help="Network architecture to use")
    parser.add_argument("--total_timesteps", type=int, default=50000, help="Total number of timesteps for the experiment")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for the optimizer")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")

    # PPO specific args
    parser.add_argument("--n_steps", type=int, default=2048, help="Number of steps to collect per rollout for PPO")
    parser.add_argument("--batch_size", type=int, default=64, help="Minibatch size for PPO updates")
    parser.add_argument("--ppo_epochs", type=int, default=10, help="Number of epochs to update policy per rollout for PPO")

    # HRM specific args
    parser.add_argument("--n_bins", type=int, default=16, help="Number of bins for observation discretization for HRM")

    # Logging args
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--wandb_project", type=str, default="hrm_rl_experiments", help="W&B project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="W&B entity (user or team)")

    return parser.parse_args()

def setup_logging(args):
    run_name = f"{args.agent}_{args.network_type}_{args.env_id}_{int(time.time())}"
    if not args.no_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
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

def log_data(writer, step, episode, ep_reward, ep_len, no_wandb=False):
    writer.writerow([step, episode, ep_reward, ep_len])
    if not no_wandb:
        import wandb
        wandb.log({
            "global_step": step,
            "rollout/episode": episode,
            "rollout/episode_reward": ep_reward,
            "rollout/episode_length": ep_len
        })

def main(args):
    run_name, csv_writer, csv_file = setup_logging(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Environment Setup ---
    env = gym.make(args.env_id, render_mode=None)
    if args.network_type == 'hrm':
        env = DiscretizingWrapper(env, n_bins=args.n_bins)

    # --- Agent Setup ---
    agent_class = {'ppo': PPOAgent, 'dqn': DQNAgent, 'vpg': VPGAgent, 'reinforce': REINFORCEAgent}[args.agent]
    agent_config = {
        'obs_space': env.observation_space,
        'action_space': env.action_space,
        'device': device,
        'network_type': args.network_type,
        'lr': args.lr,
        'gamma': args.gamma,
    }
    if args.agent == 'ppo':
        agent_config.update({'ppo_epochs': args.ppo_epochs, 'batch_size': args.batch_size})
    elif args.agent == 'dqn':
        agent_config.update({'batch_size': args.batch_size})

    agent = agent_class(**agent_config)


    # --- Training Loop ---
    obs, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    episode_count = 0

    for global_step in range(1, args.total_timesteps + 1):
        # Action selection
        if args.agent == 'ppo':
            action, log_prob, value = agent.select_action(obs)
        else:
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # --- Agent-specific transition handling and updates ---
        if args.agent == 'ppo':
            agent.store_transition(obs, action, log_prob, reward, done, value)
        elif args.agent == 'dqn':
            agent.add_to_replay_buffer(obs, action, reward, next_obs, done)
            if global_step > 1000:
                agent.update()
        elif args.agent == 'vpg':
            agent.rewards.append(reward)
            agent.dones.append(done)
        elif args.agent == 'reinforce':
            agent.rewards.append(reward)

        obs = next_obs
        episode_reward += reward
        episode_length += 1

        # PPO updates at the end of a rollout
        if args.agent == 'ppo' and global_step % args.n_steps == 0:
            with torch.no_grad():
                obs_tensor = torch.from_numpy(next_obs).to(device, dtype=agent.obs_dtype).unsqueeze(0)
                _, _, last_value, _ = agent._get_action_and_value(obs_tensor)
            agent.update(last_value.item(), done)

        if done:
            if args.agent in ['vpg', 'reinforce']:
                agent.update()

            episode_count += 1
            print(f"E: {episode_count}, S: {global_step}, Reward: {episode_reward}, Length: {episode_length}")
            log_data(csv_writer, global_step, episode_count, episode_reward, episode_length, args.no_wandb)

            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0

    env.close()
    csv_file.close()
    if not args.no_wandb:
        import wandb
        wandb.finish()

if __name__ == "__main__":
    args = parse_args()
    main(args)
