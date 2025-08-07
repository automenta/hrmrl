import os
import sys
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import gymnasium as gym
import ale_py

# Add root to path to allow imports
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

from rl.agents.ppo import PPOAgent
from rl.agents.dqn import DQNAgent
from rl.agents.vpg import VPGAgent
from rl.agents.reinforce import REINFORCEAgent
from rl.environments.wrappers import DiscretizingWrapper
from gymnasium.wrappers import (
    GrayscaleObservation,
    ResizeObservation,
    FrameStackObservation as FrameStack,
    FlattenObservation,
)
from rl.trainer import Trainer
from rl.networks.mlp import ActorCriticMLP
from rl.networks.generic_mlp import GenericMLP
from rl.agents.hrm_rl_model import HRM_RL
from rl.utils.seeding import set_seed


@hydra.main(config_path="../../config/rl", config_name="config", version_base=None)
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)

    # Workaround for file system issue where cartpole.yaml cannot be modified
    if "env" not in cfg:
        cfg.env = cfg._group_
        del cfg["_group_"]

    print(OmegaConf.to_yaml(cfg))

    # --- Seeding ---
    set_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Environment Setup ---
    env = gym.make(cfg.env.id, render_mode="rgb_array" if cfg.trainer.record_video else None)

    # Apply Atari wrappers if specified
    if cfg.env.get("is_atari", False):
        if cfg.network.name != "hrm":
            raise ValueError(
                "Atari environments are only supported with the 'hrm' network."
            )
        env = GrayscaleObservation(env)
        shape = (
            cfg.env.wrapper_params.warp_frame.height,
            cfg.env.wrapper_params.warp_frame.width,
        )
        env = ResizeObservation(env, shape=shape)
        env = FrameStack(env, cfg.env.wrapper_params.frame_stack.num_stack)
        env = FlattenObservation(env)

    env.action_space.seed(cfg.seed)

    # Apply discretizing wrapper if needed (for HRM on continuous spaces)
    if cfg.network.name == "hrm" and not cfg.env.get("is_atari", False):
        env = DiscretizingWrapper(env, n_bins=cfg.env.discretize.n_bins)

    # --- Network Setup ---
    network = None
    if cfg.agent.name == "ppo":
        if cfg.network.name == "mlp":
            network = ActorCriticMLP(
                input_dim=env.observation_space.shape[0],
                action_dim=env.action_space.n,
                hidden_layers_actor=cfg.network.hidden_layers,
                hidden_layers_critic=cfg.network.hidden_layers,
            ).to(device)
        elif cfg.network.name == "hrm":
            network = HRM_RL(
                env.observation_space, env.action_space, hrm_config=cfg.network
            ).to(device)

    elif cfg.agent.name == "dqn":
        if cfg.network.name == "mlp":
            network = GenericMLP(
                input_dim=env.observation_space.shape[0],
                output_dim=env.action_space.n,
                hidden_layers=cfg.network.hidden_layers,
            ).to(device)
        elif cfg.network.name == "hrm":
            network = HRM_RL(
                env.observation_space, env.action_space, hrm_config=cfg.network
            ).to(device)

    elif cfg.agent.name == "vpg" or cfg.agent.name == "reinforce":
        if cfg.network.name == "mlp":
            # For REINFORCE, the critic part of the network will be unused.
            network = ActorCriticMLP(
                input_dim=env.observation_space.shape[0],
                action_dim=env.action_space.n,
                hidden_layers_actor=cfg.network.hidden_layers,
                hidden_layers_critic=cfg.network.hidden_layers,
            ).to(device)
        elif cfg.network.name == "hrm":
            network = HRM_RL(
                env.observation_space, env.action_space, hrm_config=cfg.network
            ).to(device)

    if network is None:
        raise ValueError(
            "Unsupported agent-network combination: "
            f"{cfg.agent.name}-{cfg.network.name}"
        )

    # --- Agent Setup ---
    agent_class = {
        "ppo": PPOAgent,
        "dqn": DQNAgent,
        "vpg": VPGAgent,
        "reinforce": REINFORCEAgent,
    }[cfg.agent.name]

    agent_config = {
        "obs_space": env.observation_space,
        "action_space": env.action_space,
        "device": device,
        "network": network,
        "lr": cfg.agent.lr,
        "gamma": cfg.agent.gamma,
    }
    if cfg.agent.name == "ppo":
        agent_config.update(
            {
                "ppo_epochs": cfg.agent.ppo_epochs,
                "batch_size": cfg.agent.batch_size,
                "gae_lambda": cfg.agent.gae_lambda,
                "ppo_clip": cfg.agent.ppo_clip,
                "ent_coef": cfg.agent.ent_coef,
                "vf_coef": cfg.agent.vf_coef,
                "grad_clip": cfg.agent.grad_clip,
            }
        )
    elif cfg.agent.name == "dqn":
        agent_config.update(
            {
                "replay_buffer_size": cfg.agent.replay_buffer_size,
                "learning_starts": cfg.agent.learning_starts,
                "batch_size": cfg.agent.batch_size,
                "tau": cfg.agent.tau,
                "epsilon_start": cfg.agent.epsilon_start,
                "epsilon_end": cfg.agent.epsilon_end,
                "epsilon_decay": cfg.agent.epsilon_decay,
            }
        )

    elif cfg.agent.name == "vpg":
        agent_config.update(
            {
                "vf_coef": cfg.agent.vf_coef,
                "ent_coef": cfg.agent.ent_coef,
            }
        )

    agent = agent_class(**agent_config)

    # --- Training ---
    trainer = Trainer(cfg, agent, env)
    trainer.train()
    trainer.close()
    env.close()


if __name__ == "__main__":
    main()
