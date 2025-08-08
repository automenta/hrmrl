import os
import sys
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import gymnasium as gym

# Add root to path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from rl.agents.ppo import PPOAgent
from rl.agents.dqn import DQNAgent
from rl.agents.vpg import VPGAgent
from rl.agents.reinforce import REINFORCEAgent
from rl.environments.wrappers import DiscretizingWrapper
from gymnasium.wrappers import (
    GrayscaleObservation, ResizeObservation, FrameStackObservation as FrameStack, FlattenObservation
)
from rl.trainer import Trainer
from rl.networks.mlp import ActorCriticMLP
from rl.networks.generic_mlp import GenericMLP
from rl.agents.hrm_rl_model import HRM_RL
from rl.utils.seeding import set_seed

class ActorCriticWrapper(nn.Module):
    """A wrapper for separate actor and critic networks."""
    def __init__(self, actor_network: nn.Module, critic_network: nn.Module):
        super().__init__()
        self.actor = actor_network
        self.critic = critic_network
        self.stateful = getattr(self.actor, 'stateful', False)

    def forward(self, obs: torch.Tensor, hidden_state: tuple | None = None):
        logits, new_hidden_state = self.actor(obs, hidden_state) if self.stateful else (self.actor(obs), None)
        value = self.critic(obs).squeeze(-1)
        return ((logits, value), new_hidden_state) if self.stateful else (logits, value)

    def get_initial_carry(self, batch_size: int = 1):
        if self.stateful:
            return self.actor.get_initial_carry(batch_size)
        raise RuntimeError("Cannot get initial carry from a non-stateful network.")

def _build_single_network(cfg: DictConfig, obs_space, action_space, device: str, mode: str) -> nn.Module:
    """Builds a single network component."""
    net_name = cfg.name
    stateful = cfg.get("stateful", False)

    if net_name == "mlp":
        if mode == "actor_critic":
            return ActorCriticMLP(obs_space.shape[0], action_space.n, cfg.hidden_layers, cfg.hidden_layers).to(device)
        output_dim = action_space.n if mode == "actor_only" else 1
        return GenericMLP(obs_space.shape[0], output_dim, cfg.hidden_layers).to(device)

    elif net_name == "hrm":
        return HRM_RL(obs_space, action_space, hrm_config=cfg, mode=mode, stateful=stateful).to(device)

    raise ValueError(f"Unsupported network type: {net_name}")

def build_network_for_ppo(cfg: DictConfig, obs_space, action_space, device: str) -> nn.Module:
    """Builds a network for the PPO agent, supporting hybrid models."""
    if "actor" in cfg.network and "critic" in cfg.network:
        actor_net = _build_single_network(cfg.network.actor, obs_space, action_space, device, "actor_only")
        critic_net = _build_single_network(cfg.network.critic, obs_space, action_space, device, "critic_only")
        return ActorCriticWrapper(actor_net, critic_net).to(device)
    return _build_single_network(cfg.network, obs_space, action_space, device, "actor_critic")

@hydra.main(config_path="../../config/rl", config_name="config", version_base=None)
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    if "env" not in cfg:
        cfg.env = cfg._group_; del cfg["_group_"]
    print(OmegaConf.to_yaml(cfg))

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    is_hybrid = "actor" in cfg.network
    is_stateful = cfg.network.get("stateful", False) or (is_hybrid and cfg.network.actor.get("stateful", False))
    if (is_hybrid or is_stateful) and cfg.agent.name != 'ppo':
        raise ValueError(f"Stateful and hybrid networks are only supported for PPO, not {cfg.agent.name}.")

    env = gym.make(cfg.env.id, render_mode="rgb_array" if cfg.trainer.record_video else None)

    is_hrm_used = "hrm" in OmegaConf.to_yaml(cfg.network)
    if cfg.env.get("is_atari", False):
        if not is_hrm_used: raise ValueError("Atari environments require the 'hrm' network.")
        env = GrayscaleObservation(env)
        env = ResizeObservation(env, (cfg.env.wrapper_params.warp_frame.height, cfg.env.wrapper_params.warp_frame.width))
        env = FrameStack(env, cfg.env.wrapper_params.frame_stack.num_stack)
        env = FlattenObservation(env)

    env.action_space.seed(cfg.seed)
    if is_hrm_used and not cfg.env.get("is_atari", False):
        env = DiscretizingWrapper(env, n_bins=cfg.env.discretize.n_bins)

    # --- Network and Agent Setup ---
    agent_name = cfg.agent.name
    if agent_name == "ppo":
        network = build_network_for_ppo(cfg, env.observation_space, env.action_space, device)
    elif agent_name in ["vpg", "reinforce"]:
        network = _build_single_network(cfg.network, env.observation_space, env.action_space, device, "actor_critic")
    elif agent_name == "dqn":
        network = _build_single_network(cfg.network, env.observation_space, env.action_space, device, "actor_only")
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    agent_class = {"ppo": PPOAgent, "dqn": DQNAgent, "vpg": VPGAgent, "reinforce": REINFORCEAgent}[agent_name]
    agent_config = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_config.update({"obs_space": env.observation_space, "action_space": env.action_space, "device": device, "network": network})
    del agent_config["name"]
    agent = agent_class(**agent_config)

    trainer = Trainer(cfg, agent, env)
    trainer.train()
    trainer.close()
    env.close()

if __name__ == "__main__":
    main()
