import hydra
import torch
import gymnasium as gym
from omegaconf import DictConfig, OmegaConf

from rl.utils.logger import Logger
from rl.utils.seeding import set_seed
from rl.environments.wrappers import DiscretizingWrapper
from gymnasium.wrappers import (
    GrayscaleObservation,
    ResizeObservation,
    FrameStackObservation as FrameStack,
    FlattenObservation,
)


@hydra.main(config_path="../../config/rl", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Environment Setup ---
    env = gym.make(
        cfg.env.id, render_mode="rgb_array" if cfg.trainer.record_video else None
    )

    is_hrm_used = "hrm" in OmegaConf.to_yaml(cfg.network)
    if cfg.env.get("is_atari", False):
        if not is_hrm_used:
            raise ValueError("Atari environments require the 'hrm' network.")
        env = GrayscaleObservation(env)
        env = ResizeObservation(
            env,
            (
                cfg.env.wrapper_params.warp_frame.height,
                cfg.env.wrapper_params.warp_frame.width,
            ),
        )
        env = FrameStack(env, cfg.env.wrapper_params.frame_stack.num_stack)
        env = FlattenObservation(env)

    env.action_space.seed(cfg.seed)
    if is_hrm_used and not cfg.env.get("is_atari", False):
        env = DiscretizingWrapper(env, n_bins=cfg.env.discretize.n_bins)

    # --- Agent and Network Setup ---
    network = hydra.utils.instantiate(
        cfg.network,
        obs_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )
    agent = hydra.utils.instantiate(
        cfg.agent,
        obs_space=env.observation_space,
        action_space=env.action_space,
        network=network,
        device=device,
    )

    # --- Trainer Setup ---
    logger = Logger(output_dir=".")
    trainer = hydra.utils.instantiate(
        cfg.trainer, agent=agent, env=env, logger=logger, _convert_="partial"
    )

    # --- Training ---
    trainer.train()

    # --- Evaluation ---
    # The evaluation loop can be added here.
    # For now, we will just close the environment.
    trainer.close()
    logger.close()


if __name__ == "__main__":
    main()
