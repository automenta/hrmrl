# RL Experiment Framework

**Note:** For a general overview of the reinforcement learning research platform and instructions on how to run experiments, please see the main [README.md](../README.md).

This directory contains a modular framework for running reinforcement learning experiments.

## Architecture

The framework is designed with a clear separation of concerns to facilitate research and development. The main components are:

- **`Trainer` (`rl/trainer.py`):** The core training loop. It orchestrates the interaction between the agent and the environment, and handles logging and checkpointing.
- **`Agents` (`rl/agents/`):** Implementations of different RL algorithms (e.g., PPO, DQN). All agents inherit from `BaseAgent` (`rl/agents/base/base_agent.py`) and follow a standard interface.
- **`Networks` (`rl/networks/`):** Neural network architectures used by the agents (e.g., `ActorCriticMLP`, `HRM_RL`).
- **`Environments` (`rl/environments/`):** Environment wrappers that modify the behavior of `gymnasium` environments (e.g., for discretizing continuous observation spaces).
- **`Experiment Script` (`rl/experiments/run_experiment.py`):** The main entry point for running experiments. It uses `hydra` for configuration.

## Adding a New Environment

To integrate a new environment, you can create a custom environment that inherits from `gymnasium.Env` or a custom wrapper that inherits from `gymnasium.Wrapper`.

For example, to wrap the puzzle environments, you could create a `PuzzleEnv` class that implements the `step`, `reset`, `observation_space`, and `action_space` methods, and then use it in the experiment script.
