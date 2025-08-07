# RL Experiment Framework

This directory contains a modular framework for running reinforcement learning experiments.

## Architecture

The framework is designed with a clear separation of concerns to facilitate research and development. The main components are:

- **`Trainer` (`rl/trainer.py`):** The core training loop. It orchestrates the interaction between the agent and the environment, and handles logging and checkpointing.
- **`Agents` (`rl/agents/`):** Implementations of different RL algorithms (e.g., PPO, DQN). All agents inherit from `BaseAgent` (`rl/agents/base/base_agent.py`) and follow a standard interface.
- **`Networks` (`rl/networks/`):** Neural network architectures used by the agents (e.g., `ActorCriticMLP`).
- **`Environments` (`rl/environments/`):** Environment wrappers that modify the behavior of `gymnasium` environments.
- **`Experiment Script` (`rl/experiments/run_experiment.py`):** The main entry point for running experiments. It uses `hydra` for configuration.

## Adding a New Environment

To integrate a new environment, you can create a custom environment wrapper. A wrapper is a class that inherits from `gymnasium.Wrapper` and modifies the environment's behavior.

### Example: Discretizing a Continuous Environment

The `DiscretizingWrapper` (`rl/environments/wrappers.py`) is an example of an observation wrapper that discretizes a continuous observation space. This is useful for using networks like `HRM_RL` that expect discrete inputs with environments that have continuous states (e.g., CartPole).

To use this wrapper, you can modify the environment setup in `run_experiment.py`:

```python
from rl.environments.wrappers import DiscretizingWrapper

# in main()
env = gym.make(cfg.env.id)
if cfg.network.name == 'hrm':
    env = DiscretizingWrapper(env, n_bins=cfg.env.discretize.n_bins)
```

You can create your own wrappers by following this pattern. For example, to wrap the puzzle environments, you would create a `PuzzleEnv` class that inherits from `gymnasium.Env` and implements the `step`, `reset`, `observation_space`, and `action_space` methods.
