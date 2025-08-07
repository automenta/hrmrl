# Hierarchical Reasoning Model (HRM)

![](./assets/hrm.png)

This repository contains the official implementation of the Hierarchical Reasoning Model (HRM), a novel recurrent architecture inspired by the hierarchical and multi-timescale processing of the human brain. HRM is designed to solve complex, sequential reasoning tasks in a single forward pass, achieving significant computational depth while maintaining training stability and efficiency.

This project is organized into two primary research platforms to explore and optimize the HRM:
1.  **Puzzle Solving:** Applying HRM to complex reasoning puzzles such as the Abstraction and Reasoning Corpus (ARC), Sudoku, and mazes.
2.  **Reinforcement Learning:** Using HRM as a policy and value network within standard reinforcement learning agents.

These platforms allow for the systematic exploration of HRM's capabilities and facilitate research into its applications and potential as a general-purpose reasoning system.

## Quick Start Guide 🚀

This guide provides a streamlined path to setting up the environment and running a quick demo for each research track.

### 1. Prerequisites ⚙️

Ensure PyTorch and CUDA are installed. The repository requires CUDA extensions to be built.

```bash
# Install CUDA 12.6
CUDA_URL=https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_560.35.05_linux.run
wget -q --show-progress --progress=bar:force:noscroll -O cuda_installer.run $CUDA_URL
sudo sh cuda_installer.run --silent --toolkit --override
export CUDA_HOME=/usr/local/cuda-12.6

# Install PyTorch with CUDA 12.6
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
pip3 install torch torchvision torchaudio --index-url $PYTORCH_INDEX_URL

# Additional packages for building extensions
pip3 install packaging ninja wheel setuptools setuptools-scm
```

This project can be accelerated with `flash-attention`, which is an optional dependency.
To install it (for Ampere or earlier GPUs):
```bash
pip3 install flash-attn
```
For Hopper GPUs, see the [official flash-attention repository](https://github.com/Dao-AILab/flash-attention) for installation instructions.

### 2. Install Dependencies 🐍

```bash
pip install -r requirements.txt
```

### 3. Run a Demo 💻🗲

#### Puzzle Solving: Sudoku Demo
Train a master-level Sudoku AI on a modern laptop GPU. 🧩

```bash
# Download and build the Sudoku dataset
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k-aug-1000 --subsample-size 1000 --num-aug 1000

# Start training on a single GPU
OMP_NUM_THREADS=8 python puzzle_solving/pretrain.py data_path=data/sudoku-extreme-1k-aug-1000 epochs=20000 eval_interval=2000 global_batch_size=384 lr=7e-5 puzzle_emb_lr=7e-5 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```
*Runtime: ~10 hours on an RTX 4070 laptop GPU*

#### Reinforcement Learning: CartPole Demo
Train an agent to solve the classic CartPole-v1 environment using the PPO algorithm with an HRM-based network.

```bash
# Run the RL experiment
python rl/experiments/run_experiment.py agent=ppo network=hrm env=CartPole-v1
```
*Runtime: A few minutes on a modern CPU.*

---

## Research Platform 1: Puzzle Solving

This research track focuses on applying the HRM to complex reasoning puzzles.

### Dataset Preparation

First, initialize the submodules to access the dataset sources:
```bash
git submodule update --init --recursive
```

Then, build the desired datasets:
```bash
# ARC-1 (Official + ConceptARC, 960 examples)
python dataset/build_arc_dataset.py

# ARC-2 (Official, 1120 examples)
python dataset/build_arc_dataset.py --dataset-dirs dataset/raw-data/ARC-AGI-2/data --output-dir data/arc-2-aug-1000

# Sudoku-Extreme (1000 examples)
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k-aug-1000 --subsample-size 1000 --num-aug 1000

# Maze (1000 examples)
python dataset/build_maze_dataset.py
```

### Dataset Visualization
To explore the puzzles visually, open `puzzle_visualizer.html` in your browser and upload a dataset folder from `data/`.

### Launching Experiments (8-GPU Setup)

The following commands assume an 8-GPU setup.

**ARC-1:**
```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 puzzle_solving/pretrain.py
```
*Runtime: ~24 hours*

**ARC-2:**
```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 puzzle_solving/pretrain.py data_path=data/arc-2-aug-1000
```
*Runtime: ~24 hours (a good checkpoint is often available after 8 hours)*

**Sudoku Extreme (1k):**
```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 puzzle_solving/pretrain.py data_path=data/sudoku-extreme-1k-aug-1000 epochs=20000 eval_interval=2000 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```
*Runtime: ~10 minutes*

**Maze 30x30 Hard (1k):**
```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 puzzle_solving/pretrain.py data_path=data/maze-30x30-hard-1k epochs=20000 eval_interval=2000 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```
*Runtime: ~1 hour*

### Evaluation

To evaluate your trained models, run the evaluation script:
```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 puzzle_solving/evaluate.py checkpoint=<CHECKPOINT_PATH>
```
For ARC-AGI evaluation, use the `puzzle_solving/arc_eval.ipynb` notebook to finalize and inspect the results.

### Trained Checkpoints

- [ARC-AGI-2](https://huggingface.co/sapientinc/HRM-checkpoint-ARC-2)
- [Sudoku 9x9 Extreme (1000 examples)](https://huggingface.co/sapientinc/HRM-checkpoint-sudoku-extreme)
- [Maze 30x30 Hard (1000 examples)](https://huggingface.co/sapientinc/HRM-checkpoint-maze-30x30-hard)

---

## Research Platform 2: Reinforcement Learning

This research track uses a modular framework to test the HRM as a policy and value network in standard RL agents. For more details on the framework architecture, see `rl/README.md`.

### Launching Experiments

The main entry point for RL experiments is `rl/experiments/run_experiment.py`. It uses `hydra` for configuration, allowing you to easily compose experiments from the command line.

**Configuration:**
- **Agent:** `agent={ppo, dqn, vpg, reinforce}`
- **Network:** `network={mlp, hrm}`
- **Environment:** `env={CartPole-v1, ...}` (any gymnasium environment)

**Example:**
Train a PPO agent with an HRM network on the `CartPole-v1` environment:
```bash
python rl/experiments/run_experiment.py agent=ppo network=hrm env=CartPole-v1
```

To use a standard MLP network instead of the HRM:
```bash
python rl/experiments/run_experiment.py agent=ppo network=mlp env=CartPole-v1
```

Experiment configurations are located in `config/rl`. You can create new configuration files to define different agents, networks, or environments.

### HRM in RL

When using `network=hrm`, the `HRM_RL` wrapper (`rl/agents/hrm_rl_model.py`) adapts the HRM for RL. It requires a discretized observation space. For continuous environments like CartPole, the `DiscretizingWrapper` is automatically applied.

---

## Citation 📜

```bibtex
@misc{wang2025hierarchicalreasoningmodel,
      title={Hierarchical Reasoning Model},
      author={Guan Wang and Jin Li and Yuhao Sun and Xing Chen and Changling Liu and Yue Wu and Meng Lu and Sen Song and Yasin Abbasi Yadkori},
      year={2025},
      eprint={2506.21734},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2506.21734},
}
```

## Development

This project uses `black` for code formatting and `flake8` for linting.

To format the code, run:
```bash
black .
```

To check for linting issues, run:
```bash
flake8 .
```