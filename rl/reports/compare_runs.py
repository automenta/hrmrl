import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
import yaml
from omegaconf import OmegaConf


def get_run_name(run_dir):
    """
    Reads the hydra config from a run directory and creates a descriptive name.
    e.g., "ppo-hrm_stateful-CartPole-v1"
    """
    config_path = os.path.join(run_dir, ".hydra", "config.yaml")
    if not os.path.exists(config_path):
        return os.path.basename(run_dir)

    with open(config_path, "r") as f:
        cfg = OmegaConf.create(yaml.safe_load(f))

    agent = cfg.agent.name
    network_cfg = cfg.network

    net_name = ""
    if "actor" in network_cfg:
        actor = network_cfg.actor.name
        critic = network_cfg.critic.name
        net_name = f"{actor}_actor_{critic}_critic"
        if network_cfg.actor.get("stateful", False):
            net_name += "_stateful"
    else:
        net_name = network_cfg.name
        if network_cfg.get("stateful", False):
            net_name += "_stateful"

    env = cfg.env.id

    return f"{agent}-{net_name}-{env}"


def main():
    """
    Generates a comparison plot and markdown report for multiple RL experiment runs.
    """
    parser = argparse.ArgumentParser(description="Compare multiple RL experiment runs.")
    parser.add_argument(
        "run_dirs",
        nargs="+",
        help="List of experiment run directories to compare (supports glob patterns).",
    )
    parser.add_argument(
        "--output-dir", default="rl/reports", help="Directory to save the output files."
    )
    parser.add_argument(
        "--plot-name", default="comparison.png", help="Output plot filename."
    )
    parser.add_argument(
        "--report-name", default="comparison_report.md", help="Output report filename."
    )
    parser.add_argument(
        "--smoothing",
        type=int,
        default=20,
        help="Smoothing window for the reward curve.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    plot_path = os.path.join(args.output_dir, args.plot_name)
    report_path = os.path.join(args.output_dir, args.report_name)

    import glob

    expanded_dirs = []
    for d in args.run_dirs:
        # The trailing slash is important for glob to find directories.
        # Ensure the pattern ends with a directory separator.
        pattern = os.path.join(d, "")
        expanded_dirs.extend(glob.glob(pattern))

    if not expanded_dirs:
        print(
            f"Error: No valid run directories found matching patterns: {args.run_dirs}"
        )
        return

    plt.figure(figsize=(15, 8))
    all_results = []

    for run_dir in expanded_dirs:
        log_file = os.path.join(run_dir, "results", "ep_log.csv")
        if not os.path.exists(log_file):
            print(f"Warning: ep_log.csv not found in {run_dir}")
            continue

        try:
            df = pd.read_csv(log_file)
            run_name = get_run_name(run_dir)

            df["smoothed_reward"] = (
                df["episode_reward"]
                .rolling(window=args.smoothing, min_periods=1)
                .mean()
            )

            plt.plot(df["global_step"], df["smoothed_reward"], label=run_name)
            all_results.append({"name": run_name, "data": df})
        except Exception as e:
            print(f"Could not process run {run_dir}: {e}")

    plt.title("Comparison of RL Experiment Runs")
    plt.xlabel("Global Step")
    plt.ylabel(f"Episode Reward (Smoothed, window={args.smoothing})")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Comparison plot saved to {plot_path}")

    # Generate Markdown Report
    with open(report_path, "w") as f:
        f.write("# RL Experiment Comparison Report\n\n")
        f.write(
            f"This report compares the performance of several reinforcement learning setups.\n\n"
        )
        f.write(f"![Comparison Plot]({os.path.basename(args.plot_name)})\n\n")

        f.write("## Runs Compared\n\n")
        f.write("The following experimental runs are included in the comparison:\n\n")
        for result in sorted(all_results, key=lambda x: x["name"]):
            f.write(f"- `{result['name']}`\n")

        f.write("\n## Analysis\n\n")
        f.write(
            "*(This section should be filled in with a detailed analysis of the results after the experiments are complete.)*\n\n"
        )
        f.write(
            "Based on the learning curves, we can observe the following preliminary points:\n"
        )
        f.write(" - ...\n")
        f.write(" - ...\n\n")

        f.write("## Recommendations\n\n")
        f.write(
            "*(This section should be filled in with concrete recommendations for future work.)*\n\n"
        )
        f.write("Based on the analysis, the following next steps are recommended:\n")
        f.write(" - ...\n")
        f.write(" - ...\n\n")

    print(f"Markdown report saved to {report_path}")


if __name__ == "__main__":
    main()
