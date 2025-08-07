import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse


def generate_plots(run_dir):
    """
    Generates plots from the log files of a single run.
    """
    results_dir = os.path.join(run_dir, "results")
    if not os.path.exists(results_dir):
        print(f"Results directory not found in {run_dir}")
        return

    ep_log_path = os.path.join(results_dir, "ep_log.csv")
    train_log_path = os.path.join(results_dir, "train_log.csv")

    if not os.path.exists(ep_log_path):
        print(f"ep_log.csv not found in {results_dir}")
        return

    # --- Plot Episode Metrics ---
    ep_df = pd.read_csv(ep_log_path)

    plt.figure(figsize=(12, 6))
    plt.plot(
        ep_df["global_step"], ep_df["episode_reward"], label="Episode Reward", alpha=0.5
    )
    plt.plot(
        ep_df["global_step"],
        ep_df["episode_reward"].rolling(window=20).mean(),
        label="Smoothed Episode Reward",
    )
    plt.xlabel("Global Step")
    plt.ylabel("Episode Reward")
    plt.title("Episode Reward over Time")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(run_dir, "episode_reward.png"))
    plt.close()

    # --- Plot Evaluation Metrics ---
    eval_df = ep_df.dropna(subset=["eval/mean_reward"])
    if not eval_df.empty:
        plt.figure(figsize=(12, 6))
        plt.plot(
            eval_df["global_step"],
            eval_df["eval/mean_reward"],
            label="Mean Eval Reward",
        )
        plt.fill_between(
            eval_df["global_step"],
            eval_df["eval/mean_reward"] - eval_df["eval/std_reward"],
            eval_df["eval/mean_reward"] + eval_df["eval/std_reward"],
            alpha=0.2,
        )
        plt.xlabel("Global Step")
        plt.ylabel("Mean Evaluation Reward")
        plt.title("Evaluation Reward over Time")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(run_dir, "evaluation_reward.png"))
        plt.close()

    # --- Plot Training Metrics ---
    if os.path.exists(train_log_path):
        train_df = pd.read_csv(train_log_path)
        train_metrics = [col for col in train_df.columns if col != "global_step"]

        for metric in train_metrics:
            plt.figure(figsize=(12, 6))
            plt.plot(train_df["global_step"], train_df[metric], label=metric)
            plt.xlabel("Global Step")
            plt.ylabel(metric)
            plt.title(f"{metric} over Time")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(run_dir, f"{metric.replace('/', '_')}.png"))
            plt.close()

    print(f"Plots generated in {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_dir", type=str, help="The directory of the experiment run."
    )
    args = parser.parse_args()
    generate_plots(args.run_dir)
