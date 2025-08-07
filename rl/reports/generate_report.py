import pandas as pd
import matplotlib.pyplot as plt
import os
import re
from collections import defaultdict

def parse_filename(filename):
    """Parses the experiment parameters from the CSV filename."""
    match = re.match(r"(\w+)_(\w+)_([\w-]+)_(\d+)\.csv", filename)
    if match:
        agent, network, env_id, timestamp = match.groups()
        return {'agent': agent, 'network': network, 'env_id': env_id}
    return None

def plot_learning_curves(results_dir='results', output_dir='rl/reports'):
    """
    Generates learning curve plots from the experiment results.
    """
    if not os.path.exists(results_dir):
        print(f"Results directory '{results_dir}' not found.")
        return

    csv_files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]

    # Group results by environment
    env_results = defaultdict(list)
    for f in csv_files:
        params = parse_filename(f)
        if params:
            df = pd.read_csv(os.path.join(results_dir, f))
            env_results[params['env_id']].append({'params': params, 'df': df})

    os.makedirs(output_dir, exist_ok=True)

    report_lines = ["# HRM RL Experiment Report\n\n"]

    for env_id, results in env_results.items():
        plt.figure(figsize=(12, 8))

        for result in sorted(results, key=lambda x: (x['params']['agent'], x['params']['network'])):
            params = result['params']
            df = result['df']

            label = f"{params['agent']}_{params['network']}"

            # Calculate rolling average of episode reward
            rolling_avg = df['episode_reward'].rolling(window=20, min_periods=1).mean()

            plt.plot(df['global_step'], rolling_avg, label=label)

        plt.title(f"Learning Curves for {env_id}")
        plt.xlabel("Global Timesteps")
        plt.ylabel("Smoothed Episode Reward (window=20)")
        plt.legend()
        plt.grid(True)

        plot_filename = f"learning_curve_{env_id}.png"
        plt.savefig(os.path.join(output_dir, plot_filename))
        plt.close()

        report_lines.append(f"## {env_id}\n\n")
        report_lines.append(f"![Learning Curve for {env_id}]({plot_filename})\n\n")

    # Write the markdown report
    with open(os.path.join(output_dir, 'report.md'), 'w') as f:
        f.writelines(report_lines)

    print(f"Report generated in '{output_dir}'")

if __name__ == '__main__':
    plot_learning_curves()
