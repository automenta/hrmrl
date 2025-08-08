import csv
import os
from typing import Dict, Any
from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.writer = SummaryWriter(log_dir=self.output_dir)

    def log_metrics(self, metrics: Dict[str, Any], step: int):
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, step)

        # Also print to console
        metrics_str = ", ".join([f"{key}: {value:.4f}" for key, value in metrics.items()])
        print(f"Step {step}: {metrics_str}")

    def close(self):
        self.writer.close()
