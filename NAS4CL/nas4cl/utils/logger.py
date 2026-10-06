"""Experiment directory layout and structured logging.

Layout::

    <results_root>/<exp_name>/seed<seed>/
        config.yaml      # resolved config snapshot
        split.json       # resolved class order / step splits
        metrics.jsonl    # one JSON line per (step, event)
        log.txt          # human-readable log
        ckpt/            # checkpoints
"""

import dataclasses
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


class ExperimentDir:
    """Owns one experiment run directory and its logging conventions."""

    def __init__(self, results_root: str, exp_name: str, seed: int) -> None:
        self.path = Path(results_root) / exp_name / f"seed{seed}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.path / "ckpt"
        self.ckpt_dir.mkdir(exist_ok=True)
        self._metrics_path = self.path / "metrics.jsonl"
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(str(self.path))
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%m-%d %H:%M:%S")
        for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(self.path / "log.txt")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
        logger.propagate = False
        return logger

    def info(self, message: str) -> None:
        self.logger.info(message)

    def save_config(self, cfg: Any) -> None:
        """Snapshot a (dataclass) config as YAML."""
        payload = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)
        with open(self.path / "config.yaml", "w") as f:
            yaml.safe_dump(payload, f, sort_keys=False)

    def save_json(self, name: str, obj: Any) -> None:
        with open(self.path / name, "w") as f:
            json.dump(obj, f, indent=2)

    def append_metrics(self, record: Dict[str, Any]) -> None:
        """Append one JSON line to metrics.jsonl."""
        with open(self._metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def ckpt_path(self, name: str) -> Path:
        return self.ckpt_dir / name
