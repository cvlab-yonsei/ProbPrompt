"""Generic parallel subprocess dispatcher for search workers (one per GPU)."""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Sequence

SRC_DIR = Path(__file__).resolve().parents[2]


def run_workers_parallel(
    script: Path,
    common_args: List[str],
    candidates: Sequence,
    serialize: Callable[[object], str],
    out_dir: Path,
    gpus: Sequence[str],
    timeout_s: int,
    log_fn: Callable[[str], None],
) -> List[Dict]:
    """Run ``script`` once per candidate (--candidate <json> --out <file>),
    scheduling at most one process per GPU.  Failures/timeouts yield a
    fitness=-1 record instead of aborting the search."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = list(enumerate(candidates))
    running: Dict[str, tuple] = {}
    results: List[Dict] = [None] * len(candidates)  # type: ignore[list-item]

    def _failed(candidate, reason: str) -> Dict:
        return {
            "config": candidate.to_dict(),
            "fitness": -1.0,
            "proxy_seen_acc": 0.0,
            "failed": reason,
        }

    while pending or running:
        for gpu in gpus:
            if gpu in running or not pending:
                continue
            index, candidate = pending.pop(0)
            out_path = out_dir / f"cand_{uuid.uuid4().hex[:8]}.json"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(SRC_DIR))
            proc = subprocess.Popen(
                [sys.executable, str(script), *common_args,
                 "--candidate", serialize(candidate), "--out", str(out_path)],
                env=env,
                cwd=str(SRC_DIR),
                stdout=open(out_path.with_suffix(".log"), "w"),
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (index, candidate, proc, out_path, time.time())

        time.sleep(5)
        for gpu, (index, candidate, proc, out_path, started) in list(running.items()):
            if proc.poll() is not None:
                if proc.returncode == 0 and out_path.exists():
                    with open(out_path) as f:
                        results[index] = json.load(f)
                else:
                    results[index] = _failed(candidate, f"exit {proc.returncode}")
                    log_fn(f"worker FAILED ({candidate.to_dict()}) — {out_path.with_suffix('.log')}")
                del running[gpu]
            elif time.time() - started > timeout_s:
                proc.kill()
                results[index] = _failed(candidate, "timeout")
                log_fn(f"worker TIMEOUT ({candidate.to_dict()})")
                del running[gpu]

    with open(out_dir / "candidates.jsonl", "a") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")
    return results
