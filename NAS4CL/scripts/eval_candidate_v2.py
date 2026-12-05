"""Inherited evaluation of ONE v2 candidate (no training) — search worker."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from nas4cl.config import load_config
from nas4cl.data.cil_benchmark import CILBenchmark
from nas4cl.data.factory import build_datasets, class_order_for
from nas4cl.data.transforms import eval_transform, train_transform
from nas4cl.search.inherit import (
    apply_supernet_state,
    finetune_inherited,
    set_candidate_subconfig,
)
from nas4cl.search.snapshot import load_expert_keys, load_snapshot
from nas4cl.search.space_v2 import StepConfigV2
from nas4cl.search.step_runner import candidate_fitness, evaluate_step_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--finetune_epochs", type=int, default=-1,
        help="-1 = use the candidate's own ft_epochs (v2.1 default)",
    )
    parser.add_argument(
        "--step_dir", default="",
        help="override the snapshot/supernet directory (beam-search branches)",
    )
    parser.add_argument(
        "--head_only", action="store_true",
        help="v2.2 stage-1: 1-epoch head-only calibration instead of full ft "
             "(bank frozen; ranks architecture dims at ~1/3 the cost)",
    )
    args = parser.parse_args()

    start = time.time()
    run_dir = Path(args.run_dir)
    cfg = load_config(str(run_dir / "config.yaml"))
    candidate = StepConfigV2.from_dict(json.loads(args.candidate))
    device = torch.device("cuda")

    with open(run_dir / "split.json") as f:
        benchmark = CILBenchmark.from_json(json.load(f))
    datasets = build_datasets(cfg)
    step_dir = Path(args.step_dir) if args.step_dir else run_dir / "search" / f"step{args.step}"
    model, store = load_snapshot(cfg, step_dir / "snapshot.pth", device)
    model.head.mark_active(benchmark.classes_in_step(args.step))

    supernet = torch.load(step_dir / "supernet_lr0.pth", map_location="cpu")
    final_ep = max(supernet.keys())
    router = apply_supernet_state(model, supernet[final_ep], args.step, cfg, device)
    set_candidate_subconfig(model, router, candidate, device)
    # v2.1: warm-start finetune with the candidate's OWN procedure — the same
    # procedure the commit will run, so evaluation == deployment dynamics.
    # e=0 candidates finetune the head only (no elastic gradients flow).
    if args.head_only:
        finetune_inherited(
            cfg, model, benchmark, datasets["train"], args.step, candidate,
            1, device, store, bank_lr=0.0,
        )
    else:
        epochs = candidate.ft_epochs if args.finetune_epochs < 0 else args.finetune_epochs
        if epochs > 0:
            finetune_inherited(
                cfg, model, benchmark, datasets["train"], args.step, candidate,
                epochs, device, store,
            )

    proxy_loaders = [
        DataLoader(
            benchmark.step_subset(datasets["proxyval"], k),
            batch_size=cfg.data.eval_batch_size,
            shuffle=False,
            num_workers=max(2, cfg.data.workers // 2),
            pin_memory=True,
        )
        for k in range(args.step + 1)
    ]
    evaluation = evaluate_step_config(
        cfg, model, benchmark, proxy_loaders, args.step, candidate, device, store=store,
        pp4b_path=step_dir / "pp4b.pt", expert_keys=load_expert_keys(cfg, step_dir / "snapshot.pth"),
    )
    result = {
        "config": candidate.to_dict(),
        "proxy_seen_acc": evaluation["seen_acc"],
        "proxy_per_step_acc": evaluation["per_step_acc"],
        "route_acc": {str(k): v for k, v in evaluation["route_acc"].items()},
        "added_params": candidate.added_params(),
        "fitness": candidate_fitness(cfg, evaluation["seen_acc"], candidate),
        "seconds": round(time.time() - start, 1),
    }
    with open(args.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
