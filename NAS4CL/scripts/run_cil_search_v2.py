"""Phase-3 v2 orchestrator: step supernet (TAS-LoRA port) + evolutionary search.

Per incremental step:
    1) snapshot the committed state
    2) train TWO lr-branch supernets in parallel subprocesses (elastic banks,
       config-conditioned router, snapshots at {10,20,40} epochs)
    3) evolutionary search over (e, r, site-mask, routing, snapshot, lr-branch)
       — candidates are INHERITED evaluations (no training, ~30 s each)
    4) commit the winner: bake the config-router mixture into sliced static
       experts, adopt the snapshot's head, update statistics, evaluate val

Usage:
    python scripts/run_cil_search_v2.py --config configs/cil_search_v2.yaml [k=v ...]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import torch
from torch.utils.data import DataLoader

from nas4cl.config import Config, load_config
from nas4cl.data.cil_benchmark import CILBenchmark
from nas4cl.data.factory import build_datasets, class_order_for
from nas4cl.data.transforms import eval_transform, train_transform
from nas4cl.engine.cil_loop import build_model
from nas4cl.engine.trainer import evaluate, extract_features
from nas4cl.metrics.matrix import AccuracyMatrix
from nas4cl.models.feature_stats import make_store
from nas4cl.search.dispatch import run_workers_parallel
from nas4cl.search.evolution import StepEvolutionSearcher
from nas4cl.search.inherit import (
    apply_supernet_state,
    finetune_inherited,
    set_candidate_subconfig,
)
from nas4cl.search.snapshot import save_snapshot
from nas4cl.search.space_v2 import (
    StepConfigV2,
    anchor_configs_v2,
    crossover_arch,
    crossover_v2,
    expand_procedures,
    mutate_arch,
    mutate_v2,
    random_config_arch,
    random_config_v2,
)
from nas4cl.search.step_runner import evaluate_step_config
from nas4cl.utils.logger import ExperimentDir
from nas4cl.utils.misc import load_checkpoint, save_checkpoint
from nas4cl.utils.seed import set_random_seeds


def _load_v1_winners(path: str) -> Dict[int, Dict]:
    winners: Dict[int, Dict] = {}
    if path and Path(path).is_file():
        for line in open(path):
            record = json.loads(line)
            if "winner" in record:
                winners[record["step"]] = record["winner"]
    return winners


def _train_supernet_branches(cfg: Config, exp: ExperimentDir, step: int) -> None:
    """v2.1: ONE shared supernet per step (warm-start initialization only)."""
    gpus = [g.strip() for g in cfg.search.gpus.split(",")]
    lrs = [float(x) for x in cfg.search.supernet_lrs.split(",")]
    assert len(lrs) == 1, "v2.1 uses a single warm-start supernet"
    step_dir = exp.path / "search" / f"step{step}"
    procs = []
    for branch, lr in enumerate(lrs):
        out = step_dir / f"supernet_lr{branch}.pth"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[branch % len(gpus)], PYTHONPATH=str(SRC_DIR))
        procs.append(
            (
                branch,
                subprocess.Popen(
                    [
                        sys.executable,
                        str(SRC_DIR / "scripts" / "train_supernet_branch.py"),
                        "--run_dir", str(exp.path),
                        "--step", str(step),
                        "--lr", str(lr),
                        "--out", str(out),
                    ],
                    env=env,
                    cwd=str(SRC_DIR),
                    stdout=open(step_dir / f"supernet_lr{branch}.log", "w"),
                    stderr=subprocess.STDOUT,
                ),
            )
        )
    for branch, proc in procs:
        code = proc.wait(timeout=cfg.search.candidate_timeout_min * 60 * 3)
        assert code == 0, f"supernet branch {branch} failed — see supernet_lr{branch}.log"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    cfg.model.base_ckpt = cfg.model.base_ckpt.format(seed=cfg.seed)
    assert cfg.model.strategy == "molce" and cfg.cil.feature_replay
    assert (
        int(cfg.search.snapshot_epochs.split(",")[-1]) == cfg.search.supernet_epochs
    ), "last snapshot must be the final supernet epoch"

    from nas4cl.search.space_v2 import set_ft_epochs

    set_ft_epochs(cfg.search.ft_epochs.split(","))
    from nas4cl.search.space_v2 import set_routings

    set_routings(cfg.search.routings.split(","))

    set_random_seeds(cfg.seed, cfg.deterministic)
    device = torch.device("cuda")
    exp = ExperimentDir(cfg.results_root, cfg.exp_name, cfg.seed)
    exp.save_config(cfg)

    datasets = build_datasets(cfg)
    benchmark = CILBenchmark(
        num_classes=cfg.cil.num_classes,
        num_base=cfg.cil.num_base,
        num_inc=cfg.cil.num_inc,
        seed=cfg.seed,
        class_order=class_order_for(cfg),
    )
    exp.save_json("split.json", benchmark.to_json())

    model = build_model(cfg, device)
    base_state = load_checkpoint(cfg.model.base_ckpt)
    assert sorted(base_state["classes"]) == sorted(benchmark.classes_in_step(0))
    store = make_store(cfg, device)
    v1_winners = _load_v1_winners(cfg.search.v1_winners_path)
    fixed_winners = _load_v1_winners(cfg.search.fixed_winners_path)
    if cfg.search.fixed_winners_path:
        assert fixed_winners, f"no winners in {cfg.search.fixed_winners_path}"

    val_loaders = [
        DataLoader(
            benchmark.step_subset(datasets["val"], t),
            batch_size=cfg.data.eval_batch_size,
            shuffle=False,
            num_workers=cfg.data.workers,
            pin_memory=True,
        )
        for t in range(benchmark.num_steps)
    ]
    matrix = AccuracyMatrix(benchmark.num_steps)

    def _update_store(step: int) -> None:
        loader = DataLoader(
            benchmark.step_subset(datasets["train_eval"], step),
            batch_size=cfg.data.eval_batch_size,
            shuffle=False,
            num_workers=cfg.data.workers,
            pin_memory=True,
        )
        features, labels = extract_features(model, loader, device, amp=cfg.optim.amp)
        for c in benchmark.classes_in_step(step):
            store.update(c, features[labels == c])

    expert_keys = None
    if cfg.molce.step_router == "stick":
        from nas4cl.models.step_discriminator import ExpertKeyStore

        expert_keys = ExpertKeyStore(cfg.cil.num_classes, 512, cfg.cil.cov_shrinkage, cfg.cil.replay_transform,
                                     cfg.cil.tukey_lambda)

    def _update_expert_keys(step: int, spaces) -> None:
        """Gaussians of step-``step`` classes in each listed expert space (experts of that step switched on)."""
        loader = DataLoader(benchmark.step_subset(datasets["train_eval"], step), batch_size=cfg.data.eval_batch_size,
                            shuffle=False, num_workers=cfg.data.workers, pin_memory=True)
        model.eval()
        for s in spaces:
            feats, labels = [], []
            with torch.no_grad():
                for images, targets in loader:
                    images = images.to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=cfg.optim.amp):
                        f = model.features(images, allowed_steps=torch.full((images.size(0),), s, device=device,
                                                                             dtype=torch.long))
                    feats.append(f.float())
                    labels.append(targets.to(device))
            feats, labels = torch.cat(feats), torch.cat(labels)
            for c in benchmark.classes_in_step(step):
                expert_keys.update(s, c, feats[labels == c])

    model.head.mark_active(benchmark.classes_in_step(0))
    _update_store(0)
    acc, num = evaluate(model, val_loaders[0], device, amp=cfg.optim.amp)
    matrix.record(0, 0, acc, num)
    exp.append_metrics(matrix.step_record(0))
    exp.info(f"[step 0] seen_acc {acc:.4f}")

    last_step = benchmark.num_steps - 1
    if cfg.cil.max_steps > 0:
        last_step = min(last_step, cfg.cil.max_steps)
    gpus = [g.strip() for g in cfg.search.gpus.split(",")]

    for step in range(1, last_step + 1):
        step_dir = exp.path / "search" / f"step{step}"
        model.head.mark_active(benchmark.classes_in_step(step))
        if cfg.molce.step_router in ("fecam", "pp4b", "stick"):
            # The FeCAM router needs this step's class statistics during search.
            # They are bypass-space (frozen backbone) features, identical before
            # and after the commit, and replay only samples classes < step.
            _update_store(step)
        if cfg.molce.step_router == "pp4b":
            from nas4cl.search.step_runner import pp4b_router

            step_dir.mkdir(parents=True, exist_ok=True)
            pp4b_router(cfg, store, benchmark, step, step_dir / "pp4b.pt")  # train once, workers load
        if expert_keys is not None:
            _update_expert_keys(step, range(1, step))  # frozen older experts see this step's classes
        save_snapshot(step_dir / "snapshot.pth", model, store, expert_keys)

        t0 = time.time()
        _train_supernet_branches(cfg, exp, step)
        exp.info(f"[step {step}] supernet branches trained in {(time.time() - t0) / 60:.1f} min")

        def _dispatch(configs, extra_args=(), tag=""):
            return run_workers_parallel(
                SRC_DIR / "scripts" / "eval_candidate_v2.py",
                ["--run_dir", str(exp.path), "--step", str(step), *extra_args],
                configs,
                lambda c: json.dumps(c.to_dict()),
                step_dir if not tag else step_dir / tag,
                gpus,
                cfg.search.candidate_timeout_min * 60,
                exp.info,
            )

        if cfg.search.two_stage:
            ops = (random_config_arch, mutate_arch, crossover_arch)
        else:
            ops = (random_config_v2, mutate_v2, crossover_v2)
        searcher = StepEvolutionSearcher(
            population=cfg.search.population,
            rounds=cfg.search.rounds,
            children_per_round=cfg.search.children_per_round,
            parents=cfg.search.parents,
            seed=cfg.seed * 100 + step,
            anchors=anchor_configs_v2(v1_winners.get(step)),
            ops=ops,
        )
        t1 = time.time()
        if fixed_winners:
            winner = StepConfigV2.from_dict(fixed_winners[step])
            winner_result = {"fitness": float("nan"), "proxy_seen_acc": float("nan")}
        else:
            stage1_args = ["--head_only"] if cfg.search.two_stage else []
            winner, winner_result = searcher.search(
                lambda configs: _dispatch(configs, stage1_args)
            )

        if cfg.search.two_stage and not fixed_winners:
            # Stage 2: top-k finalist architectures x procedure grid, real ft.
            ranked = sorted(searcher.history, key=lambda it: it[1]["fitness"], reverse=True)
            finalists, seen_arch = [], set()
            for config, _ in ranked:
                arch_key = (config.num_experts, config.rank, config.mask, config.routing)
                if arch_key not in seen_arch:
                    seen_arch.add(arch_key)
                    finalists.append(config)
                if len(finalists) >= cfg.search.stage2_top_k:
                    break
            stage2_configs = [c for f in finalists for c in expand_procedures(f)]
            stage2_results = _dispatch(stage2_configs, tag="stage2")
            winner_index = max(
                range(len(stage2_configs)),
                key=lambda i: (
                    stage2_results[i]["fitness"],
                    -stage2_configs[i].added_params(),
                ),
            )
            winner = stage2_configs[winner_index]
            winner_result = stage2_results[winner_index]
            exp.info(
                f"[step {step}] stage2: {len(stage2_configs)} ft evals over "
                f"{len(finalists)} finalist architectures"
            )

        exp.info(
            f"[step {step}] search done: {len(searcher.history)} stage1 + "
            f"{len(stage2_configs) if cfg.search.two_stage else 0} stage2 candidates in "
            f"{(time.time() - t1) / 60:.1f} min; winner {winner.to_dict()} "
            f"(fitness {winner_result['fitness']:.4f}, proxy {winner_result['proxy_seen_acc']:.4f})"
        )

        # ---- commit: EXACTLY the evaluation procedure (warm + finetune),
        # then bake the winner into static experts ---------------------------
        supernet = torch.load(step_dir / "supernet_lr0.pth", map_location="cpu")
        final_ep = max(supernet.keys())
        router = apply_supernet_state(model, supernet[final_ep], step, cfg, device)
        weights = set_candidate_subconfig(model, router, winner, device)
        if winner.ft_epochs > 0:
            finetune_inherited(
                cfg, model, benchmark, datasets["train"], step, winner,
                winner.ft_epochs, device, store,
            )
        model.materialize_winner(
            winner.num_experts, winner.rank, list(winner.mask), weights.cpu(), step
        )
        _update_store(step)
        if expert_keys is not None:
            _update_expert_keys(step, [step])  # the new expert's own space (used from step+1 on)

        evaluation = evaluate_step_config(cfg, model, benchmark, val_loaders, step, winner, device, store=store,
                                          pp4b_path=step_dir / "pp4b.pt", expert_keys=expert_keys)
        for k, (acc, num) in enumerate(zip(evaluation["per_step_acc"], evaluation["counts"])):
            matrix.record(step, k, acc, num)
        record = matrix.step_record(step)
        record["winner"] = winner.to_dict()
        record["winner_fitness"] = winner_result["fitness"]
        record["num_candidates"] = len(searcher.history)
        record["extra_params"] = model.extra_parameter_count()
        exp.append_metrics(record)
        exp.info(
            f"[step {step}] seen_acc {record['seen_acc']:.4f} avg_inc_acc {record['avg_inc_acc']:.4f}"
        )
        save_checkpoint(
            exp.ckpt_path(f"step{step}.pth"),
            {
                "model": model.state_dict(),
                "pool": model.pool_structure(),
                "store": store.state_dict(),
                "expert_keys": expert_keys.state_dict() if expert_keys is not None else None,
                "winner": winner.to_dict(),
                "split": benchmark.to_json(),
            },
        )

    summary = {
        "final": True,
        "avg_inc_acc": matrix.avg_inc_acc(last_step),
        "last_seen_acc": matrix.seen_acc(last_step),
        "steps_completed": last_step,
    }
    exp.append_metrics(summary)
    exp.save_json("acc_matrix.json", matrix.to_json())
    exp.info(f"DONE avg_inc_acc={summary['avg_inc_acc']:.4f} last={summary['last_seen_acc']:.4f}")


if __name__ == "__main__":
    main()
