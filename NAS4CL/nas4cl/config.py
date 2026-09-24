"""Dataclass-based configuration with YAML loading and dot-notation CLI overrides.

Usage::

    cfg = load_config("configs/cil_molce_r8.yaml", ["optim.lr=0.05", "seed=1"])
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Sequence

import yaml


@dataclass
class DataConfig:
    root: str = "/dataset/ILSVRC2012"
    imagenet100_list: str = "data/imagenet100.txt"
    proxyval_per_class: int = 50
    batch_size: int = 256
    eval_batch_size: int = 512
    workers: int = 8
    strong_aug: bool = False  # RandAugment+ColorJitter+RandomErasing (base training)
    dataset: str = "imagenet100"  # {"imagenet100", "cifar100"}; cifar100 is used
    # only by the cold-start / equal-split protocol port
    cifar_root: str = "/dataset"  # must contain cifar-100-python/
    use_icarl_order: bool = True  # CIFAR: follow the iCaRL class order (FACIL/BiCyc)


@dataclass
class CILConfig:
    num_classes: int = 100
    num_base: int = 50
    num_inc: int = 5
    epochs_base: int = 100
    epochs_step: int = 20
    loss_mask: str = "new"  # {"new", "seen"}: class subset used in the masked CE
    max_steps: int = 0  # 0 = run all steps; smaller = truncate (smoke tests)
    freeze_old_prototypes: bool = False  # with loss_mask=seen: old head rows are
    # fixed negatives (calibrate new-vs-old without destroying old prototypes)
    feature_replay: bool = False  # Track B: Gaussian feature replay for the head
    replay_ratio: float = 1.0  # replayed features per real sample in a batch
    cov_shrinkage: float = 0.25  # covariance shrinkage toward the diagonal
    dual_view: bool = False  # train the head on BOTH the expert-path and the
    # bypass features of each real batch, so a class's prototype works in both
    # spaces (its eval path changes from expert to bypass once its step passes)
    sdc: bool = False  # Semantic Drift Compensation: when the backbone adapts,
    # shift stored class means by the locally-weighted drift measured on the
    # current step's data (no images needed) — keeps replay statistics fresh
    sdc_sigma_scale: float = 1.0
    replay_transform: str = "none"  # {"none", "tukey"}: density-estimation space
    # for class statistics (tukey: fit Gaussians on x^lambda, sample, invert)
    tukey_lambda: float = 0.5
    replay_space: str = "bypass"  # {"bypass", "deployed"}: feature space for class
    # statistics — "deployed" uses the step's expert-applied features so replay
    # matches what correctly-routed samples look like at eval time


@dataclass
class ModelConfig:
    arch: str = "resnet18"
    cifar_stem: bool = False  # 3x3/s1 stem without maxpool (32x32 inputs)
    strategy: str = "molce"  # {"molce", "finetune", "frozen_head"}
    base_ckpt: str = ""  # checkpoint from scripts/train_base.py; "" = train step 0 in-run
    bn_affine_trainable: bool = True  # D5(b): train BN gamma/beta on frozen backbone
    bb_adapt: str = "none"  # {"none","layer4","bn"}: controlled backbone adaptation
    # during CIL steps (Track A) — pair with cil.sdc
    bb_lr: float = 1.0e-4


@dataclass
class MolceConfig:
    sites: str = "layer34"  # site preset name, see models/molce_net.py
    experts_per_step: int = 2
    fixed_pool: bool = False  # create the expert pool ONCE (at step 1) instead
    # of growing it every step — MoE-Adapters4CL's CIL setting (2 experts total)
    rank: int = 8
    top_k: int = 2
    alpha: float = 16.0
    freeze_top_use: int = 2  # experts frozen per step by usage (0 = disable)
    new_expert_bias: float = 0.0  # logit head start for a step's fresh experts,
    # relative to the current max bias; breaks the MoE cold start (0 = off)
    isolation: str = "none"  # {"none", "discriminator", "prototype", "head",
    # "soft_head", "newest_soft"}: Track C isolation; soft_head weights experts
    # by the head's step posterior; newest_soft applies experts ONLY for the
    # newest step (old classes take the frozen path, matching their stats)
    disc_hidden: int = 64  # step-autoencoder bottleneck width
    disc_epochs: int = 30  # step-autoencoder training epochs
    expert_lr: float = 1.0e-3
    router_lr: float = 1.0e-2
    head_lr: float = 1.0e-2
    bn_lr: float = 1.0e-3
    # ---- FeCAM step router + late fusion (default off) ----
    step_router: str = "head"  # {"head", "fecam", "pp4b", "stick"}: v2 evaluation router (search + commit)
    stick_tau: float = 0.3  # stick: softmax temperature of the key scores (q_s and the bypass prior)
    stick_beta: float = 0.5  # stick: weight of the bypass-key step log-posterior
    stick_mix_T: float = 0.0  # >0: PP2 mixture — p(s) = softmax(stick score / T) weights every expert's
    # within-step posterior (instead of hard routing); fused with w * log_softmax(bypass keys / stick_tau)
    fecam_a1: float = 8.0  # FeCAM diagonal shrinkage (selected on proxyval)
    fecam_a2: float = 2.0  # FeCAM off-diagonal shrinkage
    fuse_weight: float = 0.0  # >0: classify with log_softmax(head) + w*log_softmax(fecam/tau)
    fuse_tau: float = 1.0
    posterior_tau: float = 1.0  # FeCAM step-posterior temperature (B1 fix: 0.01); pp4b ignores it
    pp4b_epochs: int = 30  # PP4b classifier: epochs over fresh Gaussian samples
    pp4b_samples: int = 500  # PP4b classifier: samples per class per epoch
    restrict_to_step: bool = False  # hard routing: predict only among the routed step's classes
    # ---- component study (TAS-LoRA / ProbPrompt), all default off ----
    key_loss_weight: float = 0.0  # C: ProbPrompt Gaussian-key matching loss on expert-path features
    key_loss_tau: float = 0.05  # temperature of the key-matching softmax over -Mahalanobis
    rescore_topk: int = 0  # C at inference: re-score the top-k steps with expert-path features vs keys
    rescore_beta: float = 1.0  # weight of log p(step) from the bypass keys when re-scoring
    tl1_router: bool = True  # TL1 (TAS-LoRA config-conditioned router); False = uniform expert mixture
    tl2_group_bias: float = 0.0  # TL2 (TAS-LoRA group router init): beta on expert (rank group) of the config
    pp3_samples: int = 0  # PP3 (ProbPrompt): Gaussian LoCon up-proj, Ns samples aggregated by query similarity
    pp3_init_logsigma: float = -5.0  # initial log std of the up-proj distribution
    pp4a_weight: float = 0.0  # PP4a (ProbPrompt L_DR): KL to the previous iteration's up-proj distribution


@dataclass
class OptimConfig:
    opt: str = "sgd"
    lr: float = 0.1  # base lr (backbone group / non-molce strategies)
    momentum: float = 0.9
    weight_decay: float = 5.0e-4
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    amp: bool = True
    mixup_alpha: float = 0.0  # 0 = off; used for base training
    ssl_rot_weight: float = 0.0  # rotation-prediction auxiliary loss weight
    # during base training (Track B): preserves class-agnostic
    # features so unseen classes stay linearly separable


@dataclass
class SearchConfig:
    population: int = 12  # initial population (anchors + randoms)
    rounds: int = 2  # evolution rounds after the initial population
    children_per_round: int = 8  # mutations+crossovers per round
    parents: int = 4  # top-k kept as parents
    alpha_param_penalty: float = 0.005  # fitness points per 1e6 added params
    gpus: str = "0,1,2,3"  # GPUs for parallel candidate evaluation
    candidate_timeout_min: int = 40
    # ---- v2 (step supernet) ----
    bank_size: int = 4  # elastic experts per site
    max_rank: int = 8  # entangled max rank (prefix-sliced)
    supernet_epochs: int = 40
    ft_epochs: str = "5,10,20"  # candidate finetune-budget axis of the search
    # space; doubling it doubles the per-candidate training length
    snapshot_epochs: str = "40"  # v2.1: only the final state is inherited
    supernet_lrs: str = "0.01"  # v2.1: single warm-start supernet
    mask_keep_prob: float = 0.7  # per-site Bernoulli during supernet sampling
    v1_winners_path: str = ""  # metrics.jsonl of a v1 run; winners become anchors
    routings: str = "hard,soft,newest"  # routing axis of the v2 space ("hard" for step_router=stick)
    fixed_winners_path: str = ""  # metrics.jsonl: skip the search and commit these per-step winners
    # (architecture-fixed run for training-time component ablations)
    # ---- v2.2 (two-stage evaluation) ----
    two_stage: bool = False  # stage-1: head-only calibrated eval over the
    # architecture subspace; stage-2: top-k finalists x procedure grid, real ft
    stage2_top_k: int = 8
    beam_width: int = 1  # >=2 enables the beam orchestrator (lever C)


@dataclass
class SotaConfig:
    """External SoTA baselines: BiCyc (ICLR'26, exemplar-free)
    and IDER (ICLR'26, exemplar-use). Defaults follow each paper's released
    scripts; see the plan doc for the deviations our protocol requires."""

    # ---- BiCyc ----
    feat_dim: int = 64  # S: 1x1-conv bottleneck width (512 -> S)
    lambda_bi: float = 5.0
    lambda_cycle: float = 2.0  # repo script value (paper text says 1)
    lambda_pair: float = 0.05
    pair_preserve: bool = True
    ac_alpha: float = 1.0  # anti-collapse weight
    ac_beta: float = 1.0  # Cholesky clamp
    ac_beta_auto: bool = False  # calibrate beta to the base model's own feature
    # scale. The paper trains from scratch with this loss active, so scales
    # co-evolve; warm-starting from a converged base (per-dim std ~0.03) makes
    # the fixed beta=1 demand a ~30x inflation that invalidates stored
    # prototypes every step (measured: feature norm 0.23 -> 13.5).
    mlp_multiplier: int = 32  # D/A hidden = multiplier * S
    cov_shrink: float = 0.0  # shrinkage when storing class covariances
    cov_shrink_eval: float = 3.0  # extra shrinkage before inversion
    normalize_cov: bool = True  # --normalize: correlation matrices + L2 feats
    transport_samples: int = 10000  # N for Monte-Carlo Gaussian push-forward
    adapter_epochs: int = 10  # post-task adapter finetune (paper: nepochs//2)
    base_adapt_epochs: int = 10  # install bottleneck on our base checkpoint
    adaptation_strategy: str = "full"  # {"full","mean","none"} — reference flag;
    # "none" disables Gaussian transport (diagnostic / low-drift ablation)

    # ---- IDER ----
    ider_weighta: float = 0.5  # IDM on buffer data
    ider_weightb: float = 0.4  # IDM on current data
    ider_weightc: float = 0.5  # replay double-CE
    ider_base_adapt_epochs: int = 5  # install conditioning on our base ckpt


@dataclass
class Config:
    exp_name: str = "debug"
    seed: int = 0
    deterministic: bool = False
    results_root: str = "results"
    baseline_mem_size: int = 2000  # exemplar/feature budget for baselines (Q3)
    data: DataConfig = field(default_factory=DataConfig)
    cil: CILConfig = field(default_factory=CILConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    molce: MolceConfig = field(default_factory=MolceConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    sota: SotaConfig = field(default_factory=SotaConfig)


def _convert(value: str, target_type: type) -> Any:
    """Convert a CLI string to the type of the dataclass field it overrides."""
    if target_type is bool:
        assert value.lower() in ("true", "false", "1", "0"), f"bad bool: {value}"
        return value.lower() in ("true", "1")
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    return value


def _build_dataclass(cls: type, payload: Dict[str, Any]) -> Any:
    """Recursively instantiate dataclass ``cls`` from a nested dict."""
    kwargs: Dict[str, Any] = {}
    valid = {f.name: f for f in fields(cls)}
    for key, value in payload.items():
        assert key in valid, f"unknown config key '{key}' for {cls.__name__}"
        f = valid[key]
        if is_dataclass(f.type) or (isinstance(f.type, type) and is_dataclass(f.type)):
            kwargs[key] = _build_dataclass(f.type, value or {})
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _apply_override(cfg: Config, dotted_key: str, raw_value: str) -> None:
    """Apply one 'a.b.c=value' override in place, with type conversion."""
    parts = dotted_key.split(".")
    obj: Any = cfg
    for part in parts[:-1]:
        assert hasattr(obj, part), f"unknown config section '{part}' in '{dotted_key}'"
        obj = getattr(obj, part)
    leaf = parts[-1]
    assert hasattr(obj, leaf), f"unknown config key '{leaf}' in '{dotted_key}'"
    current = getattr(obj, leaf)
    setattr(obj, leaf, _convert(raw_value, type(current)))


def load_config(yaml_path: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
    """Load a Config from YAML (optional) and apply 'key=value' overrides."""
    payload: Dict[str, Any] = {}
    if yaml_path:
        with open(yaml_path) as f:
            payload = yaml.safe_load(f) or {}

    # Resolve nested dataclass fields by name (dataclass field.type may be a
    # string under `from __future__ import annotations`; we avoid that import).
    cfg = _build_dataclass(Config, payload)
    for override in overrides:
        assert "=" in override, f"override must look like key=value, got '{override}'"
        key, value = override.split("=", 1)
        _apply_override(cfg, key, value)
    return cfg
