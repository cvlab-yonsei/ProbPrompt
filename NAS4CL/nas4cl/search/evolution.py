"""Per-step evolutionary search over StepConfig space (v1: no supernet).

Pure search logic; candidate evaluation is delegated to a callable so the
orchestrator can run candidates in parallel subprocesses.
"""

import random
from typing import Callable, Dict, List, Tuple

from nas4cl.search.space import StepConfig, anchor_configs, crossover, mutate, random_config

EvaluateFn = Callable[[List[StepConfig]], List[Dict]]
# evaluate_fn(configs) -> per-config dict with at least {"fitness", "proxy_seen_acc"}


class StepEvolutionSearcher:
    def __init__(
        self,
        population: int,
        rounds: int,
        children_per_round: int,
        parents: int,
        seed: int,
        anchors: List = None,
        ops: Tuple[Callable, Callable, Callable] = None,
    ) -> None:
        """``anchors``/``ops`` = (random_fn, mutate_fn, crossover_fn) override
        the default v1 space, letting the same searcher drive v2's space."""
        assert parents >= 2 and population >= parents
        self.population = population
        self.rounds = rounds
        self.children_per_round = children_per_round
        self.parents = parents
        self.rng = random.Random(seed)
        self.history: List[Tuple[StepConfig, Dict]] = []
        self._seen: set = set()
        self.anchors = anchor_configs() if anchors is None else anchors
        self.random_fn, self.mutate_fn, self.crossover_fn = (
            (random_config, mutate, crossover) if ops is None else ops
        )

    def _dedup(self, configs: List[StepConfig]) -> List[StepConfig]:
        import json

        fresh = []
        for c in configs:
            key = json.dumps(c.to_dict(), sort_keys=True)  # hashable for any space
            if key not in self._seen:
                self._seen.add(key)
                fresh.append(c)
        return fresh

    def _initial_population(self) -> List[StepConfig]:
        configs = self._dedup(list(self.anchors))
        attempts = 0
        while len(configs) < self.population and attempts < 500:
            configs += self._dedup([self.random_fn(self.rng)])
            attempts += 1
        return configs

    def _offspring(self) -> List[StepConfig]:
        ranked = sorted(self.history, key=lambda item: item[1]["fitness"], reverse=True)
        parent_configs = [c for c, _ in ranked[: self.parents]]
        children: List[StepConfig] = []
        attempts = 0
        while len(children) < self.children_per_round and attempts < 500:
            if self.rng.random() < 0.5:
                child = self.mutate_fn(self.rng.choice(parent_configs), self.rng)
            else:
                a, b = self.rng.sample(parent_configs, 2)
                child = self.crossover_fn(a, b, self.rng)
            children += self._dedup([child])
            attempts += 1
        return children

    def search(self, evaluate_fn: EvaluateFn) -> Tuple[StepConfig, Dict]:
        """Run the full search; returns (best config, its result record)."""
        batch = self._initial_population()
        for round_index in range(self.rounds + 1):
            if not batch:
                break
            results = evaluate_fn(batch)
            assert len(results) == len(batch)
            self.history += list(zip(batch, results))
            if round_index < self.rounds:
                batch = self._offspring()
        best_config, best_result = max(
            self.history,
            key=lambda item: (item[1]["fitness"], -item[0].added_params()),
        )
        return best_config, best_result
