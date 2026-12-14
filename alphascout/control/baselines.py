"""Phase 2 strategies behind the Phase 1 `strategy.run(env, context)` interface.

Libraries are imported inside each class, so the package works without the optional
`bench` dependencies.

`context["positions"]` is an (n_configs, n_axes) integer array: each config's
position on every ordered axis, in the order of `context["hashes"]`.
"""
from __future__ import annotations

import logging
import tempfile

import numpy as np

REPEATS_BEFORE_FALLBACK = 20


class AskTell:
    """Drives an ask/tell optimiser over the finite grid.

    A repeated suggestion costs no experiment: its known value is told back. After
    REPEATS_BEFORE_FALLBACK repeats in a row, a random unseen config is evaluated.
    """

    name: str

    def start(self, sizes: list[int], seed: int) -> None:
        raise NotImplementedError

    def ask(self) -> tuple[tuple[int, ...], object]:
        raise NotImplementedError

    def tell(self, token: object, point: tuple[int, ...], value: float) -> None:
        raise NotImplementedError

    def run(self, env, context) -> None:
        positions, hashes = context["positions"], context["hashes"]
        lookup = {tuple(int(v) for v in row): h for row, h in zip(positions, hashes)}
        point_of = {h: p for p, h in lookup.items()}
        self.start([int(n) for n in positions.max(axis=0) + 1], context["seed"])
        seen: dict[str, float] = {}
        self.fallbacks = 0
        repeats = 0
        while not env.is_done() and len(seen) < len(hashes):
            point, token = self.ask()
            chash = lookup[point]
            if chash in seen:
                self.tell(token, point, seen[chash])
                repeats += 1
                if repeats < REPEATS_BEFORE_FALLBACK:
                    continue
                unseen = [h for h in hashes if h not in seen]
                chash = unseen[np.random.randint(len(unseen))]
                point, token = point_of[chash], None
                self.fallbacks += 1
            repeats = 0
            seen[chash] = env.evaluate(chash)
            self.tell(token, point, seen[chash])


class TPE(AskTell):
    name = "TPE"

    def start(self, sizes, seed):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
        self.optuna = optuna
        self.space = {f"a{i}": optuna.distributions.IntDistribution(0, n - 1)
                      for i, n in enumerate(sizes)}
        self.study = optuna.create_study(direction="maximize",
                                         sampler=optuna.samplers.TPESampler(seed=seed))

    def ask(self):
        trial = self.study.ask(self.space)
        return tuple(trial.params[k] for k in self.space), trial

    def tell(self, token, point, value):
        if token is None:
            self.study.add_trial(self.optuna.trial.create_trial(
                params=dict(zip(self.space, point)), distributions=self.space, value=value))
        else:
            self.study.tell(token, value)


class SMAC(AskTell):
    name = "SMAC"

    def start(self, sizes, seed):
        from ConfigSpace import Configuration, ConfigurationSpace, Integer
        from smac import HyperparameterOptimizationFacade, Scenario
        from smac.runhistory.dataclasses import TrialInfo, TrialValue

        logging.disable(logging.WARNING)
        self.Configuration, self.TrialInfo, self.TrialValue = Configuration, TrialInfo, TrialValue
        self.keys = [f"a{i}" for i in range(len(sizes))]
        self.cs = ConfigurationSpace(seed=seed)
        self.cs.add([Integer(k, (0, n - 1)) for k, n in zip(self.keys, sizes)])
        self.tmp = tempfile.TemporaryDirectory()
        scenario = Scenario(self.cs, deterministic=True, n_trials=100, seed=seed,
                            output_directory=self.tmp.name)
        self.smac = HyperparameterOptimizationFacade(
            scenario, lambda config, seed=0: 0.0, overwrite=True, logging_level=False)

    def ask(self):
        info = self.smac.ask()
        return tuple(int(info.config[k]) for k in self.keys), info

    def tell(self, token, point, value):
        if token is None:
            config = self.Configuration(self.cs, values=dict(zip(self.keys, point)))
            token = self.TrialInfo(config=config, seed=0)
        self.smac.tell(token, self.TrialValue(cost=-value))


class BoTorchEI:
    """GP with learned noise; noisy EI (NEI-BO) or plain EI on the best value (EI-BO)."""

    def __init__(self, noisy: bool):
        self.noisy = noisy
        self.name = "NEI-BO" if noisy else "EI-BO"

    def run(self, env, context) -> None:
        import torch
        from botorch.acquisition.logei import (
            qLogExpectedImprovement,
            qLogNoisyExpectedImprovement,
        )
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.sampling.normal import SobolQMCNormalSampler
        from gpytorch.mlls import ExactMarginalLogLikelihood

        hashes = context["hashes"]
        raw = np.array([context["config_features"][h] for h in hashes], dtype=float)
        raw = raw[:, raw.std(axis=0) > 0]
        x = torch.from_numpy((raw - raw.min(axis=0)) / np.ptp(raw, axis=0))
        index = {h: i for i, h in enumerate(hashes)}
        order = np.random.permutation(len(hashes))
        for i in order[:2]:
            if not env.is_done():
                env.evaluate(hashes[i])

        while not env.is_done():
            seen = [index[h] for h, _ in env.history]
            unseen = np.setdiff1d(order, seen)
            if not len(unseen):
                break
            y = torch.tensor([v for _, v in env.history], dtype=torch.double).unsqueeze(-1)
            model = SingleTaskGP(x[seen], y, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            sampler = SobolQMCNormalSampler(torch.Size([256]), seed=len(seen))
            if self.noisy:
                acq = qLogNoisyExpectedImprovement(model, x[seen], sampler=sampler,
                                                   prune_baseline=True)
            else:
                acq = qLogExpectedImprovement(model, best_f=y.max(), sampler=sampler)
            with torch.no_grad():
                scores = acq(x[unseen].unsqueeze(1))
            env.evaluate(hashes[unseen[int(scores.argmax())]])


STRATEGIES = {
    "TPE": TPE,
    "SMAC": SMAC,
    "NEI-BO": lambda: BoTorchEI(noisy=True),
    "EI-BO": lambda: BoTorchEI(noisy=False),
}
