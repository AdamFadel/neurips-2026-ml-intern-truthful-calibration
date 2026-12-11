"""Reproduce the within-model column of Table 1 (arXiv:2510.06388v2, p22).

This script does not train and does not download. It evaluates checkpoints you
already have, using the approved metric implementation, and refuses to produce
a number when a protocol decision is unresolved.

Usage
-----
    python experiments/reproduce_table1.py --logits-dir data/checkpoints \
        --out results/ --aggregation pooled

Without --logits-dir it exits 3 and says why: there are no original artifacts
(Stage 4, class D), so a number can only come from a re-training that has not
been run.

`--self-check` runs the whole pipeline on synthetic checkpoints to verify the
plumbing. Its manifest is stamped `synthetic: true` and `mode: self-check`, and
the CLI prints a warning, so such a run can never be cited as a reproduction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import calibration, data, evaluation, protocol, reporting  # noqa: E402

EXIT_OK = 0
EXIT_PROTOCOL = 2
EXIT_MISSING_ARTIFACTS = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate Table 1 (within-model) from existing checkpoints.",
        epilog="E13 is unresolved: no confidence interval is produced.",
    )
    p.add_argument("--logits-dir", type=Path, default=None,
                   help="directory of '<trace>__epoch<N>.npz' checkpoints")
    p.add_argument("--out", type=Path, default=Path("results/table1"),
                   help="output directory for metrics.csv, correlations.csv, manifest.json")
    p.add_argument("--aggregation", choices=("pooled", "per_trace_mean"), required=True,
                   help="E11: the paper does not state which it used; choose one")
    p.add_argument("--warmup", default="none",
                   help="'none' (assumption, recorded) or 'drop_first:<n>'")
    p.add_argument("--tie-policy", default="seeded_uniform",
                   choices=("seeded_uniform", "stable_index"),
                   help="E4: tie order for quantile bins")
    p.add_argument("--seed", type=int, default=0, help="seed for tie-breaking")
    p.add_argument("--expect-classes", type=int, default=protocol.PAPER["n_classes"])
    p.add_argument("--expect-val", type=int, default=protocol.PAPER["n_val"])
    p.add_argument("--expect-test", type=int, default=protocol.PAPER["n_test"])
    p.add_argument("--self-check", action="store_true",
                   help="run on synthetic checkpoints; NOT a reproduction")
    p.add_argument("--quiet", action="store_true")
    return p


def _warmup_from_spec(spec: str):
    if spec == "none":
        return protocol.warmup_none()
    if spec.startswith("drop_first:"):
        raw = spec.split(":", 1)[1]
        try:
            return protocol.warmup_drop_first(int(raw))
        except ValueError as exc:
            raise protocol.UnresolvedDecision(f"bad warm-up spec {spec!r}: {exc}") from exc
    raise protocol.UnresolvedDecision(
        f"bad warm-up spec {spec!r}; expected 'none' or 'drop_first:<n>'"
    )


def _synthetic_checkpoints(directory: Path, n_traces: int = 3, epochs: int = 4, k: int = 10,
                           n_val: int = 2000, n_test: int = 2000, seed: int = 0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for t in range(n_traces):
        val_y = rng.integers(0, k, n_val)
        test_y = rng.integers(0, k, n_test)
        test_base = rng.standard_normal((n_test, k)).astype(np.float32) * 1.1

        for e in range(epochs):
            scale = 1.0 + 0.5 * e + 0.2 * t
            val_z = rng.standard_normal((n_val, k)).astype(np.float32) * scale

            # Fixture-only invariant 1: keep temperature finite. Random
            # validation logits can put the beta=0 gradient at or above zero
            # for a trace; fit_temperature then returns the documented
            # uniform-limit (temperature=None), which makes every test metric
            # epoch-independent. A boost on the true class keeps g0 < 0.
            val_z[np.arange(n_val), val_y] += 2.0

            # Fixture-only invariant 2: argmax/error must vary within every
            # trace, otherwise per-trace rank correlation is undefined.
            # Temperature scaling cannot alter argmax, so the variation has
            # to be in the synthetic test logits themselves. A fixed 64-item
            # block is made correct, then 1..4 of its items are made wrong at
            # epochs 0..3; err therefore differs by 1/2000 in every trace.
            test_z = test_base.copy()
            block = min(64, n_test)
            test_z[:block, :] = -10.0
            test_z[np.arange(block), test_y[:block]] = 10.0
            forced = min(e + 1, block)
            test_z[:forced, :] = -10.0
            test_z[np.arange(forced), (test_y[:forced] + 1) % k] = 10.0

            cp = data.Checkpoint(
                name=f"syn{t}__epoch{e:03d}",
                val_logits=val_z, val_labels=val_y,
                test_logits=test_z, test_labels=test_y,
            )
            data.save_checkpoint(directory / f"syn{t}__epoch{e:03d}.npz", cp)


def run(logits_dir, out_dir, *, aggregation, warmup, expect_classes, expect_val, expect_test,
        synthetic: bool, tie_policy: str = "seeded_uniform", seed: int = 0, quiet: bool = False) -> dict:
    """Full pipeline. Returns the manifest written to `out_dir`."""
    logits_dir, out_dir = Path(logits_dir), Path(out_dir)

    protocol.validate_evaluation_config(
        n_test=expect_test,
        n_classes=expect_classes,
        enforce_paper_classes=not synthetic,
    )
    protocol.verify_decisions()
    protocol.verify_assumptions()

    checkpoints = data.discover_checkpoints(
        logits_dir, expect_classes=expect_classes, expect_val=expect_val, expect_test=expect_test
    )

    records = []
    fits = []
    for cp in checkpoints:
        if not warmup.keep(cp.epoch if cp.epoch is not None else 0, protocol.PAPER["epochs"]):
            continue
        # Temperature is fitted on validation logits only; test labels never enter.
        fit = calibration.fit_temperature(cp.val_logits, cp.val_labels)
        test_probs = calibration.apply_temperature(cp.test_logits, fit.temperature)
        rec = evaluation.evaluate_checkpoint(
            test_probs,
            cp.test_labels,
            specs=protocol.METRIC_SPECS,
            tie_policy=tie_policy,
            seed=seed,
            name=cp.name,
            trace=cp.trace,
            epoch=cp.epoch,
            temperature=fit.temperature,
        )
        records.append(rec)
        fits.append({"name": cp.name, **fit.describe()})

    if not records:
        raise protocol.UnresolvedDecision(
            "the warm-up policy removed every checkpoint; nothing to correlate"
        )

    protocol.validate_records(
        records, max_traces=protocol.PAPER["within_traces"],
        max_checkpoints=protocol.PAPER["within_traces"] * protocol.PAPER["epochs"],
        require_trace=aggregation == "per_trace_mean",
    )

    correlations = [
        evaluation.correlate(records, a, b, aggregation=aggregation)
        for (a, b) in protocol.TABLE1_PAIRS
    ]

    cfg = protocol.ProtocolConfig(
        aggregation=aggregation, warmup=warmup, tie_policy=tie_policy, seed=seed
    )
    cfg.validate_values()
    cfg.assert_uncertainty_disabled()

    manifest = {
        "mode": ("self-check (synthetic data, not a reproduction)" if synthetic
                 else "evaluation of supplied checkpoints"),
        "synthetic": bool(synthetic),
        "paper": protocol.PAPER["arxiv"],
        "table": protocol.PAPER["table"],
        "logits_dir": str(logits_dir.resolve()),
        "n_checkpoints_found": len(checkpoints),
        "n_checkpoints_kept": len(records),
        "fit_settings": {
            "fitted_on": "validation logits only",
            "method": "L-BFGS-B on beta = 1/T with analytic gradient",
            "gtol": calibration.DEFAULT_GTOL,
            "beta_bounds": list(calibration.DEFAULT_BETA_BOUNDS),
            "n_degenerate": sum(1 for f in fits if f["degenerate"]),
            "n_at_bound": sum(1 for f in fits if f["at_bound"]),
            "n_not_converged": sum(1 for f in fits if not f["converged"]),
        },
        "decisions": {k: v[0] for k, v in protocol.DECISION_STATUS.items()},
        "decisions_sha256": protocol.verify_decisions(),
        "unresolved_decisions": sorted(protocol.UNRESOLVED_DECISIONS),
        "uncertainty": None,
        "notes": [
            "no confidence interval is reported: E13 is unresolved",
            "paper rho and reproduced rho are separate columns in correlations.csv",
        ],
    }

    outputs = reporting.write_run(
        out_dir,
        records=records,
        correlations=correlations,
        manifest=manifest,
        reference=protocol.TABLE1_WITHIN,
        protocol=cfg.describe(),
        assumptions=protocol.assumption_records(),
    )

    body = json.loads((out_dir / "manifest.json").read_text())
    if not quiet:
        print(f"checkpoints evaluated: {len(records)} (of {len(checkpoints)} found)")
        print(f"aggregation: {aggregation}")
        print("caveat: this run reports point estimates only; the paper's +/- is not reproduced")
        if synthetic:
            print("WARNING: synthetic self-check. These numbers are not a reproduction of Table 1.")
        print(f"written: {out_dir}")

    result = {
        "outputs": outputs,
        "manifest": body,
        "records": records,
        "correlations": correlations,
        "fits": fits,
    }
    return result


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        warmup = _warmup_from_spec(args.warmup)
    except protocol.UnresolvedDecision as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROTOCOL

    try:
        if args.self_check:
            work = Path(args.out) / "synthetic-logits"
            _synthetic_checkpoints(work)
            run(
                work, args.out, aggregation=args.aggregation, warmup=warmup,
                expect_classes=10, expect_val=2000, expect_test=2000,
                synthetic=True, tie_policy=args.tie_policy, seed=args.seed,
                quiet=args.quiet,
            )
            return EXIT_OK

        if args.logits_dir is None:
            print(
                "error: no original artifacts supplied.\n"
                "There are no released checkpoints or logits for this paper (Stage 4, "
                "class D), so nothing is evaluated. Supply --logits-dir with "
                "'<trace>__epoch<N>.npz' files produced by a re-training, or use "
                "--self-check to test the plumbing only.",
                file=sys.stderr,
            )
            return EXIT_MISSING_ARTIFACTS

        if not Path(args.logits_dir).is_dir():
            print(f"error: checkpoint directory does not exist: {args.logits_dir}",
                  file=sys.stderr)
            return EXIT_MISSING_ARTIFACTS

        run(
            args.logits_dir, args.out, aggregation=args.aggregation, warmup=warmup,
            expect_classes=args.expect_classes, expect_val=args.expect_val,
            expect_test=args.expect_test, synthetic=False, tie_policy=args.tie_policy,
            seed=args.seed, quiet=args.quiet,
        )
        return EXIT_OK
    except data.DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_MISSING_ARTIFACTS
    except protocol.UnresolvedDecision as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROTOCOL


if __name__ == "__main__":
    raise SystemExit(main())
