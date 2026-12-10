"""Reproduce Table 1's within-model Spearman column from checkpoint logits.

Input: a directory of .npz checkpoints named ``<trace>__epoch<NNN>.npz``, each
holding validation and test logits plus their labels (see src/data.py). Output:
metrics.csv, correlations.csv and manifest.json (see src/reporting.py).

Nothing is trained, downloaded or synthesised into a result here. If no
checkpoints are supplied the script says so and exits with code 3 rather than
fabricating a pool. ``--self-check`` exists only to exercise the plumbing on
synthetic logits; it is labelled synthetic in the manifest and must never be
read as a reproduction.

Protocol discipline: the approved decisions are verified before any work
(protocol.verify_decisions / verify_assumptions / verify_metric_grid), the
unresolved ones are required by name, and uncertainty estimation is refused.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import calibration, evaluation, protocol, reporting  # noqa: E402
from src.data import (  # noqa: E402
    Checkpoint,
    DataError,
    discover_checkpoints,
    save_checkpoint,
    sha256_file,
)

EXIT_OK = 0
EXIT_PROTOCOL = 2
EXIT_MISSING_ARTIFACTS = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--logits-dir", type=Path, default=None,
                   help="directory of .npz checkpoints (val/test logits); required for a reproduction")
    p.add_argument("--out", type=Path, default=Path("results/table1"), help="output directory")
    p.add_argument("--aggregation", choices=evaluation.AGGREGATIONS, required=True,
                   help="checkpoint aggregation; E11 is unresolved, so it must be named")
    p.add_argument("--warmup", default="none",
                   help="'none' or 'drop_first:K' (E12 is unresolved; recorded as an assumption)")
    p.add_argument("--seed", type=int, default=0, help="tie-breaking seed (E4)")
    p.add_argument("--tie-policy", choices=("seeded_uniform", "stable_index"),
                   default="seeded_uniform")
    p.add_argument("--expect-classes", type=int, default=None)
    p.add_argument("--expect-val", type=int, default=None)
    p.add_argument("--expect-test", type=int, default=None)
    p.add_argument("--self-check", action="store_true",
                   help="run end-to-end on synthetic logits (plumbing only, not a reproduction)")
    p.add_argument("--quiet", action="store_true")
    return p


def parse_warmup(text: str) -> protocol.WarmupPolicy:
    if text == "none":
        return protocol.warmup_none()
    if text.startswith("drop_first:"):
        try:
            return protocol.warmup_drop_first(int(text.split(":", 1)[1]))
        except ValueError as exc:
            raise protocol.UnresolvedDecision(
                f"bad warm-up policy {text!r}: expected 'none' or 'drop_first:<k>' "
                "(the paper's warm-up rule is unresolved, E12)"
            ) from exc
    raise protocol.UnresolvedDecision(
        f"bad warm-up policy {text!r}: expected 'none' or 'drop_first:<k>' "
        "(the paper's warm-up rule is unresolved, E12)"
    )


def synthetic_checkpoints(dest: Path, *, n_traces=3, n_epochs=4, n_val=2000,
                          n_test=2000, k=10, seed=0) -> list[Path]:
    """Synthetic checkpoints for --self-check only. Never a reported result."""
    rng = np.random.default_rng(seed)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in range(n_traces):
        scale = 1.0 + 1.5 * t
        for e in range(n_epochs):
            strength = scale * (1.0 - 0.35 * e)
            y_val = rng.integers(0, k, size=n_val)
            y_test = rng.integers(0, k, size=n_test)
            val = rng.standard_normal((n_val, k)) + strength * np.eye(k)[y_val]
            test = rng.standard_normal((n_test, k)) + strength * np.eye(k)[y_test]
            cp = Checkpoint(
                name=f"syn{t}__epoch{e:03d}",
                val_logits=val, val_labels=y_val,
                test_logits=test, test_labels=y_test,
                trace=f"syn{t}", epoch=e,
            )
            path = dest / f"syn{t}__epoch{e:03d}.npz"
            save_checkpoint(path, cp)
            paths.append(path)
    return paths


def run(
    logits_dir: Path,
    out_dir: Path,
    *,
    aggregation: str,
    warmup: protocol.WarmupPolicy,
    seed: int = 0,
    tie_policy: str = "seeded_uniform",
    expect_classes: int | None = None,
    expect_val: int | None = None,
    expect_test: int | None = None,
    synthetic: bool = False,
    quiet: bool = False,
) -> dict:
    """Load -> fit T on validation -> evaluate test -> correlate -> write."""
    # 1. Approved decisions must still match what was approved.
    protocol.verify_decisions()
    protocol.verify_assumptions()
    protocol.verify_metric_grid(protocol.METRIC_SPECS)

    # 2. Unresolved decisions must be named, never defaulted.
    cfg = protocol.ProtocolConfig(
        aggregation=aggregation, warmup=warmup, uncertainty=None,
        tie_policy=tie_policy, seed=seed,
    )
    cfg.validate_values()
    cfg.require("aggregation", "warmup")
    cfg.assert_uncertainty_disabled()

    protocol.validate_evaluation_config(
        protocol.METRIC_SPECS,
        n_test=expect_test if expect_test is not None else protocol.PAPER["n_test"],
        n_classes=expect_classes if expect_classes is not None else protocol.PAPER["n_classes"],
    )

    # 3. Load. discover_checkpoints raises DataError on a missing/empty directory.
    checkpoints = discover_checkpoints(
        logits_dir,
        expect_classes=expect_classes,
        expect_val=expect_val,
        expect_test=expect_test,
    )

    # 4. Per checkpoint: temperature on validation, evaluate on test.
    records = []
    fits = []
    inputs = {}
    for cp in checkpoints:
        fit = calibration.fit_temperature(cp.val_logits, cp.val_labels)
        fits.append(fit)
        test_probs = calibration.apply_temperature(cp.test_logits, fit.temperature)
        records.append(
            evaluation.evaluate_checkpoint(
                test_probs,
                cp.test_labels,
                specs=protocol.METRIC_SPECS,
                name=cp.name,
                trace=cp.trace,
                epoch=cp.epoch,
                temperature=fit.temperature,
                seed=seed,
                tie_policy=tie_policy,
            )
        )
        inputs[Path(cp.name + ".npz").name] = cp.source_sha256

    # 5. Warm-up is an explicit policy; validate the surviving pool.
    kept = [r for i, r in enumerate(records) if warmup.keep(r.epoch, i)]
    if len(kept) < 3:
        raise evaluation.EvaluationError(
            f"warm-up policy left {len(kept)} checkpoints; at least 3 are needed"
        )
    protocol.validate_records(kept, require_trace=True)

    # 6. Correlations for every Table 1 pair that the pool can support.
    correlations = [
        evaluation.correlate(kept, a, b, aggregation=aggregation)
        for (a, b) in protocol.TABLE1_PAIRS
    ]

    manifest = {
        "paper": protocol.PAPER["arxiv"],
        "mode": "self-check (synthetic, not a reproduction)" if synthetic else "reproduction",
        "synthetic": bool(synthetic),
        "decisions": {k: v[0] for k, v in protocol.DECISION_STATUS.items()},
        "unresolved_decisions": dict(protocol.UNRESOLVED_DECISIONS),
        "inputs": inputs,
        "n_inputs": len(checkpoints),
        "n_checkpoints_kept": len(kept),
        "n_degenerate_fits": int(sum(f.degenerate for f in fits)),
        "n_nonconverged_fits": int(sum(not f.converged for f in fits)),
        "fit_settings": {
            "beta_bounds": list(calibration.DEFAULT_BETA_BOUNDS),
            "gtol": calibration.DEFAULT_GTOL,
            "fitted_on": "validation logits only",
        },
        "paper_constants": {k: v for k, v in protocol.PAPER.items() if k != "architectures"},
        "uncertainty": None,
        "note": "E13 is unresolved: no +/- column is produced. paper_pm in correlations.csv is the paper's own value.",
    }

    # 7. Write machine-readable outputs.
    outputs = reporting.write_run(
        out_dir,
        records=kept,
        correlations=correlations,
        manifest=manifest,
        reference=protocol.TABLE1_WITHIN,
        metric_columns=protocol.METRIC_SPECS.keys(),
        protocol=cfg.describe(),
        assumptions=protocol.assumption_records(),
    )

    if not quiet:
        print(f"mode: {manifest['mode']}")
        print(f"checkpoints: {len(kept)}/{len(records)} kept; degenerate fits: {manifest['n_degenerate_fits']}")
        print(f"{'pair':<46}{'rho':>9}{'paper':>9}{'delta':>9}")
        for row in correlations:
            ref = protocol.TABLE1_WITHIN.get(tuple(row.pair))
            paper = "" if ref is None else format(ref[0], ".3f")
            delta = "" if ref is None else format(row.rho - ref[0], "+.3f")
            print(f"{row.pair[0] + ' ~ ' + row.pair[1]:<46}{row.rho:>9.3f}{paper:>9}{delta:>9}")
        for key in ("metrics", "correlations", "manifest"):
            print(f"wrote {outputs[key]}")
        print(f"content sha256: {outputs['content_sha256']}")

    return {"outputs": outputs, "records": kept, "correlations": correlations, "manifest": manifest}


def _missing_artifacts_message() -> str:
    return (
        "no original artifacts supplied.\n"
        "  This repository does not contain the authors' checkpoints or logits, and nothing is\n"
        "  downloaded automatically. Provide a directory of .npz checkpoints named\n"
        "  '<trace>__epoch<NNN>.npz' with val_logits/val_labels/test_logits/test_labels via\n"
        "  --logits-dir, or run --self-check to exercise the pipeline on synthetic data."
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not args.self_check and args.logits_dir is None:
        print(_missing_artifacts_message(), file=sys.stderr)
        return EXIT_MISSING_ARTIFACTS

    try:
        warmup = parse_warmup(args.warmup)
        logits_dir = args.logits_dir
        expect_classes, expect_val, expect_test = args.expect_classes, args.expect_val, args.expect_test

        if args.self_check:
            logits_dir = Path(args.out) / "synthetic-logits"
            synthetic_checkpoints(logits_dir, seed=args.seed)
            expect_classes, expect_val, expect_test = 10, 2000, 2000
            if not args.quiet:
                print("self-check: synthetic logits; these numbers are not a reproduction")

        run(
            logits_dir,
            args.out,
            aggregation=args.aggregation,
            warmup=warmup,
            seed=args.seed,
            tie_policy=args.tie_policy,
            expect_classes=expect_classes,
            expect_val=expect_val,
            expect_test=expect_test,
            synthetic=args.self_check,
            quiet=args.quiet,
        )
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_MISSING_ARTIFACTS
    except (protocol.UnresolvedDecision, protocol.ProtocolDrift,
            evaluation.EvaluationError, calibration.CalibrationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROTOCOL
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
