# neurips-2026-ml-intern-truthful-calibration

Reproduction scaffold for **“Truthful Calibration Errors for Multi-Class
Prediction”** (arXiv:2510.06388v2), specifically the within-model column of
Table 1 (p22).

## Current, verified status

- The reference table now contains all **24** within-model rows printed in
  Table 1. The earlier 13-row subset was incomplete; three of its values were
  also transcribed incorrectly.
- The CPU pipeline (metrics → temperature scaling → correlations → CSV/JSON)
  runs end to end on **synthetic** checkpoints.
- The full suite passes in the pinned Python 3.12 environment.
- **No real paper checkpoints or logits are present.** The paper does not link
  a public checkpoint release, and no public repository with the trained
  logits was found on 2026-12-10. The default run therefore refuses to produce
  a number; it exits 3 and explains what is missing.
- The synthetic self-check is always stamped `synthetic: true` and
  `mode: self-check ...`. Its numbers are plumbing tests, **not** a
  reproduction of Table 1.

## Environment

The audited interpreter is CPython **3.12** (the lock was generated with
3.12.16). Runtime needs only NumPy, SciPy and PyYAML; tests additionally need
pytest and Hypothesis.

```bash
python -m pip install -r requirements-lock.txt   # exact test environment
python -m pytest -q
```

or, equivalently:

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

`requirements-test.txt` is intentionally separate from `requirements.txt`:
installing runtime dependencies must not be required to pull in Hypothesis or
pytest, and vice versa.

## Run

```bash
# Plumbing check only; synthetic fixture, 10 classes, labelled as such
python experiments/reproduce_table1.py \
  --self-check --out results/self-check --aggregation pooled

# Real evaluation: supply ' <trace>__epochNNN.npz' checkpoints with
# val_logits, val_labels, test_logits and test_labels (CIFAR-100: 100 classes,
# 5000 validation and 5000 test rows).
python experiments/reproduce_table1.py \
  --logits-dir data/checkpoints --out results/table1 --aggregation pooled
```

`--aggregation` is required because the paper does not state whether its
Spearman calculation was pooled or per-trace (E11). `--warmup` defaults to
`none`, an explicitly recorded assumption because the paper's warm-up filter
uses classification error but does not give the exact threshold/procedure
(E12). No uncertainty interval is emitted (E13).

## Scope and non-goals

This repository implements the **within-model** Table 1 evaluation. The
cross-model experiment, retraining, and any claim about the paper's printed
± values are outside the current implementation. See
[`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) for the artifact audit.

## Layout

```
src/                 metrics, calibration, checkpoint I/O, evaluation, reporting
experiments/         reproduce_table1.py CLI (evaluation only; no training)
tests/               unit, protocol, reporting and synthetic CLI integration tests
docs/                artifact and reproduction notes
requirements*.txt    runtime / test / exact lock
```
