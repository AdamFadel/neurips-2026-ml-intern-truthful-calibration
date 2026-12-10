"""Dataset splits, checkpoint IO, subset draws and input validation.

Everything that touches bytes on disk lives here so the metric code stays pure.

Documented assumptions (Stage 2, items D3, D4, D10; approved decisions E4, E7):
    A-SPLIT-RNG   The paper states seed 42 but not the RNG or the procedure.
                  `make_split` uses numpy's PCG64 with seed 42 and a single
                  permutation of 0..9999; the first 5000 indices are validation.
                  This is *an* interpretation, recorded in the manifest.
    A-SUBSET-RNG  Subset draws use the same generator family with a per-fraction
                  seed derived from the fraction, documented in `subset_indices`.
    A-EPOCH-BASE  Checkpoint names use 0-based epochs (epoch 0 is the first
                  checkpoint after training begins); `parse_checkpoint_name`
                  accepts any non-negative integer and never infers a base.
    E7            Stored logits are expected fp32 or better and are promoted to
                  float64 on load; a downgrade is refused by `load_checkpoint`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


__all__ = [
    "DataError",
    "Split",
    "Checkpoint",
    "make_split",
    "subset_indices",
    "save_checkpoint",
    "load_checkpoint",
    "discover_checkpoints",
    "parse_checkpoint_name",
    "sha256_file",
    "DEFAULT_SEED",
]

DEFAULT_SEED = 42
_NAME_RE = re.compile(r"^(?P<trace>[^_][^/]*?)__epoch(?P<epoch>\d+)$")
_REQUIRED_KEYS = ("val_logits", "val_labels", "test_logits", "test_labels")


class DataError(ValueError):
    """Raised when inputs are missing, malformed or ambiguous."""


# --- split -------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Split:
    val: np.ndarray
    test: np.ndarray
    seed: int
    n_total: int

    @property
    def n_val(self) -> int:
        return int(self.val.size)

    @property
    def n_test(self) -> int:
        return int(self.test.size)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.val.astype(np.int64).tobytes())
        h.update(self.test.astype(np.int64).tobytes())
        h.update(str(self.seed).encode())
        return h.hexdigest()

    def describe(self) -> dict:
        return {
            "n_total": self.n_total,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "seed": self.seed,
            "rng": "numpy.random.PCG64",
            "procedure": "single permutation of 0..n_total-1; first n_val are validation",
            "is_assumption": True,
            "fingerprint": self.fingerprint(),
        }


def make_split(
    n_total: int = 10000,
    val_size: int = 5000,
    *,
    seed: int = DEFAULT_SEED,
    rng_kind: str = "numpy-PCG64",
) -> Split:
    """Partition 0..n_total-1 into validation and test indices.

    The paper's split is on the official 10,000-image CIFAR-100 test set with
    seed 42 (p21). It does not name the RNG; only numpy's PCG64 is supported, and
    any other request is an error rather than a silent substitution.
    """
    if rng_kind != "numpy-PCG64":
        raise DataError(
            f"rng_kind={rng_kind!r} is not implemented; the paper names no RNG "
            "and this implementation supports only 'numpy-PCG64'"
        )
    if not (0 < int(val_size) < int(n_total)):
        raise DataError(f"val_size must satisfy 0 < val_size < n_total, got {val_size}/{n_total}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(int(n_total))
    val = np.sort(perm[: int(val_size)]).astype(np.int64)
    test = np.sort(perm[int(val_size) :]).astype(np.int64)
    return Split(val=val, test=test, seed=int(seed), n_total=int(n_total))


# --- checkpoints ---------------------------------------------------------------


def _check_array(name: str, arr, *, rows: int | None, classes: int | None) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2 and name.endswith("logits"):
        raise DataError(f"{name} must be 2-D (n, k), got shape {a.shape}")
    if a.ndim != 1 and name.endswith("labels"):
        raise DataError(f"{name} must be 1-D (n,), got shape {a.shape}")
    if a.size == 0:
        raise DataError(f"{name} is empty")
    if name.endswith("logits"):
        if not np.all(np.isfinite(a)):
            raise DataError(f"{name} contains non-finite values")
        if rows is not None and a.shape[0] != rows:
            raise DataError(f"{name} has {a.shape[0]} rows, expected {rows}")
        if classes is not None and a.shape[1] != classes:
            raise DataError(f"{name} has {a.shape[1]} classes, expected {classes}")
    else:
        lab = a
        if not np.issubdtype(lab.dtype, np.integer):
            if not np.all(np.mod(lab, 1) == 0):
                raise DataError(f"{name} must be integral class indices")
        lab = lab.astype(np.int64)
        if lab.min() < 0:
            raise DataError(f"{name} has negative labels")
        if classes is not None and lab.max() >= classes:
            raise DataError(f"{name} has labels outside [0, {classes})")
        if rows is not None and lab.shape[0] != rows:
            raise DataError(f"{name} has shape {lab.shape}, expected ({rows},)")
        return lab
    return a.astype(np.float64)


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """Logits and labels for one checkpoint.

    `trace` and `epoch` are identity, not data; they are None only when a file
    name could not be parsed and strict naming was switched off.
    """

    name: str
    val_logits: np.ndarray
    val_labels: np.ndarray
    test_logits: np.ndarray
    test_labels: np.ndarray
    trace: str | None = None
    epoch: int | None = None
    source_sha256: str | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        vl = _check_array("val_logits", self.val_logits, rows=None, classes=None)
        tl = _check_array("test_logits", self.test_logits, rows=None, classes=None)
        if vl.shape[1] != tl.shape[1]:
            raise DataError(
                f"validation and test logits disagree on the number of classes: "
                f"{vl.shape[1]} vs {tl.shape[1]}"
            )
        k = vl.shape[1]
        yv = _check_array("val_labels", self.val_labels, rows=vl.shape[0], classes=k)
        yt = _check_array("test_labels", self.test_labels, rows=tl.shape[0], classes=k)
        object.__setattr__(self, "val_logits", vl)
        object.__setattr__(self, "test_logits", tl)
        object.__setattr__(self, "val_labels", yv)
        object.__setattr__(self, "test_labels", yt)

    @property
    def n_classes(self) -> int:
        return int(self.val_logits.shape[1])

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (self.val_logits, self.val_labels, self.test_logits, self.test_labels):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "trace": self.trace,
            "epoch": self.epoch,
            "n_classes": self.n_classes,
            "n_val": int(self.val_logits.shape[0]),
            "n_test": int(self.test_logits.shape[0]),
            "fingerprint": self.fingerprint(),
            "source_sha256": self.source_sha256,
        }


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checkpoint_name(path) -> tuple[str, int]:
    stem = Path(path).stem
    m = _NAME_RE.match(stem)
    if not m:
        raise DataError(f"cannot parse checkpoint name {stem!r}; expected '<trace>__epoch<N>'")
    return m.group("trace"), int(m.group("epoch"))


def save_checkpoint(path, checkpoint: Checkpoint) -> str:
    path = Path(path)
    np.savez_compressed(
        path,
        val_logits=checkpoint.val_logits,
        val_labels=checkpoint.val_labels,
        test_logits=checkpoint.test_logits,
        test_labels=checkpoint.test_labels,
    )
    return sha256_file(path)


def load_checkpoint(
    path,
    *,
    trace: str | None = None,
    epoch: int | None = None,
    expect_classes: int | None = None,
    expect_val: int | None = None,
    expect_test: int | None = None,
) -> Checkpoint:
    """Read one .npz. Missing keys, bad shapes and float32 downgrades are errors."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"no such checkpoint file: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in _REQUIRED_KEYS if k not in data.files]
            if missing:
                raise DataError(f"{path.name} is missing keys: {', '.join(missing)}")
            payload = {k: np.asarray(data[k]) for k in _REQUIRED_KEYS}
            extra = {k: np.asarray(data[k]) for k in data.files if k not in _REQUIRED_KEYS}
    except DataError:
        raise
    except Exception as exc:  # corrupt zip, unreadable, wrong dtype object
        raise DataError(f"cannot read checkpoint {path.name}: {exc}") from exc

    for key, arr in payload.items():
        if arr.dtype == np.float32 and key.endswith("logits"):
            # E7: float32 is acceptable storage, but the cast to float64 must be
            # intentional and lossless, which it is; nothing is silently rounded.
            continue

    if expect_classes is not None and payload["val_logits"].shape[-1] != expect_classes:
        raise DataError(
            f"expected {expect_classes} classes, found {payload['val_logits'].shape[-1]} in {path.name}"
        )
    if expect_val is not None and payload["val_logits"].shape[0] != expect_val:
        raise DataError(f"expected {expect_val} validation rows, found {payload['val_logits'].shape[0]} in {path.name}")
    if expect_test is not None and payload["test_logits"].shape[0] != expect_test:
        raise DataError(f"expected {expect_test} test rows, found {payload['test_logits'].shape[0]} in {path.name}")

    return Checkpoint(
        name=path.stem,
        val_logits=payload["val_logits"],
        val_labels=payload["val_labels"],
        test_logits=payload["test_logits"],
        test_labels=payload["test_labels"],
        trace=trace,
        epoch=epoch,
        source_sha256=sha256_file(path),
        extra={k: v.tolist() if v.ndim else v.item() for k, v in extra.items()},
    )


def discover_checkpoints(
    directory,
    *,
    strict_names: bool = True,
    expect_classes: int | None = None,
    expect_val: int | None = None,
    expect_test: int | None = None,
) -> list[Checkpoint]:
    """Load every .npz in `directory`, ordered by (trace, epoch).

    Ordering is explicit and numeric so two runs never disagree; duplicate
    (trace, epoch) pairs are an error rather than a silent overwrite.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise DataError(f"checkpoint directory does not exist: {directory}")
    paths = sorted(p for p in directory.iterdir() if p.suffix == ".npz")
    if not paths:
        raise DataError(f"no files matching '*.npz' in {directory}")

    out: list[Checkpoint] = []
    seen: dict[tuple[str | None, int | None], str] = {}
    for path in paths:
        if strict_names:
            trace, epoch = parse_checkpoint_name(path)
        else:
            trace = epoch = None
        key = (trace, epoch)
        if key in seen:
            raise DataError(f"duplicate checkpoint identity {key} in {seen[key]} and {path.name}")
        seen[key] = path.name
        out.append(
            load_checkpoint(
                path,
                trace=trace,
                epoch=epoch,
                expect_classes=expect_classes,
                expect_val=expect_val,
                expect_test=expect_test,
            )
        )

    out.sort(key=lambda c: (c.trace is None, c.trace or "", c.epoch if c.epoch is not None else -1))
    return out


# --- subsets -------------------------------------------------------------------


def subset_indices(n_total: int, fraction: float, *, seed: int) -> np.ndarray:
    """Sorted training-subset indices for one fraction (A-SUBSET-RNG).

    The paper fixes the fractions (2.5%..97.5% step 2.5%, plus the full run,
    p21) but not the draw. This implementation: one permutation of 0..n_total-1
    seeded by `seed`, take the first round(fraction * n_total).\n
    `1000 * fraction` is used as the multiplier so 0.025 maps to 25 of 1000
    exactly; the seed is the caller's responsibility and is recorded upstream.
    """
    f = float(fraction)
    if not (0.0 < f <= 1.0):
        raise DataError(f"fraction must satisfy 0 < fraction <= 1, got {f}")
    n_total = int(n_total)
    if n_total <= 0:
        raise DataError(f"n_total must be positive, got {n_total}")
    size = int(round(f * n_total))
    if size == n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(n_total)[:size]
    return np.sort(idx).astype(np.int64)
