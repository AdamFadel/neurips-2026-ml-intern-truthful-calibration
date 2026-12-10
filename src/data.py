"""Splits, checkpoint bundles and input validation.

No synthetic logits are produced here and nothing is downloaded: this module
reads what the experiment wrote or fails with an explicit error. File names
carry the checkpoint identity, "<trace>__epoch<NNN>.npz", and discovery returns
them in a deterministic (trace, epoch) order.

Nothing here downloads CIFAR-100, trains a model or touches a GPU. A
"checkpoint" is the pair of logit matrices (validation, test) plus their
labels, stored as an .npz. Everything else in Stage 5 consumes that.

The paper fixes the *split sizes* (5,000 validation / 5,000 test from the
official 10,000-image test split, seed 42) but not the RNG library or the
call that produces the permutation (Stage 2, question 10). `make_split`
therefore requires the RNG kind to be named explicitly and records it in the
fingerprint instead of pretending there is one canonical answer.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "DataError",
    "SPLIT_RNG_KINDS",
    "Split",
    "make_split",
    "Checkpoint",
    "load_checkpoint",
    "save_checkpoint",
    "parse_checkpoint_name",
    "discover_checkpoints",
    "subset_indices",
    "sha256_file",
]


class DataError(ValueError):
    """Raised when an input array or file would silently change the protocol."""


#: The paper does not name its RNG. Each entry is a documented choice, not a
#: reconstruction of the authors' code.
SPLIT_RNG_KINDS: dict[str, str] = {
    "numpy-pcg64-permutation": "np.random.default_rng(seed).permutation(n)",
}


@dataclass(frozen=True, eq=False)
class Split:
    """Indices into the 10,000-image official test split."""

    val: np.ndarray
    test: np.ndarray
    seed: int
    rng_kind: str
    n_total: int

    @property
    def n_val(self) -> int:
        return int(self.val.size)

    @property
    def n_test(self) -> int:
        return int(self.test.size)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.val, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(self.test, dtype=np.int64).tobytes())
        h.update(f"{self.seed}|{self.rng_kind}|{self.n_total}".encode())
        return h.hexdigest()

    def describe(self) -> dict:
        return {
            "n_total": self.n_total,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "seed": self.seed,
            "rng_kind": self.rng_kind,
            "rng_expression": SPLIT_RNG_KINDS[self.rng_kind],
            "fingerprint": self.fingerprint(),
        }


def make_split(
    n_total: int = 10000,
    val_size: int = 5000,
    seed: int = 42,
    rng_kind: str = "numpy-pcg64-permutation",
) -> Split:
    """Build the 5k/5k split. `rng_kind` must be named; there is no default RNG claim."""
    if rng_kind not in SPLIT_RNG_KINDS:
        raise DataError(
            f"unknown rng_kind {rng_kind!r}; known: {sorted(SPLIT_RNG_KINDS)}. "
            "The paper does not specify its RNG, so the choice must be recorded."
        )
    if n_total < 2:
        raise DataError(f"n_total must be >= 2, got {n_total}")
    if not 0 < val_size < n_total:
        raise DataError(f"val_size must lie in (0, {n_total}), got {val_size}")

    perm = np.random.default_rng(seed).permutation(n_total)
    val = np.sort(perm[:val_size]).astype(np.int64)
    test = np.sort(perm[val_size:]).astype(np.int64)

    if np.intersect1d(val, test).size:
        raise DataError("validation and test indices overlap")
    if val.size + test.size != n_total:
        raise DataError("split does not cover the index space")

    return Split(val=val, test=test, seed=int(seed), rng_kind=rng_kind, n_total=int(n_total))


@dataclass(frozen=True, eq=False)
class Checkpoint:
    """One temperature-fittable checkpoint: val and test logits plus labels."""

    name: str
    val_logits: np.ndarray
    val_labels: np.ndarray
    test_logits: np.ndarray
    test_labels: np.ndarray
    source_sha256: str | None = None
    trace: str | None = None
    epoch: int | None = None

    def __post_init__(self) -> None:
        _check_logits(self.val_logits, "val_logits")
        _check_logits(self.test_logits, "test_logits")
        k = int(self.val_logits.shape[1])
        if int(self.test_logits.shape[1]) != k:
            raise DataError("val_logits and test_logits disagree on the number of classes")
        _check_labels(self.val_labels, self.val_logits.shape[0], k, "val_labels")
        _check_labels(self.test_labels, self.test_logits.shape[0], k, "test_labels")

    @property
    def n_classes(self) -> int:
        return int(self.val_logits.shape[1])

    def describe(self) -> dict:
        """JSON-safe identity of the checkpoint, for manifests."""
        return {
            "name": self.name,
            "trace": self.trace,
            "epoch": self.epoch,
            "n_val": int(self.val_logits.shape[0]),
            "n_test": int(self.test_logits.shape[0]),
            "n_classes": self.n_classes,
            "source_sha256": self.source_sha256,
            "fingerprint": self.fingerprint(),
        }

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (self.val_logits, self.test_logits):
            a = np.ascontiguousarray(arr, dtype=np.float64)
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        for arr in (self.val_labels, self.test_labels):
            a = np.ascontiguousarray(arr, dtype=np.int64)
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        h.update(f"{self.name}|{self.trace}|{self.epoch}".encode())
        return h.hexdigest()


def _check_logits(x, name: str) -> None:
    a = np.asarray(x)
    if a.ndim != 2:
        raise DataError(f"{name} must be 2-D (n, k), got shape {a.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise DataError(f"{name} must be non-empty")
    if np.iscomplexobj(a):
        raise DataError(f"{name} must be real-valued, got complex dtype {a.dtype}")
    if not np.all(np.isfinite(a)):
        raise DataError(f"{name} contains non-finite values")


def _check_labels(y, n: int, k: int, name: str) -> None:
    a = np.asarray(y)
    if a.ndim != 1 or a.shape[0] != n:
        raise DataError(f"{name} must have shape ({n},), got {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.mod(a, 1) == 0):
            raise DataError(f"{name} must hold integral class indices")
    a = a.astype(np.int64)
    if np.any(a < 0) or np.any(a >= k):
        raise DataError(f"{name} must lie in [0, {k})")


REQUIRED_KEYS = ("val_logits", "val_labels", "test_logits", "test_labels")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(
    path,
    *,
    name: str | None = None,
    trace: str | None = None,
    epoch: int | None = None,
    expect_classes: int | None = None,
    expect_val: int | None = None,
    expect_test: int | None = None,
) -> Checkpoint:
    """Load and validate one .npz checkpoint. Shape expectations are optional."""
    path = Path(path)
    if not path.is_file():
        raise DataError(f"no such checkpoint file: {path}")

    try:
        with np.load(path, allow_pickle=False) as npz:
            missing = [k for k in REQUIRED_KEYS if k not in npz.files]
            if missing:
                raise DataError(f"{path.name} is missing keys {missing}")
            arrays = {k: npz[k] for k in REQUIRED_KEYS}
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise DataError(f"cannot read checkpoint {path}: {exc}") from exc

    cp = Checkpoint(
        name=name or path.stem,
        val_logits=np.asarray(arrays["val_logits"], dtype=np.float64),
        val_labels=np.asarray(arrays["val_labels"]),
        test_logits=np.asarray(arrays["test_logits"], dtype=np.float64),
        test_labels=np.asarray(arrays["test_labels"]),
        source_sha256=sha256_file(path),
        trace=trace,
        epoch=epoch,
    )

    if expect_classes is not None and cp.n_classes != expect_classes:
        raise DataError(f"expected {expect_classes} classes, got {cp.n_classes}")
    if expect_val is not None and cp.val_logits.shape[0] != expect_val:
        raise DataError(f"expected {expect_val} validation rows, got {cp.val_logits.shape[0]}")
    if expect_test is not None and cp.test_logits.shape[0] != expect_test:
        raise DataError(f"expected {expect_test} test rows, got {cp.test_logits.shape[0]}")
    return cp


def save_checkpoint(path, cp: Checkpoint) -> str:
    """Write a checkpoint as .npz (float64 logits) and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        val_logits=np.asarray(cp.val_logits, dtype=np.float64),
        val_labels=np.asarray(cp.val_labels, dtype=np.int64),
        test_logits=np.asarray(cp.test_logits, dtype=np.float64),
        test_labels=np.asarray(cp.test_labels, dtype=np.int64),
    )
    return sha256_file(path)


def subset_indices(
    n_train: int,
    fraction: float,
    *,
    seed: int,
    rng_kind: str = "numpy-pcg64-permutation",
) -> np.ndarray:
    """Sorted training-subset indices for one trace.

    The paper fixes the fractions (2.5% to 97.5% in 2.5% steps) but not how the
    subsets are drawn (Stage 2, question 10). The draw is therefore explicit:
    a seeded permutation, size = round(fraction * n_train).
    """
    if rng_kind not in SPLIT_RNG_KINDS:
        raise DataError(f"unknown rng_kind {rng_kind!r}")
    if n_train < 1:
        raise DataError(f"n_train must be >= 1, got {n_train}")
    if not 0.0 < fraction <= 1.0:
        raise DataError(f"fraction must lie in (0, 1], got {fraction}")

    size = int(round(fraction * n_train))
    size = max(1, min(size, n_train))
    perm = np.random.default_rng(seed).permutation(n_train)
    return np.sort(perm[:size]).astype(np.int64)


# ---------------------------------------------------------------------------
# Checkpoint identity and discovery
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^(?P<trace>.+?)__epoch(?P<epoch>\d+)$")


def parse_checkpoint_name(stem: str) -> tuple[str, int]:
    """Split "<trace>__epoch<NNN>" into (trace, epoch).

    The naming is the only place the pipeline records which trace and epoch a
    file came from, so an unparseable name is an error, not a default.
    """
    if not isinstance(stem, str) or not stem:
        raise DataError(f"checkpoint name must be a non-empty string, got {stem!r}")
    m = _NAME_RE.match(stem)
    if m is None:
        raise DataError(
            f"checkpoint name {stem!r} is not '<trace>__epoch<NNN>'; "
            "identity must be explicit rather than guessed"
        )
    return m.group("trace"), int(m.group("epoch"))


def discover_checkpoints(
    directory,
    *,
    pattern: str = "*.npz",
    strict_names: bool = True,
    expect_classes: int | None = None,
    expect_val: int | None = None,
    expect_test: int | None = None,
) -> list[Checkpoint]:
    """Load every checkpoint in `directory`, ordered by (trace, epoch).

    Ordering is deterministic: files are sorted first, then the records are
    sorted on (trace, epoch) so epoch 10 follows epoch 2, not epoch 1.
    Duplicate (trace, epoch) pairs are rejected because they make the pool
    ambiguous. Nothing is loaded if the directory is missing or matches nothing.
    """
    d = Path(directory)
    if not d.is_dir():
        raise DataError(f"checkpoint directory does not exist: {d}")

    paths = sorted(p for p in d.glob(pattern) if p.is_file())
    if not paths:
        raise DataError(f"no files matching {pattern!r} in {d}")

    records: list[Checkpoint] = []
    seen: dict[tuple[str, int], Path] = {}
    for path in paths:
        trace, epoch = parse_checkpoint_name(path.stem) if strict_names else (None, None)
        cp = load_checkpoint(
            path,
            name=path.stem,
            trace=trace,
            epoch=epoch,
            expect_classes=expect_classes,
            expect_val=expect_val,
            expect_test=expect_test,
        )
        if trace is not None:
            key = (trace, epoch)
            if key in seen:
                raise DataError(
                    f"duplicate checkpoint for trace {trace!r} epoch {epoch}: "
                    f"{seen[key].name} and {path.name}"
                )
            seen[key] = path
        records.append(cp)

    records.sort(key=lambda c: (c.trace or "", -1 if c.epoch is None else c.epoch))
    return records
