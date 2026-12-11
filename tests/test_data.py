"""Tests for splits, checkpoint IO, subset draws and input validation."""

import numpy as np
import pytest

from src import data


def _arrays(n=50, k=4, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    return rng.standard_normal((n, k)), y


def _cp(name="cp", n=50, k=4, seed=0):
    z, y = _arrays(n, k, seed)
    return data.Checkpoint(
        name=name, val_logits=z, val_labels=y, test_logits=z.copy(), test_labels=y.copy()
    )


# --- split ----------------------------------------------------------------


def test_split_sizes_and_coverage():
    s = data.make_split()
    assert s.n_val == 5000 and s.n_test == 5000 and s.n_total == 10000
    assert np.intersect1d(s.val, s.test).size == 0
    assert np.array_equal(np.sort(np.concatenate([s.val, s.test])), np.arange(10000))


def test_split_is_deterministic():
    a, b = data.make_split(), data.make_split()
    assert np.array_equal(a.val, b.val) and a.fingerprint() == b.fingerprint()


def test_split_seed_changes_assignment():
    a, b = data.make_split(), data.make_split(seed=43)
    assert not np.array_equal(a.val, b.val)
    assert a.fingerprint() != b.fingerprint()


def test_split_accepts_smaller_sizes():
    s = data.make_split(n_total=100, val_size=25)
    assert s.n_val == 25 and s.n_test == 75


@pytest.mark.parametrize("bad", [0, 100, 101, -5])
def test_split_rejects_bad_val_size(bad):
    with pytest.raises(data.DataError):
        data.make_split(n_total=100, val_size=bad)


def test_split_requires_known_rng():
    with pytest.raises(data.DataError, match="rng_kind"):
        data.make_split(rng_kind="torch-randperm")


def test_split_describe_is_serialisable():
    import json

    desc = data.make_split().describe()
    assert json.loads(json.dumps(desc))["n_test"] == 5000


# --- checkpoint validation ------------------------------------------------


def test_checkpoint_accepts_valid_arrays():
    cp = _cp()
    assert cp.n_classes == 4


def test_checkpoint_rejects_bad_ndim():
    z, y = _arrays()
    with pytest.raises(data.DataError, match="2-D"):
        data.Checkpoint("c", z[0], y[:1], z, y)


def test_checkpoint_rejects_nonfinite():
    z, y = _arrays()
    z[0, 0] = np.nan
    with pytest.raises(data.DataError, match="non-finite"):
        data.Checkpoint("c", z, y, z, y)


def test_checkpoint_rejects_label_out_of_range():
    z, y = _arrays()
    y[0] = 4
    with pytest.raises(data.DataError, match=r"\[0, 4\)"):
        data.Checkpoint("c", z, y, z, y)


def test_checkpoint_rejects_class_count_mismatch():
    z1, y1 = _arrays(k=4)
    z2, y2 = _arrays(k=5)
    with pytest.raises(data.DataError, match="number of classes"):
        data.Checkpoint("c", z1, y1, z2, y2)


def test_checkpoint_rejects_wrong_label_length():
    z, y = _arrays()
    with pytest.raises(data.DataError, match="shape"):
        data.Checkpoint("c", z, y[:-1], z, y)


def test_checkpoint_rejects_fractional_labels():
    z, y = _arrays()
    y = y.astype(float)
    y[0] = 1.5
    with pytest.raises(data.DataError, match="integral"):
        data.Checkpoint("c", z, y, z, y)


# --- IO --------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path):
    cp = _cp()
    path = tmp_path / "cp__epoch001.npz"
    sha = data.save_checkpoint(path, cp)
    assert sha == data.sha256_file(path)
    back = data.load_checkpoint(path, trace="cp", epoch=1)
    assert np.array_equal(back.val_logits, cp.val_logits)
    assert np.array_equal(back.test_labels, cp.test_labels)
    assert back.trace == "cp" and back.epoch == 1
    assert back.source_sha256 == sha


def test_load_missing_keys(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, val_logits=np.zeros((3, 2)), val_labels=np.zeros(3, dtype=int))
    with pytest.raises(data.DataError, match="missing keys"):
        data.load_checkpoint(path)


def test_load_missing_file(tmp_path):
    with pytest.raises(data.DataError, match="no such"):
        data.load_checkpoint(tmp_path / "nope.npz")


def test_load_shape_expectations(tmp_path):
    path = tmp_path / "cp.npz"
    data.save_checkpoint(path, _cp(n=50, k=4))
    with pytest.raises(data.DataError, match="expected 5 classes"):
        data.load_checkpoint(path, expect_classes=5)
    with pytest.raises(data.DataError, match="expected 10 validation"):
        data.load_checkpoint(path, expect_val=10)


def test_fingerprint_is_stable_and_sensitive():
    a, b = _cp(), _cp()
    assert a.fingerprint() == b.fingerprint()
    z, y = _arrays()
    z[0, 0] += 1e-9
    c = data.Checkpoint("cp", z, y, z, y)
    assert c.fingerprint() != a.fingerprint()


# --- subsets ---------------------------------------------------------------


def test_subset_size_and_determinism():
    a = data.subset_indices(1000, 0.025, seed=7)
    b = data.subset_indices(1000, 0.025, seed=7)
    assert a.size == 25
    assert np.array_equal(a, b)
    assert np.all(np.diff(a) > 0)
    assert a.min() >= 0 and a.max() < 1000


def test_subset_full_fraction_returns_everything():
    a = data.subset_indices(50, 1.0, seed=0)
    assert np.array_equal(a, np.arange(50))


@pytest.mark.parametrize("frac", [0.0, -0.1, 1.5])
def test_subset_rejects_bad_fraction(frac):
    with pytest.raises(data.DataError):
        data.subset_indices(100, frac, seed=0)


# --- identity and discovery --------------------------------------------------


def test_parse_checkpoint_name():
    assert data.parse_checkpoint_name("mobile100__epoch007") == ("mobile100", 7)
    assert data.parse_checkpoint_name("full-data__epoch100") == ("full-data", 100)


@pytest.mark.parametrize("bad", ["cp", "cp__epoch", "cp__epochABC", "__epoch003", ""])
def test_parse_checkpoint_name_rejects_unparseable(bad):
    with pytest.raises(data.DataError):
        data.parse_checkpoint_name(bad)


def _write(path, n=50, k=4, seed=0):
    z, y = _arrays(n, k, seed)
    cp = data.Checkpoint("x", z, y, z.copy(), y.copy())
    data.save_checkpoint(path, cp)
    return cp


def test_discover_orders_by_trace_then_epoch(tmp_path):
    for name in ("b__epoch001", "a__epoch10", "a__epoch2", "a__epoch001"):
        _write(tmp_path / f"{name}.npz")

    cps = data.discover_checkpoints(tmp_path)
    got = [(c.trace, c.epoch) for c in cps]
    # Epochs compare numerically: 2 before 10, not lexicographically.
    assert got == [("a", 1), ("a", 2), ("a", 10), ("b", 1)]
    assert all(c.name.startswith(c.trace) for c in cps)


def test_discovery_is_deterministic_across_calls(tmp_path):
    for name in ("a__epoch2", "a__epoch1", "b__epoch1"):
        _write(tmp_path / f"{name}.npz")
    first = [c.fingerprint() for c in data.discover_checkpoints(tmp_path)]
    second = [c.fingerprint() for c in data.discover_checkpoints(tmp_path)]
    assert first == second


def test_discover_missing_directory(tmp_path):
    with pytest.raises(data.DataError, match="does not exist"):
        data.discover_checkpoints(tmp_path / "nope")


def test_discover_empty_directory(tmp_path):
    with pytest.raises(data.DataError, match="no files matching"):
        data.discover_checkpoints(tmp_path)


def test_discover_rejects_duplicate_trace_epoch(tmp_path):
    # Two spellings of the same identity: epoch 1 zero-padded and not.
    _write(tmp_path / "a__epoch001.npz", seed=0)
    _write(tmp_path / "a__epoch1.npz", seed=1)
    with pytest.raises(data.DataError, match="duplicate checkpoint"):
        data.discover_checkpoints(tmp_path)


def test_discover_enforces_expected_shapes(tmp_path):
    _write(tmp_path / "a__epoch001.npz", n=50, k=4)
    with pytest.raises(data.DataError, match="expected 100 classes"):
        data.discover_checkpoints(tmp_path, expect_classes=100)


def test_discover_non_strict_names(tmp_path):
    _write(tmp_path / "whatever.npz")
    (cp,) = data.discover_checkpoints(tmp_path, strict_names=False)
    assert cp.trace is None and cp.epoch is None


def test_unreadable_file_is_a_data_error(tmp_path):
    path = tmp_path / "broken.npz"
    path.write_text("not a zip")
    with pytest.raises(data.DataError, match="cannot read checkpoint"):
        data.load_checkpoint(path)


def test_extra_keys_are_tolerated(tmp_path):
    path = tmp_path / "cp__epoch001.npz"
    z, y = _arrays()
    np.savez(path, val_logits=z, val_labels=y, test_logits=z, test_labels=y, note="extra")
    cp = data.load_checkpoint(path)
    assert cp.n_classes == 4


def test_checkpoint_describe_is_json_safe():
    import json

    desc = _cp().describe()
    body = json.loads(json.dumps(desc))
    assert body["n_classes"] == 4 and body["n_val"] == 50
    assert len(body["fingerprint"]) == 64
