"""
Author: Ani Bidzinashvili
Self-test for harness.py. Run it in Colab or locally with: python test_harness.py
Uses a temporary folder, so it never touches real results/ or predictions/.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import harness


def test_ece_perfectly_calibrated():
    rng = np.random.default_rng(0)
    y_prob = np.full(10000, 0.7)
    y_true = (rng.random(10000) < 0.7).astype(int)
    assert harness.ece(y_true, y_prob) < 0.02


def test_ece_overconfident():
    y_prob = np.full(1000, 0.9)
    y_true = np.array([1, 0] * 500)  # only 50% positive
    assert abs(harness.ece(y_true, y_prob) - 0.4) < 1e-9


def test_ece_prob_exactly_one():
    # prob == 1.0 must fall in the last bin, not crash
    assert harness.ece([1, 1, 0], [1.0, 1.0, 1.0]) >= 0.0


def test_auc_values():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = harness.compute_metrics(y_true, perfect)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    inverted = 1 - perfect
    assert harness.compute_metrics(y_true, inverted)["roc_auc"] == 0.0


def test_single_class_gives_nan_auc():
    m = harness.compute_metrics([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"]) and not np.isnan(m["ece"])


def test_bad_inputs_raise():
    for bad in [
        lambda: harness.compute_metrics([0, 1], [0.5]),  # length mismatch
        lambda: harness.compute_metrics([0, 2], [0.5, 0.5]),  # label not 0/1
        lambda: harness.compute_metrics([0, 1], [-2.0, 3.0]),  # logits, not probabilities
        lambda: harness.compute_metrics([0, 1], [np.nan, 0.5]),  # NaN
    ]:
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_bad_names_raise():
    with tempfile.TemporaryDirectory() as d:
        for kwargs in [
            dict(model="rf", dataset="hiv", split="random", seed=0),  # wrong dataset name
            dict(model="rf", dataset="bace", split="scaf", seed=0),  # wrong split name
            dict(model="r f", dataset="bace", split="random", seed=0),  # bad model name
        ]:
            try:
                harness.log_results(metrics={"roc_auc": 0.5}, results_dir=d, **kwargs)
            except ValueError:
                continue
            raise AssertionError("expected ValueError")


def _fake_fn_factory(quality):
    def fn(seed):
        rng = np.random.default_rng(seed)
        y = (rng.random(500) < 0.2).astype(int)
        p = np.clip(0.2 + quality * (y - 0.2) + rng.normal(0, 0.15, 500), 0, 1)
        return {"y_true": y, "y_prob": p, "test_idx": np.arange(500) + 1000, "y_std": rng.random(500) * 0.1}

    return fn


def test_run_seeds_logs_and_overwrites():
    with tempfile.TemporaryDirectory() as d:
        res, pred = Path(d) / "results", Path(d) / "predictions"
        for _ in range(2):  # run twice: must NOT duplicate rows
            out = harness.run_seeds(
                "rf", _fake_fn_factory(0.8), "bace", "random", results_dir=res, pred_dir=pred, verbose=False
            )
        assert len(out) == 3
        df = pd.read_csv(res / "rf.csv")
        assert list(df.columns) == harness.COLUMNS
        assert len(df) == 3 * 3  # 3 seeds x 3 metrics
        assert set(df["metric"]) == set(harness.METRICS)
        # predictions saved and loadable, with extras
        f = pred / "rf__bace__random__seed1.npz"
        assert f.exists()
        with np.load(f) as z:  # closed again right away (an open handle blocks cleanup on Windows)
            assert set(z.files) == {"y_true", "y_prob", "test_idx", "y_std"}
            assert z["test_idx"][0] == 1000


def test_official_split_uses_seed_zero_only():
    """Protect the fixed official split's one-seed evaluation rule."""
    with tempfile.TemporaryDirectory() as d:
        res, pred = Path(d) / "results", Path(d) / "predictions"
        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.9, 0.2, 0.8])

        out = harness.run_seeds(
            "rf",
            lambda seed: {"y_true": y, "y_prob": p, "test_idx": np.arange(4)},
            "bace",
            "scaffold_official",
            results_dir=res,
            pred_dir=pred,
            verbose=False,
        )
        assert list(out["seed"]) == [0]
        assert harness.seeds_for_split("scaffold_official") == (0,)

        try:
            harness.log_results(
                "rf", "bace", "scaffold_official", 1,
                {"roc_auc": 0.5}, res,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("official split must reject seeds 1 and 2")


def test_summary_and_gap():
    with tempfile.TemporaryDirectory() as d:
        res, pred = Path(d) / "results", Path(d) / "predictions"
        harness.run_seeds("rf", _fake_fn_factory(0.9), "bace", "random", results_dir=res, pred_dir=pred, verbose=False)
        harness.run_seeds("rf", _fake_fn_factory(0.4), "bace", "scaffold", results_dir=res, pred_dir=pred, verbose=False)
        harness.run_seeds("ffn", _fake_fn_factory(0.7), "bace", "random", results_dir=res, pred_dir=pred, verbose=False)
        allr = harness.load_results(res)
        assert set(allr["model"]) == {"rf", "ffn"}  # two models, two files, combined
        s = harness.summarize(res)
        assert (s["n_seeds"] == 3).all()
        g = harness.scaffold_gap("roc_auc", res)
        rf_gap = g[(g["model"] == "rf") & (g["dataset"] == "bace")]["gap"].iloc[0]
        assert rf_gap > 0  # random split is easier than scaffold in this fake setup


def test_prediction_integrity_and_analysis_csv_filtering():
    with tempfile.TemporaryDirectory() as d:
        res, pred = Path(d) / "results", Path(d) / "predictions"
        res.mkdir()
        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.9, 0.2, 0.8])
        harness.save_predictions("rf", "bace", "random", 0, y, p,
                                 test_idx=np.arange(4), pred_dir=pred,
                                 y_std=np.full(4, 0.1))
        try:
            harness.save_predictions("rf", "bace", "random", 0, y, p,
                                     pred_dir=pred, y_std=np.zeros(3))
        except ValueError:
            pass
        else:
            raise AssertionError("wrong-length extra prediction should fail")
        pd.DataFrame([{"model": "rf", "bin": "low", "value": 0.1}]).to_csv(
            res / "familiarity.csv", index=False
        )
        assert harness.load_results(res).empty


# ---------------- lock, write order, naming (new) ----------------
def _lock_worker(args):
    """Runs in a separate process: logs two result sets into the SAME results file."""
    results_dir, seed = args
    import harness as h  # fresh import inside the worker process

    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.4, 0.6])
    for split in ("random", "scaffold"):
        h.log_results("shared_model", "bace", split, seed, h.compute_metrics(y, p), results_dir)
    return seed


def test_concurrent_processes_lose_no_rows():
    import multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        n_proc = 8
        # "spawn" is how Windows starts processes, so this exercises the strictest case everywhere
        with mp.get_context("spawn").Pool(4) as pool:
            pool.map(_lock_worker, [(d, s) for s in range(n_proc)])
        df = pd.read_csv(Path(d) / "shared_model.csv")
        assert len(df) == n_proc * 2 * len(harness.METRICS), f"rows were lost: {len(df)}"
        assert not df.duplicated(["dataset", "split", "seed", "metric"]).any()
        assert not (Path(d) / "shared_model.csv.lock.d").exists()  # the lock is always released


def test_lock_released_after_error_and_stale_lock_is_removed():
    with tempfile.TemporaryDirectory() as d:
        lock = Path(d) / "x.csv.lock"
        try:
            with harness._exclusive_file_lock(lock):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert not Path(str(lock) + ".d").exists()  # released even though the body failed
        # a lock left behind by a killed run: old enough -> removed and replaced
        import os, time

        stale = Path(str(lock) + ".d")
        stale.mkdir()
        old = time.time() - 3600
        os.utime(stale, (old, old))
        with harness._exclusive_file_lock(lock, timeout=5):
            pass
        # a FRESH lock held by someone else is respected: we time out with a clear message
        fresh = Path(str(lock) + ".d")
        fresh.mkdir()
        try:
            with harness._exclusive_file_lock(lock, timeout=0.3):
                raise AssertionError("should not get the lock")
        except TimeoutError as e:
            assert "delete that directory" in str(e)
        fresh.rmdir()


def test_no_result_rows_without_predictions_and_double_underscore_names():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    with tempfile.TemporaryDirectory() as d:
        res, pred = Path(d) / "results", Path(d) / "predictions"
        try:  # a wrong-length extra array is rejected ...
            harness.evaluate_and_log("rf", "bace", "random", 0, y, p, results_dir=res, pred_dir=pred, y_std=np.zeros(3))
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
        assert not (res / "rf.csv").exists()  # ... and no result row was written for it
        assert not list(pred.glob("*.npz")) if pred.exists() else True
        for bad in ("rf__ens", "a b", "x/y"):
            try:
                harness.log_results(bad, "bace", "random", 0, {"roc_auc": 0.5}, res)
            except ValueError:
                continue
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_load_predictions_returns_plain_arrays_not_open_files():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    with tempfile.TemporaryDirectory() as d:
        pred = Path(d)
        harness.save_predictions("rf", "bace", "random", 0, y, p, np.arange(4), pred, y_std=np.full(4, 0.1))
        z = harness.load_predictions("rf", "bace", "random", 0, pred)
        assert isinstance(z, dict) and set(z) == {"y_true", "y_prob", "test_idx", "y_std"}
        (pred / "rf__bace__random__seed0.npz").unlink()  # deleting works at once: no handle was left open


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
