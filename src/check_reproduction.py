"""Focused worker self-checks; not the supervisor evaluator or an independent review."""
import json
import math
from pathlib import Path

from replay import gradient_descent, nearest_solution
import numpy as np


def main():
    output = Path("artifacts")
    data = json.loads((output / "measurements.json").read_text())
    protocol = json.loads(Path("protocol.json").read_text())
    rows = data["cases"]
    expected = {(T, method) for T in protocol["reproduction_T"] for method in protocol["methods"]}
    assert len(rows) == len(expected) == 32
    assert {(r["T"], r["method"]) for r in rows} == expected
    # Reconstruct source geometry without calling the experiment constructor.
    X = np.array([[1, 0, 0], [1/math.sqrt(8), 1/math.sqrt(8), math.sqrt(3)/2], [0, 0, 1.]])
    u = np.array([0., math.sqrt(6/7), -1/math.sqrt(7)])
    y = X @ u
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1., atol=1e-15)
    np.testing.assert_allclose(y[:2], 0., atol=1e-15)
    max_error, max_residual, max_loss_error = 0., 0., 0.
    for r in rows:
        T, method = r["T"], r["method"]
        assert math.isclose(r["a"], 1/math.sqrt(8), abs_tol=1e-15)
        w, ref = np.array(r["weights"]), np.array(r["reference_weights"])
        assert np.isfinite(w).all() and np.isfinite(ref).all()
        predictions = X @ w
        old = [float(predictions[0]-y[0])**2] * (T-2)
        old += [float(np.sum((predictions[:2]-y[:2])**2))]
        f = float(np.mean(old))
        np.testing.assert_allclose(r["all_example_predictions"], predictions, atol=1e-15)
        np.testing.assert_allclose(r["old_task_sse"], old, atol=1e-15)
        assert abs(f-r["forgetting"]) < 1e-15
        assert abs(float((predictions[2]-y[2])**2)-r["new_task_loss"]) < 1e-30
        expected_f = {"none": 3/(28*(T-1)), "x1": 3/(28*(T-1)), "x2": 3/14, "full": 0.}[method]
        max_loss_error = max(max_loss_error, abs(f-expected_f))
        assert abs(f-expected_f) < protocol["checker_atol"]
        assert r["buffer_bytes"] == {"none": 0, "x1": 32, "x2": 32, "full": 64}[method]
        assert len(r["trajectory"]) == T
        assert r["gradient_steps"] == sum(t["gradient_steps"] for t in r["trajectory"])
        last_w, last_ref = np.zeros(3), np.zeros(3)
        for index, task in enumerate(r["trajectory"]):
            indices = [0] if index < T-2 else ([0, 1] if index == T-2 else [2]+{"none":[],"x1":[0],"x2":[1],"full":[0,1]}[method])
            assert task["row_indices"] == indices
            np.testing.assert_array_equal(task["initial_weights"], last_w)
            np.testing.assert_array_equal(task["initial_reference_weights"], last_ref)
            last_w, last_ref = np.array(task["weights"]), np.array(task["reference_weights"])
            error = float(np.max(np.abs(last_w-last_ref)))
            residual = float(np.max(np.abs(X[indices]@last_w-y[indices])))
            max_error, max_residual = max(max_error, error), max(max_residual, residual)
            assert error < protocol["checker_atol"]
            assert residual <= protocol["gd_residual_tolerance"]
            assert task["gradient_steps"] <= protocol["gd_max_steps_per_task"]
        assert r["new_task_loss"] <= protocol["gd_residual_tolerance"]**2
    # A separate nonzero warm-start fixture exposes solvers that silently reset
    # initialization: null-space coordinates must remain 5 and 6, not zero.
    A, b, previous = np.array([[1., 0., 0.]]), np.array([2.]), np.array([4., 5., 6.])
    warm, _, _, _ = gradient_descent(A, b, previous, 1e-12, 20000)
    np.testing.assert_allclose(warm, [2., 5., 6.], atol=1e-14)
    np.testing.assert_allclose(nearest_solution(A, b, previous), warm, atol=1e-14)
    np.testing.assert_array_equal(previous, [4., 5., 6.])
    # Audit equation 24 directly using the displayed null-space projector.
    v = np.array([1., -1., 0.])
    P = np.outer(v, v)/2
    projector_error = float(X[0] @ P @ u)  # paper alpha=u.T@w_star=1
    corrected_sse = projector_error**2
    printed_error, printed_sse = -6/28, 9/196
    np.testing.assert_allclose(projector_error, -math.sqrt(6/7)/2, atol=1e-15)
    np.testing.assert_allclose(corrected_sse, 3/14, atol=1e-15)
    assert abs(projector_error-printed_error) > .2
    by_key = {(r["T"], r["method"]): r for r in rows}
    ratios = [{"T":T, "x2_to_none":by_key[T,"x2"]["forgetting"]/by_key[T,"none"]["forgetting"]}
              for T in protocol["reproduction_T"]]
    assert all(r["x2_to_none"] > 1 for r in ratios)
    report = {"check_type":"worker self-checks; not independent supervisor validation",
              "cases_checked":len(rows), "max_trajectory_weight_error_inf":max_error,
              "max_training_residual_inf":max_residual,
              "max_forgetting_error_vs_derived_formula":max_loss_error,
              "nonzero_warm_start_fixture":"passed; null-space component preserved",
              "paper_alpha":float(u@u), "equation_24_projector_error":projector_error,
              "equation_24_printed_error":printed_error,
              "corrected_replay_coefficient":corrected_sse,
              "printed_replay_coefficient":printed_sse,
              "coefficient_ratio":corrected_sse/printed_sse,
              "measured_x2_to_none_ratios":ratios}
    (output/"research_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
