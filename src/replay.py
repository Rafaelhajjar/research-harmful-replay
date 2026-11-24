"""CPU reproduction of arXiv:2506.04377v1, Theorem 3.2 / Appendix C.1.

GD produces measurements; an independently propagated pinv trajectory is a
numerical reference. No analytic forgetting formula enters the measured losses.
"""
import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = ".plot-cache"

import argparse
import hashlib
import json
import platform
import shlex
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def construction(a):
    c = np.sqrt(1.0 - 2.0 * a * a)
    X = np.array([[1., 0., 0.], [a, a, c], [0., 0., 1.]], dtype=np.float64)
    star = np.array([0., c, -a]) / np.sqrt(a*a + c*c)
    return X, X @ star, star


def gradient_descent(X, y, previous, tolerance, max_steps):
    """Minimize half SSE; stop on max absolute training prediction residual."""
    w = previous.copy()
    step_size = 1.0 / np.linalg.eigvalsh(X.T @ X)[-1]
    for steps in range(max_steps + 1):
        residual = X @ w - y
        if np.max(np.abs(residual)) <= tolerance:
            return w, steps, float(np.max(np.abs(residual))), float(step_size)
        if steps < max_steps:
            w -= step_size * (X.T @ residual)
    raise RuntimeError(f"GD failed: {max_steps} steps; residual={residual}")


def nearest_solution(X, y, previous):
    # This reference starts at its OWN previous iterate, not the GD iterate.
    return previous + np.linalg.pinv(X) @ (y - X @ previous)


def task_sse(X, y, w):
    residual = X @ w - y
    return float(residual @ residual)


def run_case(T, a, method, protocol):
    started = time.perf_counter()
    X, y, star = construction(a)
    old_tasks = [[0] for _ in range(T - 2)] + [[0, 1]]
    replay = {"none": [], "x1": [0], "x2": [1], "full": [0, 1]}[method]
    tasks = old_tasks + [[2] + replay]
    w, reference = np.zeros(3), np.zeros(3)
    trace = []
    for t, indices in enumerate(tasks, start=1):
        rows, labels = X[indices], y[indices]
        previous, previous_reference = w.copy(), reference.copy()
        w, steps, residual, eta = gradient_descent(
            rows, labels, previous, protocol["gd_residual_tolerance"],
            protocol["gd_max_steps_per_task"])
        reference = nearest_solution(rows, labels, previous_reference)
        trace.append({"task": t, "row_indices": indices,
                      "initial_weights": previous.tolist(),
                      "initial_reference_weights": previous_reference.tolist(),
                      "weights": w.tolist(), "reference_weights": reference.tolist(),
                      "predictions": (rows @ w).tolist(),
                      "labels": labels.tolist(), "gradient_steps": steps,
                      "residual_inf": residual, "step_size": eta,
                      "weight_reference_error_inf": float(np.max(np.abs(w-reference)))})
    losses = [task_sse(X[idx], y[idx], w) for idx in old_tasks]
    ref_losses = [task_sse(X[idx], y[idx], reference) for idx in old_tasks]
    return {"T": T, "a": a, "method": method,
            "weights": w.tolist(), "reference_weights": reference.tolist(),
            "forgetting": float(np.mean(losses)),
            "reference_forgetting": float(np.mean(ref_losses)),
            "new_task_loss": task_sse(X[[2]], y[[2]], w),
            "reference_new_task_loss": task_sse(X[[2]], y[[2]], reference),
            "old_task_sse": losses, "reference_old_task_sse": ref_losses,
            "all_example_predictions": (X @ w).tolist(),
            "example_labels": y.tolist(), "example_rows": X.tolist(),
            "w_star": star.tolist(), "trajectory": trace,
            "gradient_steps": sum(r["gradient_steps"] for r in trace),
            "buffer_bytes": len(replay) * protocol["retained_example_bytes"],
            "elapsed_seconds": time.perf_counter() - started}


def plot_cases(cases, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    styles = {"none": ("No replay (0 B)", "o", "-"),
              "x1": ("Replay x1 (32 B)", "x", "--"),
              "x2": ("Replay x2 (32 B)", "s", "-"),
              "full": ("Full replay (64 B control)", "+", ":")}
    for method, (label, marker, linestyle) in styles.items():
        rows = [r for r in cases if r["method"] == method]
        axes[0].plot([r["T"] for r in rows], [r["forgetting"] for r in rows],
                     marker=marker, linestyle=linestyle, label=label)
        axes[1].plot([r["T"] for r in rows], [r["new_task_loss"] for r in rows],
                     marker=marker, linestyle=linestyle, label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of tasks T")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean old-task SSE")
    axes[0].set_title("Forgetting computed from GD predictions")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Final new-task SSE")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1].set_title("All methods fit the new task to tolerance")
    fig.suptitle("Published 3D construction: deterministic reproduction")
    fig.savefig(output / "forgetting.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["reproduce"], required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    a = float(1.0 / (2.0 * np.sqrt(2.0)))
    cases = [run_case(T, a, m, protocol) for T in protocol["reproduction_T"]
             for m in protocol["methods"]]
    data = {"phase": args.phase, "metadata": {
        "python": sys.version, "python_executable": sys.executable,
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "platform": platform.platform(), "seed": None, "threads": 1,
        "thread_environment": {k: os.environ[k] for k in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")},
        "backend": matplotlib.get_backend(), "mplconfigdir": os.environ["MPLCONFIGDIR"],
        "device": "cpu", "dtype": "float64", "stochastic_sampling": False,
        "command": " ".join(shlex.quote(s) for s in [sys.executable] + sys.argv),
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "source_code_sha256": sha256(__file__),
        "paper": json.loads((ROOT / "sources/paper.json").read_text()),
        "objective": "0.5 * sum squared residuals; eta=1/lambda_max(X.T@X)",
        "stopping_rule": "max(abs(X@w-y)) <= protocol.gd_residual_tolerance",
        "reference": "w_prev + pinv(X) @ (y-X@w_prev), independently propagated",
        "data_split": "No train/test split; exact deterministic training-example metric",
        "baseline_commit": "Not queried: worker prohibited from Git operations",
        "buffer_accounting": "Retained float64 examples+labels only; solver temporaries excluded"
    }, "cases": cases}
    (args.output / "measurements.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    plot_cases(cases, args.output)
    print(json.dumps({"cases": len(cases),
        "max_reference_weight_error": max(t["weight_reference_error_inf"] for c in cases for t in c["trajectory"]),
        "max_new_task_loss": max(c["new_task_loss"] for c in cases),
        "total_gradient_steps": sum(c["gradient_steps"] for c in cases)}, indent=2))


if __name__ == "__main__":
    main()
