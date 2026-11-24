"""Frozen scalar-algebra checker, independent of worker NumPy/gradient-descent code."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PAPER_A = 1 / (2 * math.sqrt(2))


def expected(a, method):
    c = math.sqrt(1 - 2*a*a)
    norm = math.sqrt(a*a+c*c)
    u2, u3 = c/norm, -a/norm
    if method in ("none", "x1"):
        return [0., 0., u3]
    if method == "x2":
        return [u2/2, u2/2, u3]
    if method == "full":
        return [0., u2, u3]
    raise ValueError("Unknown method")


def losses(w, a, T):
    c = math.sqrt(1-2*a*a)
    u3 = -a/math.sqrt(a*a+c*c)
    e1 = w[0]
    e2 = a*w[0] + a*w[1] + c*w[2]
    return e1*e1 + e2*e2/(T-1), (w[2]-u3)**2


def check(folder, task):
    protocol = json.loads((ROOT / "protocol.json").read_text())
    phase = task["phase"]
    if phase not in ("reproduce", "geometry"):
        raise ValueError("Unsupported phase")
    data = json.loads((folder / "measurements.json").read_text())
    if data["phase"] != phase:
        raise ValueError("Wrong phase")
    for field in ("python", "numpy", "platform", "threads", "seed"):
        if field not in data["metadata"]:
            raise ValueError("Missing environment metadata")
    if data["metadata"]["threads"] != 1:
        raise ValueError("The CPU pilot uses one BLAS thread")
    Ts = protocol["reproduction_T"] if phase == "reproduce" else protocol["geometry_T"]
    aa = [PAPER_A] if phase == "reproduce" else protocol["geometry_a"]
    needed = {(T, round(a, 12), m) for T in Ts for a in aa for m in protocol["methods"]}
    seen, worst = set(), 0.
    atol = protocol["checker_atol"]
    for row in data["cases"]:
        T, a, method = row["T"], row["a"], row["method"]
        key = (T, round(a, 12), method)
        if key not in needed or key in seen:
            raise ValueError("Unexpected or duplicated case")
        seen.add(key)
        target = expected(a, method)
        for field in ("weights", "reference_weights"):
            values = row[field]
            if len(values) != 3 or any(not math.isfinite(x) for x in values):
                raise ValueError("Invalid weight vector")
            error = max(abs(x-y) for x,y in zip(values,target))
            worst = max(worst, error)
            if error > atol:
                raise ValueError(f"{key}: {field} disagrees with independent algebra by {error}")
        f, new = losses(row["weights"], a, T)
        if not math.isfinite(row["forgetting"]) or abs(row["forgetting"]-f) > atol:
            raise ValueError("Reported forgetting disagrees with raw predictions")
        if not math.isfinite(row["new_task_loss"]) or abs(row["new_task_loss"]-new) > atol or new > atol:
            raise ValueError("New task was not fitted or its loss was misreported")
        target_f, _ = losses(target,a,T)
        if abs(f-target_f) > atol:
            raise ValueError("Wrong old-task loss")
        expected_bytes = 0 if method == "none" else (64 if method == "full" else 32)
        if row["buffer_bytes"] != expected_bytes:
            raise ValueError("Wrong retained-memory accounting")
        if not isinstance(row["gradient_steps"], int) or not 0 < row["gradient_steps"] <= T*20000:
            raise ValueError("Missing actual gradient-descent step count")
        if not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0:
            raise ValueError("Invalid elapsed time")
    if seen != needed:
        raise ValueError(f"Missing {len(needed-seen)} prespecified cases")
    for name in ("forgetting.png", "analysis.md"):
        if not (folder / name).is_file() or (folder / name).stat().st_size == 0:
            raise ValueError(f"Missing deliverable: {name}")
    return {"phase": phase, "checked_cases": len(seen), "max_weight_abs_error": worst,
            "check": "scalar algebra, raw prediction losses, case coverage, new-task fit, memory accounting"}


if __name__ == "__main__":
    try:
        print(json.dumps(check(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
