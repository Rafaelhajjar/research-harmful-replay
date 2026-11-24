# Harmful replay: reproduction and coefficient audit

## Question and scope

Does final-task replay of x2 increase mean old-task SSE in the published 3D
construction? This reproduces Mahdaviyeh et al., *Replay Can Provably Increase
Forgetting*, arXiv:2506.04377v1, Theorem 3.2 and Appendix C.1, not a novel result.
Source URL: https://arxiv.org/pdf/2506.04377v1. The local PDF hash matches
`sources/paper.json`; see `source_audit.json` for the path, hash and pages inspected.
No source was fetched over the network.

## Method and meaningful comparison

The protocol was read before execution and left unchanged. Only `reproduce` ran:
T in {2,3,4,8,16,32,64,128}, four methods, 32 float64 cases. Geometry and selection
experiments were not run. Let g=1/(2 sqrt(2)) denote protocol geometry `a` and let
c=sqrt(1-2g^2). Examples are x1=e1, x2=(g,g,c), x3=e3. The unit target is
u=w*=(0,sqrt(6/7),-1/sqrt(7)); labels are computed as X @ w*. Old labels are zero
up to floating-point arithmetic. The first T-2 tasks contain x1, task T-1 contains
x1,x2, and task T contains x3 plus the chosen replay rows. T=2 has just the latter
two tasks. Start w=0; all old tasks are already fitted at this initialization.

Each task calls actual NumPy gradient descent, starting from the previous task's
iterate. Objective is half SSE, gradient X.T @ (X @ w-y), step size
1/lambda_max(X.T @ X), with maximum absolute training residual <=1e-12 and at most
20,000 steps per task. Zero-step old tasks are valid converged solves, not a
substituted final solution. A separate trajectory applies
w_ref <- w_ref + pinv(X) @ (y-X @ w_ref), preserving its own previous iterate's
null-space component. It never uses GD weights as its initialization.

The primary metric is the mean over the T-1 original old tasks of their SSE.
Task T-1 has two rows; its SSE is not divided by two. The new-task loss is SSE on
x3 alone, excluding replay rows. All measured losses are computed from final
predictions and labels. Analytic formulas below appear only in derivation and
worker self-checks, never in the measurement loss calculation.

Memory: none=0 B, x1=x2=32 B, full=64 B for retained float64 vectors and labels.
The matched-memory comparison is x1 versus x2. Full replay uses twice their
retained-example budget and is an unmatched-memory control; no replay is a
zero-memory baseline. Solver temporaries, diagnostic trajectories and output
storage are excluded from retained-example bytes; this is not peak RAM.

## Measurements

| T | None | Replay x1 | Replay x2 | Full replay (64 B) |
| --- | --- | --- | --- | --- |
| 2 | 0.107142857143 | 0.107142857143 | 0.214285714283 | 1.12396589938e-24 |
| 3 | 0.0535714285714 | 0.0535714285714 | 0.214285714283 | 6.32224793362e-25 |
| 4 | 0.0357142857143 | 0.0357142857143 | 0.214285714283 | 4.68311091355e-25 |
| 8 | 0.015306122449 | 0.015306122449 | 0.214285714283 | 2.80981146205e-25 |
| 16 | 0.00714285714286 | 0.00714285714286 | 0.214285714283 | 2.06049168145e-25 |
| 32 | 0.00345622119816 | 0.00345622119816 | 0.214285714283 | 1.72208919989e-25 |
| 64 | 0.00170068027211 | 0.00170068027211 | 0.214285714283 | 1.56094516105e-25 |
| 128 | 0.000843644544432 | 0.000843644544432 | 0.214285714283 | 1.48227641768e-25 |

Replay x2 has forgetting approximately 0.214285714283 for every tested T, while
no replay and replay x1 decrease from 0.107142857143 (T=2) to 0.000843644544432
(T=128). Measured x2/no-replay ratios run from 1.999999999978 to 253.999999997210.
Replay x1 is benign but gives no improvement over no replay in this construction.
Full replay fits all examples to numerical tolerance; it is not a fair one-example
memory competitor. No method sacrifices the new task at the prespecified tolerance.

GD executed 8,912 updates across all cases. Maximum new-task SSE is
9.28345839101385e-25. Maximum task-training residual is 9.91706716746421e-13.
Maximum GD/reference coordinate difference across all task iterates is
5.428435478904703e-12, within the protocol's 1e-8 comparison tolerance.
`measurements.json` contains raw weights, separately propagated reference weights,
per-task initial and final weights, predictions, labels, step counts, residuals,
old-task SSE values, memory accounting and measured elapsed times.

## Appendix C.1 coefficient audit (separate from the qualitative conclusion)

The paper uses `a := u.T @ w*`, which is not protocol geometry `a`. Call the
paper's amplitude alpha here; alpha=1 exactly for our chosen unit w*=u.
For d=3, W in the paper is empty, so this is its construction directly.

Before the final task the iterate is zero. Without replay the final weight is
(0,0,-1/sqrt(7)). Only x2 contributes old loss: its residual is
-sqrt(3)/(2 sqrt(7)), yielding F_none=3/[28(T-1)]. Replaying x1 leaves this
solution unchanged. This agrees with the paper's Eq. 23 for alpha=1.

With x2 replay, x3 fixes w3=-1/sqrt(7) and x2 fixes
w1+w2=sqrt(6/7). The nearest feasible solution from zero is
w=(sqrt(6/7)/2, sqrt(6/7)/2, -1/sqrt(7)). The x2 residual is zero and the x1
squared residual is 3/14. Since x1 occurs once in every old task,
F_x2=3/14, independent of T. The ratio F_x2/F_none is 2(T-1).

In the paper's displayed projector notation,
P_replay=(e1-e2)(e1-e2).T/2. Therefore

    x1.T @ P_replay @ u * alpha = -sqrt(6/7)/2 * alpha,
    squared value = (3/14) * alpha^2.

The projector expression is the negative of the prediction residual under
w-w*=-P_replay u; its sign does not affect SSE. Printed Eq. 24 instead gives
-6/28 * alpha, then squares that to report (9/196) * alpha^2. Visual inspection
of printed page 17 confirms those are fractions without the required square root.
The corrected SSE coefficient 3/14=0.214285714286 is 14/3 times the printed
9/196=0.0459183673469. The matrix calculation in `research_checks.json` agrees
with the GD predictions. The printed coefficient is not reproduced, and it has
not been forced into the implementation.

This is an arithmetic discrepancy in evaluating the displayed projector, not a
loss-normalization repair. Changing optimization from SSE to half SSE cannot
change its converged solution. Within-task averaging is prohibited by the
protocol and would change no-replay's two-row task as well; it does not justify
the printed projector equality. Nevertheless both the printed and corrected
replay coefficients are positive constants while no-replay forgetting scales as
1/(T-1), so this discrepancy does not overturn the theorem's qualitative
worst-case conclusion. The corrected coefficient also makes harmful replay
visible at every tested T, including T=2 and T=3.

## Worker checks, provenance and limitations

`commands.txt` records the exact experiment and focused-check commands. Code is
`src/replay.py` with `--phase reproduce --output artifacts`;
`src/check_reproduction.py` performs worker self-checks only. These checks cover
all grid cells, task ordering, warm starts, every training residual, agreement
with the independently propagated numerical reference, recomputation of losses
from source geometry and raw predictions, retained bytes, derived coefficients,
and a nonzero-initialization fixture showing null-space preservation. Maximum
measured forgetting discrepancy from the derived formulas is
2.354172412566413e-12. The plot was visually inspected for legibility and coverage.
No supervisor evaluator was inspected, imported or run. No independent review or
checker verdict is claimed; `result.json` is the worker's interpretation only.

Python 3.13.5, NumPy 2.2.6, Matplotlib 3.10.6; CPU float64, deterministic, no seed
or sampling. Thread environment variables are all set to one, with Agg and
MPLCONFIGDIR=.plot-cache. `environment.txt` records NumPy runtime information;
it does not expose a measured BLAS thread count. The first plot run emitted a
Fontconfig cache-directory warning; Matplotlib built its local cache and the
PNG was produced and visually reviewed successfully. No dependency installation,
network, GPU, cloud, paid fallback, extra agents, Git operations, framework tests
or demo were used. Framework, evaluators, protocol, execution policy and budget
were not edited. The budget command was retried after an initial concurrent
status/budget read returned `database is locked`; the sequential check succeeded
with no stop reasons. No budget or usage-ledger reset/reconciliation was done.

This deterministic constructed training-task metric has no confidence interval,
held-out generalization, statistical inference, novel algorithm, or finite-grid
proof of an asymptotic theorem. Full replay's final system is square/full-rank,
so it is only a control beyond the individually underdetermined original tasks.
The toy alone cannot establish the broader question's old-data-only selection
rule; neither selection nor the geometry sweep is part of this task. The
coefficient interpretation concerns the pinned v1 source, not other versions.
