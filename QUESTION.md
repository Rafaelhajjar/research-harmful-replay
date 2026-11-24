# Research question

At a fixed replay-memory budget, when does revisiting old examples increase forgetting, and can old-data-only selection reduce the harm without sacrificing the new task?

## Motivation and existing knowledge

Reproduce the three-dimensional worst-case construction in Mahdaviyeh et al.,
"Replay Can Provably Increase Forgetting", arXiv:2506.04377v1, Theorem 3.2 and Appendix C.1.
This is a replication and workflow pilot, not an established novel research contribution.
Source: https://arxiv.org/pdf/2506.04377v1 (printed pages 16-17).

## Hypotheses and alternatives

H1: replaying x2 at the final task increases the old-task loss relative to no replay
for the published construction. H0 alternatives: an implementation error, a different
loss normalization, insufficient optimizer convergence, or a wrong published coefficient.
The published appendix's numerical coefficient must be audited separately from its
asymptotic conclusion. Do not force the implementation to match a printed number.

## Evaluation protocol

Use protocol.json. In R^3 let x1=e1, x3=e3, x2=(a,a,sqrt(1-2a^2)), initially
a=1/(2 sqrt(2)). Choose w*=(0,c,-a)/sqrt(a^2+c^2), c=sqrt(1-2a^2).
All labels are x dot w*. Start w=0. Tasks 1 through T-2 contain x1;
task T-1 contains x1,x2; task T contains x3. Replay occurs only at the final task.
Evaluate mean over OLD TASKS of task SSE (not per-row MSE).

Compare no replay, replay x1, replay x2 (one retained example), and full replay
(two retained examples; an unmatched-memory upper control). Solve each task by actual
gradient descent to convergence from the previous iterate; independently compare a
nearest-solution pseudoinverse computation. The supervisor independently checks raw
weights and losses against algebra for this specific construction.

No private data, GPUs, cloud jobs, model training, extra agents, or dependency downloads.
NumPy 2.2.6 and Matplotlib 3.10.6 are already installed in the recorded interpreter.
This deterministic toy has no sampling confidence interval. Do not claim test-set
generalization or a new continual-learning algorithm from its results.

## Decisions and stopping conditions

The user authorized the pilot on 2026-11-24, with 45 minutes cumulative worker/evaluator
execution, at most three worker starts (retries count), 15 minutes per task, and a
100,000 reported-token stop threshold. Do not raise or reset the budget. Stop on a failed
evaluator, unknown usage, or exhausted allowance. Review and deliberately merge code
between tasks; worker branches do not merge themselves.

First reproduce. If it passes and budget remains, characterize a prespecified geometry
sweep. Then, if affordable, compare an old-data-only selection rule with uniform random
one-example replay. Future-task information is not available to the selector.
