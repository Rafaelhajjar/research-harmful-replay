# Workflow findings from the first real run

## Confirmed useful behavior

The worker independently implemented and executed gradient descent and a separate
nearest-solution reference. The frozen supervisor checked raw results instead of
trusting the worker's interpretation. All 32 grid cells, source code, prediction traces,
commands, environment versions, and retained-data costs were preserved. The paper's
printed coefficient was questioned rather than forced into the measurements.

## Token guard is not a hard subscription cap

One Codex turn reported 818,859 raw tokens against a 100,000-token stop threshold.
734,720 tokens were cached inputs. The runner only received the final usage event at
turn completion, so it could not stop the turn at 100,000. It did block subsequent
workers. The existing documentation disclosed that limitation; the pilot demonstrates
that the overshoot can be large. Do not describe this as a hard token or account quota cap.

Before larger autonomous runs, use substantially smaller tasks/turns or implement
supported per-request metering and interruption. Neither change guarantees an exact
subscription percentage: provider accounting depends on model and cache/speed treatment.
No further research-worker calls, budget increases, or quota estimates were made for this pilot. The supervising chat is outside this prototype ledger.

## Worktree-local budget display

The worker ran status/budget commands from its isolated worktree. In v1.1.0 those
commands opened a fresh local database and could misleadingly display unused allowance;
parallel initial reads also caused a transient database-lock error. The supervisor's
actual budget enforcement remained in the canonical project and was not reset.

The template now supplies RESEARCH_SUPERVISOR_ROOT to workers. Worker status, budget,
and report commands read the canonical ledger. Worker CLI mutations and nested worker
starts are refused. An integration test verifies the parent invocation is visible from
inside a worker and that no new worktree budget database is created. Running turns
are displayed separately from stopped runs with unknown token usage.

## Research protocol fidelity

Numerical agreement does not certify every assumption in a paper. The independent
review identified a literal union-of-spans membership caveat for the chosen teacher
(see FINDINGS.md). Record source assumptions explicitly when preparing the next task.
The correction and follow-up remain proposals; no new experiment was launched after
the token stop threshold was exceeded.
