# First pilot: harmful replay reproduced in the recorded toy setting

Run `r-60324db9dd08412f` completed on 2026-11-24. The frozen supervisor checker
accepted all 32 prescribed cases. It checked final weights against independent scalar
algebra, recomputed losses from predictions, checked new-task fit, memory accounting,
and coverage. Worker GD and separately propagated pseudoinverse outputs differed by
at most 5.43e-12. This is a deterministic numerical replication, not a new algorithm,
held-out benchmark, or formal proof.

| Task count T | No replay | Replay x1 (32 B) | Replay x2 (32 B) | x2 / none |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.1071428571 | 0.1071428571 | 0.2142857143 | 2 |
| 8 | 0.0153061224 | 0.0153061224 | 0.2142857143 | 14 |
| 128 | 0.0008436445 | 0.0008436445 | 0.2142857143 | 254 |

Values are mean OLD-TASK SSE, with the paper's task weighting. Replaying x2 repairs
its own error by introducing error on x1, which occurs in every old task. Replaying
x1 leaves the no-replay result unchanged. Full replay reaches numerical zero, using
64 B of retained data instead of 32 B; it is an unmatched-memory control. Every method
fits the new task, with maximum new-task SSE 9.29e-25.

## Source audit

For the protocol's unit teacher, the displayed projector gives replay loss 3/14,
whereas pinned arXiv v1 Appendix C.1, Eq. 24 and the following sentence, print 9/196.
GD, a separate numerical reference, and the supervisor's scalar algebra agree on 3/14.
This apparent arithmetic discrepancy preserves the positive-constant versus vanishing
qualitative result; it does not refute the harmful-replay theorem.

An additional source-fidelity caveat remains: Assumption 2.2 prints membership of w*
in the UNION of individual task row spans. Our chosen w*=u is in their combined span,
but not in an individual task row span. If that union is intended literally, this pilot
does not satisfy that extra membership clause. A follow-up using w*=e3, which is in the
last task's row span, should precede a claim of full printed-assumption fidelity.
The measured loss comparison under the recorded protocol is unaffected. Do not promote
this pilot into certification of every paper assumption.

## Budget and unfinished work

One worker start used 310.88 seconds of runner-managed execution. The worker reported
806,029 input tokens, of which 734,720 were cached, plus 12,830 output tokens:
818,859 raw input+output tokens, or 84,139 uncached-input+output tokens. These are
telemetry counts, not a measured subscription percentage, price, or charged-credit total.

The raw 100,000-token threshold was crossed inside the single turn. The next-start
gate now blocks further workers. No limit was raised or reset. Geometry and old-data-only
selection stages were not run. The pilot's numerical loop itself was small; source
inspection, implementation, and checking dominated the agent session.

Read [the worker analysis](results/reproduction/analysis.md),
[supervisor verdict](results/reproduction/supervisor-check.json),
[measurements](results/reproduction/measurements.json), and
[workflow findings](WORKFLOW_FINDINGS.md). The exported evidence has a SHA-256 manifest;
raw model event logs remain in the original local run.
