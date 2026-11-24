# research-harmful-replay

At a fixed replay-memory budget, when does revisiting old examples increase forgetting, and can old-data-only selection reduce the harm without sacrificing the new task?

Independent question project created from [Rafaelhajjar/research](https://github.com/Rafaelhajjar/research)
at template commit `c70f08cae3e2dd398f0bff88101b26eb58957515`.

Read [the research brief](QUESTION.md), [the frozen protocol](protocol.json), and
[the budget](budget.json). The experiment starts by reproducing Appendix C.1 of
[Replay Can Provably Increase Forgetting](https://arxiv.org/abs/2506.04377).

The pilot has three potential stages: reproduction, geometry characterization, and an
old-data-only replay selection comparison. Later stages require a passing earlier result
and remaining budget. Published coefficients are checked separately from the theorem's
qualitative conclusion. This is a small deterministic study, not a novelty claim.

Execution is user-authorized within 45 minutes, three worker starts, and a 100,000 reported
token stop threshold. Inspect `python3 research.py budget` for the current allowance.
Runtime evidence remains local by default; selected checked results will be committed
under `results/` after review. See [the workflow](docs/usage.md) for operating details.
