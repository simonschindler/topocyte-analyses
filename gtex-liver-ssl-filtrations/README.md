# gtex-liver-ssl-filtrations

**Closed 2026-12-02 (negative result):** no null passed the null-validity gate, so no filtration was trained. See
[`RESULT.md`](RESULT.md).

Self-supervised filtration learning on liver, a shallow pass (Simon, 2026-12-02). Spec:
[`docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md`](../docs/superpowers/specs/2026-12-02-ssl-filtrations-design.md);
plan: [`docs/superpowers/plans/2026-12-02-ssl-filtrations.md`](../docs/superpowers/plans/2026-12-02-ssl-filtrations.md).

Question: can Graph Filtration Learning, trained without labels to tell real slides from the same tiles rearranged,
find filtrations whose topology describes how liver microenvironments are arranged?

Code of `../gtex-liver-topo-gnn` is imported read-only (`ssl_config.py` puts it on the path); its venv runs everything.
All compute through Slurm; tests with `sbatch --wait run_tests.sbatch <test file>`.

| Step | Command |
|---|---|
| dev-slide graphs | `sbatch build_graphs.sbatch` |
| null-validity gate (all nulls, or the ones named) | `sbatch gate.sbatch [block disk iaaft]` |
