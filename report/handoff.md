# Retrieval experiment handoff

Laia set up the Slurm and CUDA workflow, prepared SciFact and nested MS MARCO passage samples, and evaluated E5 and BGE with exact search, PiPNN, and HNSW. The same saved embeddings are used by both indexes within each model. Validation picks the fastest tested setting to reach 95% recall of exact search’s top ten. The held-out test measures retrieval quality and index build time over seeds 42, 43, and 44.

| Experiment | Status |
| --- | --- |
| SciFact | Validation and six held-out runs complete. The report includes the metric audit and validation latency plot. |
| MS MARCO 100K | Validation job 231273 and all six held-out runs in job 231301 complete. Results are summarized in the report appendix. |
| MS MARCO 500K | Validation job 231347 completed on an A30 after the RTX 2070 ran out of GPU memory. The six-task held-out job 231611 was submitted under Laia’s account. |
| MS MARCO 1M | Passage sample prepared on the HPC. Embedding, validation and held-out evaluation remain. |

## Collect the 500K results first

On the HPC, check the existing job by ID. It runs independently of Laia’s laptop. Ask Laia to export the results if her home directory is inaccessible. Submit a replacement only if it is needed.

```bash
sacct -j 231611 --format=JobID%18,State,Elapsed,ExitCode
```

All six tasks (231611_0 through 231611_5) should complete with exit code 0:0. From Laia’s HPC project directory, collect the six CSV summaries along with their manifests and per-query outputs. Also copy both model folders from the validation run and the resource logs.

```bash
cd "$HOME/adnlp"
find results/msmarco_test/231611 -name summary.csv -print -exec cat {} \;
```

- Held-out outputs: `results/msmarco_test/231611/`
- Validation outputs: `results/msmarco_sweep/msmarco-500000-validation-dc02e8b65a0c4df2b15379236645bfa7/`
- Validation resource measurements: `results/msmarco_sweep/resources/231347/`

| Collection | Embedder | PiPNN beam | HNSW ef |
| --- | --- | ---: | ---: |
| 100K | E5 | 64 | 64 |
| 100K | BGE | 64 | 32 |
| 500K | E5 | 256 | 256 |
| 500K | BGE | 64 | 32 |

## Finish the experiments and report

1. Aggregate the 500K held-out metrics over the three seeds. Add means and sample standard deviations to the report. Record validation latency separately and include the actual hardware from the manifests. The 100K RTX 2070 and 500K A30 timings reflect different hardware.
2. Run the 1M validation sweep if the project schedule permits. Start from `jobs/sweep_msmarco_500k.job`, change the size and labels, and use a GPU allocation with enough memory. Preserve the same question split. Freeze the selected efforts before the held-out test. If the run cannot be completed, report the completed sizes and the limitation.
3. Complete the planned generated-answer comparison with a few examples, then update the discussion, conclusion and author contributions.

Each teammate can use their own HPC account and follow the setup instructions in the repository README. The frozen test job verifies its local sweep manifest and the input hashes. To rerun it in a new account, reproduce the sweep locally and update the test job’s validation path and selected settings to match that run.
