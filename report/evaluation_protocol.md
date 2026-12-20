# Retrieval evaluation protocol

## Questions and metrics

Evaluate each embedder separately with identical document/query vectors for Exact, PiPNN, and HNSW. Use k=10 and normalized float32 vectors with inner-product similarity. Exact search provides a vector-neighbor reference and a relevance-quality baseline.

- ANN recall@10 is the fraction of the exact top ten neighbors recovered. Tie ordering at the cutoff can change which exact IDs are chosen; report this limitation if ties occur.
- Relevance recall@10 is the fraction of all positively judged documents retrieved in the top ten. Its denominator is the number of relevant documents for that query.
- nDCG@10 uses linear relevance gains discounted by log2(rank+1), normalized by the ideal top-ten ordering. For SciFact and the current MS MARCO labels, relevance is binary.
- Macro-average each metric across the same explicitly selected queries. An empty result scores zero. Missing query text, missing judged documents, duplicate retrieved IDs, and negative/out-of-range row IDs trigger errors. Unjudged retrieved documents receive gain zero; the labels may be incomplete.

ANN fidelity and dataset relevance measure different properties. An exact vector neighbor can still be irrelevant according to human judgments. Higher is better for all three quality metrics.

## Use both datasets

1. SciFact provides the small first experiment, using all 5,183 abstracts. Run both E5 and BGE. Tune on `qrels/train.tsv`; reserve `qrels/test.tsv` for the final 300 test claims. These are scientific claims with relevant evidence abstracts. This evaluates evidence retrieval.
2. MS MARCO provides the scalability experiment on the existing nested 100K, 500K, and 1M passage samples. The 500-passage debugging set is for code checks. Natural-language questions also support the later LLM answering stage.

The MS MARCO samples contain all development-judged passages. When explicit query-ID files are absent, the evaluator sorts the judged query IDs, shuffles once with query seed 42, chooses the first 500 for validation, and the next 1,000 for test. Reuse the same query seed and sizes for every collection size and embedder. These are custom disjoint subsets of the original development pool. Supply the same full sample qrels file at every size. The exact chosen IDs are saved in each run manifest. Explicit `--query-ids` overrides this selection, so verify disjointness when providing your own files.

## Parameter selection and reporting

Start with HNSW M=32, efConstruction=200, and PiPNN's current build defaults with one replica. Treat these as initial settings. Explore search effort on validation queries using ef and beam widths of 16, 32, 64, 128, and 256. Keep build settings fixed within that sweep. Freeze the selected configuration before final test evaluation.

For a comparison at similar quality, select the fastest validation configuration reaching ANN recall@10 >= 0.95 for each method. Mark the target unreachable if a method does not reach it. Apply the selected settings to held-out test queries and report their achieved recall. Record the timing procedure and explicitly distinguish single-query latency from batched throughput. The quality evaluator records build times but does not benchmark search latency; use the benchmark script with the same embeddings and an explicitly controlled query batch and CPU thread count.

Use the first seed-42 run as a pilot. For final results, repeat graph construction with index seeds 42, 43, and 44 while keeping query selection fixed. Report mean and standard deviation. Preserve per-query scores for paired comparison of the two methods on the same queries. Hyperparameters selected on SciFact need validation on MS MARCO before claiming matched quality there.

PiPNN currently uses PyTorch GPU operations, while HNSW uses hnswlib on CPU. Record GPU model, allocated CPUs, library versions, dataset size, embedding dimension, build/search settings, and timing boundaries. Interpret timings as results for these implementations and hardware allocations. This protocol does not assume the paper's speedup will be reproduced.

## Results and checks

Each evaluator invocation creates a distinct directory under `results/evaluation/` containing `summary.csv`, `per_query.csv`, `retrieved.jsonl`, and `manifest.json`. The manifest includes selected query IDs, settings, versions, input hashes, host/GPU, and SLURM job ID. A run is complete when the manifest status is `completed`, the job exits with code zero, and the log prints the success message. Incomplete runs may retain partial output. The optional legacy `--results` CSV path must be new.

The embedding utility is Simon's implementation from `origin/evaluation`. It joins SciFact titles and abstracts and applies model-specific prefixes. Keep the model revision and corpus preprocessing fixed when preparing final embedding files, and record those choices with the experiment. Vector hashes identify the actual saved inputs used in each evaluation.

## HPC pilot

Upload the scripts and job files to the existing `~/adnlp/scripts` and `~/adnlp/jobs` directories. On the HPC, submit from `~/adnlp`, with `logs/` already created.

```bash
sbatch jobs/prepare_evaluation.job
```

Wait for `Evaluation setup completed successfully.` and a completed job with exit code zero. This CPU job installs hnswlib into the existing `.venv-gpu`, runs the small regression tests, and saves `requirements-hpc-evaluation.txt`.

Then submit one validation job as the first pilot.

```bash
sbatch jobs/evaluate_scifact.job e5 validation
```

Inspect its results before running BGE, tuning sweeps, or final tests. The GPU job embeds the SciFact corpus if its model-specific .npy file is absent, then evaluates both indexes and the exact reference. Existing vectors require the matching `_ids.json` file. Submit only one job per model at a time while embeddings are being prepared. Model/runtime compatibility and full dataset evaluation still require HPC verification.

An example for a later MS MARCO run, using already prepared corpus vectors, is below. Run through the GPU job template with resources appropriate for the selected collection.

```bash
sbatch jobs/run_python_gpu.job scripts/evaluate_scifact.py \
  --dataset msmarco --model e5 --split validation \
  --corpus-embeddings embeddings/msmarco_100000_e5.npy \
  --queries data/msmarco/samples/100000/queries.tsv \
  --qrels data/msmarco/samples/100000/qrels.tsv
```

Profile memory before scaling beyond 100K. Model embedding and graph construction resources depend on collection size and dimension. Scavenge jobs may be interrupted.

## LLM analysis

After retrieval is validated, inspect cases where retrieval differs. For SciFact, use a claim-assessment prompt grounded in the retrieved abstracts. A disagreement sample supports a targeted qualitative case study. General answer-quality estimates require a representative sample and a defined annotation rubric, with supported responses and unsupported assertions recorded separately. No LLM quality score is computed by this retrieval evaluator.


## Validation search sweep

The two initial SciFact pilots evaluated 809 validation claims and confirmed the end-to-end evaluator on the HPC. The next job, `jobs/sweep_scifact.job`, runs `scripts/sweep_scifact.py` for E5 and BGE sequentially. It reuses the saved document embeddings and builds each method's index once per model. The same 809 training claims and their vectors are reused across search settings 16, 32, 64, 128, and 256. PiPNN varies beam width; HNSW varies ef. These parameters control different algorithms and their numeric values do not imply equal computational work.

Each setting gets ten warm-up queries followed by three timed passes in reproducibly shuffled order. A timer covers one query through the common retrieval interface, including transfers and conversion to CPU IDs and scores. Embedding, scoring, and file writes are outside the timer. GPU work is synchronized. Per-query latency is the median of three measurements; selection uses the average of those medians. P50/P95 also summarize these per-query medians. Sequential QPS is derived from this mean latency and should be labelled separately from batched throughput.

For each model and method, select the lowest mean-latency setting whose mean ANN recall@10 is at least 0.95. This threshold concerns recovery of exact vector neighbors, separate from relevance recall. A tie in latency is broken by lower effort. If the threshold is unreachable, store a null selection and report it. The selected setting may achieve a different recall on held-out queries; report that achieved score when testing. Graph build settings remain fixed at this stage, and the sweep uses index seed 42. Additional index seeds remain planned for final reporting.

Run after uploading the new sweep script, updated scoring module/tests, and job file.

```bash
cd "$HOME/adnlp"
sbatch jobs/sweep_scifact.job
```

The job requests the tested desktop6 RTX 2070, two CPUs, 16 GB RAM, and up to two hours. Outputs go to a new directory under `results/search_sweep/`, with E5/BGE subfolders containing `sweep.csv`, `per_query.csv`, `retrieved.jsonl`, saved validation query vectors and IDs, `selected_settings.json`, and `manifest.json`. A top-level `completed.json` marks completion of both models. Copy the full result directory to the local project after completion. These settings are provisional until this HPC run succeeds. The test claims remain reserved for final evaluation.


## Frozen SciFact test jobs

Validation sweep `scifact-validation-c24d4a0dd7bf4071a019f2e78ad4f2b0` completed. For E5 and BGE, both PiPNN beam width and HNSW ef were selected as 32. Each choice was checked against the sweep CSV as the lowest-latency recorded setting meeting mean ANN recall@10 >= 0.95. At effort 32, E5 validation ANN recall was 0.96576 for PiPNN and 0.96959 for HNSW; BGE was 0.97540 and 0.98010. These are validation findings.

The settings are frozen in `configs/scifact_test_settings.json`. Submit `sbatch jobs/test_scifact.job` from `~/adnlp` after uploading that configuration and job. The array contains six tasks, with concurrency limited to one. Tasks 0/1/2 evaluate E5 with graph seeds 42/43/44; tasks 3/4/5 evaluate BGE with the same seeds. Each task rebuilds both indexes, uses the frozen effort settings, and evaluates all 300 test claims against exact search and relevance judgments. It checks that test IDs do not overlap the saved validation IDs and that the corpus embeddings and index/search code match validation. The validation result folder must remain at its existing HPC path.

Logs are `logs/scifact-test-ARRAY_ID_TASK_ID.out`; outputs are unique per-run directories under `results/scifact_test/`. After all six tasks finish, aggregate by model and method across the three seeds. Report achieved test recall even if it falls below the validation target. Search latency currently comes from the validation sweep; these test jobs measure quality and record single build timings. They do not add a held-out latency benchmark or repeated build-time measurements. No test results have been produced at preparation time.


## MS MARCO 100K E5 pilot

`jobs/pilot_msmarco.job` is the first larger-collection pilot. It uses the existing 100K sample on desktop6 with one RTX 2070, two CPUs, a 16 GB host-memory request, and a two-hour limit. It embeds passages with E5 in batches of 32 and verifies the 100,000 x 384 shape and saved ID order. Existing complete embeddings can be reused. New embedding output is staged in a job-specific directory before moving the vector/ID pair to `embeddings/msmarco_100000_e5.npy` and its matching ID file.

It then evaluates 500 fixed validation questions with exact search, PiPNN, and HNSW, using beam width 32 and ef 32 as initial pilot settings. The evaluator's separate 1,000-question test subset remains reserved. MS MARCO-specific parameter tuning is required before final evaluation. Results are saved under `results/msmarco_pilot/evaluation/`.

GNU time records whole-process CPU RAM high-water marks and elapsed time separately for embedding and evaluation. GPU device memory and utilization are sampled once per second to `results/msmarco_pilot/resources/JOB_ID/gpu_samples.csv`. These sampled values can miss short peaks, and the evaluation process's CPU high-water mark covers both indexes. They support resource planning and should not be presented as isolated per-index peak-memory comparisons. Availability of `/usr/bin/time` is checked before work starts. A larger-GPU allocation may be needed after profiling. No MS MARCO pilot results are available at preparation time.

### MS MARCO 100K pilot and validation sweep (16 December)

Pilot job 231272 completed successfully on desktop6 (RTX 2070, two CPU threads).
On 500 validation queries, E5 Exact achieved relevance recall@10 0.972333 and
nDCG@10 0.883647. PiPNN achieved ANN recall@10 0.9192, relevance recall
0.912333, nDCG 0.828230, and build time 8.393 s. HNSW achieved ANN recall
0.9254, relevance recall 0.930333, nDCG 0.843903, and build time 66.759 s.
These are single-seed pilot measurements, not final test results.

Embedding maximum RSS was 1,406,160 KiB (1.341 GiB). Evaluation maximum RSS
was 1,761,116 KiB (1.680 GiB). The maximum of 303 device-wide GPU samples
was 3,562 MiB (3.479 GiB). This establishes feasibility for 100K E5 on the
8 GiB GPU, not feasibility for BGE or larger samples. RSS covers the whole
process; these measurements cannot compare per-index memory. One-second
GPU sampling can miss short peaks.

Run `jobs/sweep_msmarco.job` from the HPC project root. Upload both this job
and `scripts/sweep_msmarco.py` first. The job reuses E5 vectors and prepares
BGE vectors if absent. For each model it checks vector shape and corpus ID
order, selects the same 500 validation queries as the pilot (sorted judged
IDs shuffled with seed 42), and excludes the next 1,000 held-out queries.
It builds each index once, tests efforts 32, 64, 128, 256, and returns ten
passages regardless of effort. Timing uses ten warm-up queries and three
passes, selecting the fastest mean of per-query median latencies with
ANN recall@10 >= 0.95. A method that never reaches the target receives no
selected setting; expand validation settings before any final test.

Results are in `results/msmarco_sweep/msmarco-100000-validation-*/{e5,bge}`;
resource logs are in `results/msmarco_sweep/resources/JOBID`. Runtime includes
single-query retrieval transfers, but excludes embedding and metric calculation.
PiPNN runs on GPU and HNSW on CPU. This sweep applies to 100K only; evaluate
and document recall at larger sizes before deciding whether to retune per size.
Do not use the held-out test queries to choose settings. These custom samples
retain judged passages and do not represent official full-collection scores.
