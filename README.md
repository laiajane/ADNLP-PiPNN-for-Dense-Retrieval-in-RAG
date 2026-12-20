# PiPNN and HNSW for RAG retrieval

PiPNN and HNSW are compared using E5 and BGE embeddings on SciFact and nested MS MARCO samples of 100K, 500K, and 1M passages. At 1M, GPU PiPNN built its indexes about 14 times faster than two-thread CPU HNSW. HNSW had lower single-query latency in validation. Both methods recovered over 95% of the exact top ten on average at every tested size. See the [report](report/main.tex) for the full metrics and hardware limitations.

## Results

| Experiment | Results |
| --- | --- |
| SciFact | [Test summary](results/scifact_summary/summary.csv), [six held-out runs](results/scifact_test), [validation sweep](results/search_sweep) |
| MS MARCO 100K | The [report appendix](report/main.tex) records held-out results from job 231301 and validation selections from job 231273. [Pilot results](results/msmarco_pilot) are archived separately. |
| MS MARCO 500K | [Test summary](results/msmarco_summary_500k/test_summary.csv), [job 232816](results/msmarco_test/232816), [validation sweep](results/msmarco_sweep_500k) |
| MS MARCO 1M | [Job 232951](results/msmarco_test/232951), [validation sweep](results/msmarco_sweep_1m) |
| SciFact generated answers | [E5](results/scifact_llm/e5-seed42.json) and [BGE](results/scifact_llm/bge-seed42.json) paired responses and supplied abstracts |

The [evaluation protocol](report/evaluation_protocol.md) describes the setup and metric checks.

## Connect and upload

Use Terminal SSH for HPC access. Submit installations, downloads, data processing, and model execution through SLURM. The course slides prohibit VS Code Remote SSH on the main login node.

Replace `YOUR_USER` with your own ITU username. Run from this repository's root.

```bash
ssh YOUR_USER@hpc.itu.dk 'mkdir -p "$HOME/adnlp/jobs" "$HOME/adnlp/scripts" "$HOME/adnlp/configs" "$HOME/adnlp/logs" "$HOME/adnlp/data" "$HOME/adnlp/embeddings" "$HOME/tmp"'
scp jobs/*.job YOUR_USER@hpc.itu.dk:adnlp/jobs/
scp scripts/*.py YOUR_USER@hpc.itu.dk:adnlp/scripts/
scp configs/*.json YOUR_USER@hpc.itu.dk:adnlp/configs/
ssh -o ServerAliveInterval=30 YOUR_USER@hpc.itu.dk
```

On the HPC, submit all jobs from `~/adnlp`. The `logs` folder must exist before submission. Each submission returns a job ID. Wait for successful completion before running a dependent step. Submit each step once.

## Scripts and order

| Script | Purpose and success message |
| --- | --- |
| `jobs/setup.job` | Downloads and extracts SciFact and creates the original CPU `.venv`. Ends with `Setup and SciFact download completed.` |
| `jobs/download_msmarco.job` | Downloads passage collection, query archive, and dev judgments. Archives remain compressed. Ends with `MS MARCO downloads completed.` |
| `jobs/verify_msmarco.job` | Checks formats, 8,841,823 passages, and judgment references. Ends with `MS MARCO verification completed.` |
| `jobs/sample_msmarco.job` | Runs `scripts/sample_msmarco.py` to create reproducible subsets. Ends with `Sampling completed` and the output path. |
| `jobs/install_gpu.job` | Creates `.venv-gpu` and installs libraries on `cn18` using a CPU allocation. Ends with successful imports and `No broken requirements found.` |
| `jobs/check_gpu.job` | Requests one RTX 2070 GPU on `desktop6`, downloads/caches E5 and BGE, and checks example vectors. Ends with `GPU and both embedder checks completed successfully.` |
| `scripts/retrieve.py` | Shared helpers that embed one question with the right prefix and run a top k search against a PiPNN index or an hnswlib index, returning the same passage id and score pairs for either one. Run directly with `python scripts/retrieve.py`, it performs a synthetic self check with no network access and prints the top results from both index types if hnswlib is installed. |
| `scripts/embed_corpus.py` | Embeds a corpus or query file with E5 small or BGE base, picks the passage or query prefix from the kind flag, and writes a npy embeddings file plus a matching ids json file in file order. Ends with `Embedding completed successfully.` |
| `scripts/evaluate_scifact.py` | Evaluates exact search, PiPNN, and HNSW for SciFact or MS MARCO and saves the metrics, retrieved IDs, and a run manifest. Ends with `Evaluation completed successfully.` |
| `scripts/inspect_scifact_disagreements.py` | Builds the same two SciFact indexes, finds test queries where only one index retrieves a relevant passage, samples a handful of them, and asks `HuggingFaceTB/SmolLM2-1.7B-Instruct` to answer each one grounded first in PiPNN's passages and then in HNSW's passages, saving both answers to a json file for reading. Ends with `Disagreement inspection completed successfully.` |

For a fresh account, use the following order, waiting between dependent steps.

```bash
cd "$HOME/adnlp"
sbatch --nodelist=cn14 jobs/setup.job
# Wait for setup to complete successfully.
sbatch --nodelist=cn14 jobs/download_msmarco.job
# Wait for download to complete successfully.
sbatch --nodelist=cn14 jobs/verify_msmarco.job
# Wait for verification to complete successfully.
sbatch --nodelist=cn14 jobs/sample_msmarco.job
# Wait for sampling to complete successfully.
sbatch jobs/install_gpu.job
# Wait for installation to complete successfully.
sbatch jobs/check_gpu.job
# Before running the evaluations, install hnswlib and run the metric tests.
sbatch jobs/prepare_evaluation.job
```

The `cn14` overrides keep the original CPU scripts on the node where their `Anaconda3/2024.06-1` module worked. `cn18` provides `Anaconda3/2024.02-1`. The original `.venv` cannot run on `cn18`; GPU jobs use `.venv-gpu`. The same `.venv-gpu` was successfully used on `desktop6`, which is now the default for the check and Python job template. `scavenge` jobs may be interrupted; save progress for longer experiments. This desktop is a tested starting point for small runs. Profile resources before large experiments. Confirm node/module availability if the cluster configuration changes. `jobs/install.job` is the earlier CPU installation script; the workflow above uses `install_gpu.job` for model execution.

## Monitor jobs

Replace `JOB_ID` with the returned number and `LOG_FILE` with its file under `logs/`.

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
tail -n 25 logs/LOG_FILE
```

`PD (Priority)` means queued, `R` means running. Success requires `COMPLETED`, exit code `0:0`, and the script's success message. Logs appear when jobs start. SSH disconnection does not stop submitted jobs. Cancel a job with `scancel JOB_ID`.

## Data and access

Each group member uses their own HPC account and runs the setup scripts to create their own data and environment under `~/adnlp`. Laia's existing copy is under `/home/s25266/adnlp/data/`. Uploading scripts to Git provides the instructions for recreating the data and environment.

- `data/scifact/` contains the corpus, queries, and relevance judgments.
- `data/msmarco/` contains the compressed passage/query archives and dev judgments.
- `data/msmarco/samples/` contains `debug_500`, `100000`, `500000`, and `1000000`.
- Each sample has `collection.tsv` (passage ID, text), `queries.tsv` (query ID, text), and `qrels.tsv` (query ID, iteration, passage ID, relevance). There are no headers.

Sampling uses seed 42. The debugging set has 500 passages and 100 queries. Scaling sets share 55,578 development queries and retain all their judged passages; the 100K set is contained in 500K, which is contained in 1M. The reported MS MARCO experiments use fixed, disjoint subsets of 500 validation questions and 1,000 test questions across all three corpus sizes. These custom subset scores should be reported with their subset sizes. `metadata.json` records the sampling choices. Existing sample outputs are protected from overwriting.

## Embedders

| Model | Dimensions | Query prefix | Passage prefix |
| --- | --- | --- | --- |
| `intfloat/e5-small-v2` | 384 | `query: ` | `passage: ` |
| `BAAI/bge-base-en-v1.5` | 768 | `Represent this sentence for searching relevant passages: ` | Empty |

Both models have a 512-token input limit. Normalize vectors. Within each model experiment, supply identical vectors, similarity measures, and text preprocessing to PiPNN and HNSW. The GPU check verifies that both models produce normalized CUDA vectors.

GPU model downloads are cached in `~/adnlp/cache/huggingface`. Installed GPU package versions are saved on HPC in `requirements-hpc-gpu.txt`. The repository's `requirements-hpc.txt` records the earlier CPU environment.

Commit scripts, instructions, and version records. Exclude datasets, environments (`.venv` and `.venv-gpu`), caches, logs, embeddings, and incomplete sampling directories from Git.

## Reproduce the report experiments

Run the jobs from your HPC project root. The evaluators use the same normalized corpus vectors for both retrieval methods within each embedder.

| Experiment | Entry point |
| --- | --- |
| SciFact corpus embeddings | Run `jobs/evaluate_scifact.job e5 validation` and `jobs/evaluate_scifact.job bge validation` through `sbatch`. |
| SciFact validation and held-out test | Run `jobs/sweep_scifact.job`, then use `jobs/test_scifact.job` with the frozen settings in `configs/scifact_test_settings.json`. |
| MS MARCO validation | Use `jobs/sweep_msmarco.job`, `jobs/sweep_msmarco_500k.job`, or `jobs/sweep_msmarco_1m.job`. Each prepares its corpus embeddings and tunes the search on 500 questions. |
| MS MARCO held-out tests | `jobs/test_msmarco_100k.job` and `jobs/test_msmarco_500k.job` verify the corresponding validation outputs. For a fresh sweep, update the validation path and frozen settings to match that run. Reproduce the 1M test with `scripts/evaluate_scifact.py --dataset msmarco` using the settings and query IDs in the archived [job 232951 manifests](results/msmarco_test/232951). |

SciFact used effort 32 for both methods and embedders. The MS MARCO settings below were frozen before the held-out runs with graph seeds 42, 43, and 44.

| Size | Embedder | PiPNN beam | HNSW ef |
| --- | --- | ---: | ---: |
| 100K | E5 | 64 | 64 |
| 100K | BGE | 64 | 32 |
| 500K | E5 | 256 | 256 |
| 500K | BGE | 64 | 32 |
| 1M | E5 | 512 | 256 |
| 1M | BGE | 64 | 32 |

The RTX 2070 ran out of GPU memory building the 500K PiPNN index. The recorded 500K and 1M experiments used an A30. For the 500K sweep, override the default desktop allocation with `sbatch --nodelist=cn18 --gres=gpu:a30:1 jobs/sweep_msmarco_500k.job` or set the node and GPU directives to an equivalent allocation.

### SciFact generated responses

Once both SciFact embedding files are present, run the paired generation experiment on the HPC:

```bash
mkdir -p results/scifact_llm
for model in e5 bge; do
  sbatch jobs/run_python_gpu.job scripts/inspect_scifact_disagreements.py \
    --model "$model" --beam-width 32 --ef 32 --seed 42 --sample-size 5 \
    --output "results/scifact_llm/$model-seed42.json"
done
```

Each run looks for claims where only one retriever found a judged-relevant abstract. It saves answers generated by SmolLM2 with each retriever's abstracts as context. These selected cases illustrate evidence use and generation errors.

## Run your own Python script

Upload your Python file to `~/adnlp/scripts/`, then submit from `~/adnlp` on the HPC.

```bash
sbatch jobs/run_python_gpu.job scripts/your_script.py --your-argument value
```

Replace the script path and arguments with your actual program. The template activates `.venv-gpu`, requests one RTX 2070 on desktop6, and writes `logs/python-JOB_ID.out`. The template passed Bash syntax checking; its activation and GPU settings match the successful model check. Do not reinstall libraries for every run. Compare PiPNN and HNSW using the same hardware allocation within each experiment.

To copy the GPU environment version record to this repository, run on your Mac from the project root (replace `YOUR_USER`).

```bash
scp YOUR_USER@hpc.itu.dk:adnlp/requirements-hpc-gpu.txt .
```
