# PiPNN and HNSW for RAG retrieval

## Current status

SciFact and MS MARCO downloads, MS MARCO verification, and sample creation succeeded on Laia's HPC account. The GPU-compatible environment installation also succeeded. Both E5 and BGE passed the GPU/model checks on desktop6 (RTX 2070) in job `204793`. The log confirmed finite, normalized CUDA vectors with dimensions 384 and 768. Dataset retrieval quality still needs evaluation. Cancel the older queued check `204789` if it is still pending.

## Connect and upload

Use Terminal SSH for HPC access. Submit installations, downloads, data processing, and model execution through SLURM. The course slides prohibit VS Code Remote SSH on the main login node.

Replace `YOUR_USER` with your own ITU username. Run from this repository's root.

```bash
ssh YOUR_USER@hpc.itu.dk 'mkdir -p "$HOME/adnlp/jobs" "$HOME/adnlp/scripts" "$HOME/adnlp/logs" "$HOME/adnlp/data" "$HOME/adnlp/embeddings" "$HOME/tmp"'
scp jobs/*.job YOUR_USER@hpc.itu.dk:adnlp/jobs/
scp scripts/*.py YOUR_USER@hpc.itu.dk:adnlp/scripts/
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
```

The `cn14` overrides keep the original CPU scripts on the node where their `Anaconda3/2024.06-1` module worked. `cn18` provides `Anaconda3/2024.02-1`. The original `.venv` cannot run on `cn18`; GPU jobs use `.venv-gpu`. The same `.venv-gpu` was successfully used on `desktop6`, which is now the default for the check and Python job template. `scavenge` jobs may be interrupted; save progress for longer experiments. This desktop is a tested starting point for small runs. Profile resources before large experiments. Confirm node/module availability if the cluster configuration changes. `jobs/install.job` is the earlier CPU installation script; the workflow above uses `install_gpu.job` for model execution.

## Monitor jobs

Replace `JOB_ID` with the returned number and `LOG_FILE` with its file under `logs/`.

```bash
squeue -u "$USER"
sacct -j JOB_ID --starttime=2026-11-29 --format=JobID,State,Elapsed,ExitCode
tail -n 25 logs/LOG_FILE
```

Use a suitable start date for the job being inspected. `PD (Priority)` means queued, `R` means running. Success requires `COMPLETED`, exit code `0:0`, and the script's success message. Logs appear when jobs start. SSH disconnection does not stop submitted jobs. Cancel a job with `scancel JOB_ID`.

## Data and access

Each group member uses their own HPC account and runs the setup scripts to create their own data and environment under `~/adnlp`. Laia's existing copy is under `/home/s25266/adnlp/data/`. Uploading scripts to Git provides the instructions for recreating the data and environment.

- `data/scifact/` contains the corpus, queries, and relevance judgments.
- `data/msmarco/` contains the compressed passage/query archives and dev judgments.
- `data/msmarco/samples/` contains `debug_500`, `100000`, `500000`, and `1000000`.
- Each sample has `collection.tsv` (passage ID, text), `queries.tsv` (query ID, text), and `qrels.tsv` (query ID, iteration, passage ID, relevance). There are no headers.

Sampling uses seed 42. The debugging set has 500 passages and 100 queries. Scaling sets share 55,578 development queries and retain all their judged passages; the 100K set is contained in 500K, which is contained in 1M. Choose a smaller fixed query subset if needed and reserve tuning queries separately. These custom subset scores should be reported with their subset sizes. `metadata.json` records the sampling choices. Existing sample outputs are protected from overwriting.

## Embedders

| Model | Dimensions | Query prefix | Passage prefix |
| --- | --- | --- | --- |
| `intfloat/e5-small-v2` | 384 | `query: ` | `passage: ` |
| `BAAI/bge-base-en-v1.5` | 768 | `Represent this sentence for searching relevant passages: ` | Empty |

Both models have a 512-token input limit. Normalize vectors. Within each model experiment, supply identical vectors, similarity measures, and text preprocessing to PiPNN and HNSW. The GPU check demonstrates execution; relative retrieval quality requires dataset evaluation.

GPU model downloads are cached in `~/adnlp/cache/huggingface`. Installed GPU package versions are saved on HPC in `requirements-hpc-gpu.txt`. The repository's `requirements-hpc.txt` records the earlier CPU environment.

Commit scripts, instructions, and version records. Exclude datasets, environments (`.venv` and `.venv-gpu`), caches, logs, embeddings, and incomplete sampling directories from Git.

## Run your own Python script

Upload your Python file to `~/adnlp/scripts/`, then submit from `~/adnlp` on the HPC.

```bash
sbatch jobs/run_python_gpu.job scripts/your_script.py --your-argument value
```

Replace the script path and arguments with your actual program. The template activates `.venv-gpu`, requests one RTX 2070 on desktop6, and writes `logs/python-JOB_ID.out`. The template passed Bash syntax checking; its activation and GPU settings match the successful model check. It has not yet run a colleague's program. Do not reinstall libraries for every run. Compare PiPNN and HNSW using the same hardware allocation within each experiment.

To copy the GPU environment version record to this repository, run on your Mac from the project root (replace `YOUR_USER`).

```bash
scp YOUR_USER@hpc.itu.dk:adnlp/requirements-hpc-gpu.txt .
```
