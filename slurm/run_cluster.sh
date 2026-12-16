#!/usr/bin/env bash
#SBATCH --job-name=parcom-lab9
#SBATCH --output=results/slurm_%j.out
#SBATCH --error=results/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR"

cd "$SLURM_SUBMIT_DIR"
mkdir -p results images

for P in 1 2 4 8 16; do
    srun --mpi=pmix -n "$P" python -m src.benchmark_lab9 --config configs/lab9.json --mode verify
    srun --mpi=pmix -n "$P" python -m src.benchmark_lab9 --config configs/lab9.json --mode benchmark
done

python scripts/plot_lab9.py
