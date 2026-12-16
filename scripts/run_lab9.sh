#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PRTE_MCA_rmaps_default_mapping_policy=":OVERSUBSCRIBE"
export OMPI_MCA_rmaps_base_oversubscribe=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

rm -f results/*.csv results/*.npz
mkdir -p results images

echo "=== 1. Верификация ROS1, сверка с явной схемой ЛР8 и оценка оптимизаций ==="
for P in 1 2 4 8 16; do
    mpiexec -n "$P" python -m src.benchmark_lab9 --config configs/lab9.json --mode verify
done

echo "=== 2. Основные замеры производительности (вкл. N=20000, M=5000) на p = 1, 2, 4, 8, 16 ==="
for P in 1 2 4 8 16; do
    echo "--- Запуск на p=$P ---"
    mpiexec -n "$P" python -m src.benchmark_lab9 --config configs/lab9.json --mode benchmark
done

echo "=== 3. Построение графиков ==="
python scripts/plot_lab9.py

echo "=== Готово! Таблицы в results/, графики в images/ ==="
