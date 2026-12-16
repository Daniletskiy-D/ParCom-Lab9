"""Построение графиков для отчёта по ЛР9 (неявная схема ROS1)."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_solution(npz_path, out_path):
    if not npz_path.exists():
        return
    data = np.load(npz_path)
    x = data["x"]
    t = data["t"]
    u = data["u"]
    u_exp = data["u_explicit"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    idxs = np.linspace(0, len(t) - 1, 6, dtype=int)
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, len(idxs)))
    for idx, col in zip(idxs, cols):
        axes[0].plot(x, u[idx], color=col, linewidth=1.8, label=f"ROS1 t = {t[idx]:.2f}")
    axes[0].plot(x[::5], u_exp[::5], "ro", markersize=3.5, alpha=0.8, label="Явная (ЛР8) t = 2.00")
    axes[0].set_xlabel("Координата x")
    axes[0].set_ylabel("u(x, t)")
    axes[0].set_title("Эволюция решения ROS1 и сверка с явной схемой", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="best", fontsize=8)

    im = axes[1].imshow(
        u,
        aspect="auto",
        origin="lower",
        extent=[float(x[0]), float(x[-1]), float(t[0]), float(t[-1])],
        cmap="RdBu_r",
    )
    cbar = fig.colorbar(im, ax=axes[1])
    cbar.set_label("u(x, t)")
    axes[1].set_xlabel("Координата x")
    axes[1].set_ylabel("Время t")
    axes[1].set_title("Тепловая карта решения ROS1 (N=200, M=300)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_performance(perf_rows, opt_rows, out_path):
    if not perf_rows:
        return

    cases = [
        ("lecture", "Основной набор: N = 20 000, M = 5 000", "o-", "#1b9e77"),
        ("large_N", "Крупная сетка: N = 40 000, M = 1 000", "s-", "#7570b3"),
        ("small_N", "Малая сетка: N = 2 000, M = 5 000", "^--", "#d95f02"),
    ]
    all_p = sorted({int(r["processes"]) for r in perf_rows})
    p_arr = np.array(all_p, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    for c_key, label, style, color in cases:
        c_rows = sorted(
            [r for r in perf_rows if r["case"] == c_key],
            key=lambda x: int(x["processes"]),
        )
        if not c_rows:
            continue
        ps = np.array([int(r["processes"]) for r in c_rows])
        ts = np.array([float(r["median_sec"]) for r in c_rows])
        ss = ts[0] / ts
        es = (ss / ps) * 100.0

        axes[0].plot(ps, ts, style, color=color, linewidth=1.9, label=label)
        axes[1].plot(ps, ss, style, color=color, linewidth=1.9, label=label)
        axes[2].plot(ps, es, style, color=color, linewidth=1.9, label=label)

    # Теоретическая граница для параллельной прогонки (8p/17 при p >= 2)
    p_par = np.array([p for p in all_p if p >= 2], dtype=float)
    axes[1].plot(p_par, (8.0 / 17.0) * p_par, "k--", linewidth=1.5, alpha=0.75, label="Теория прогонки (~8p/17)")
    axes[1].plot(p_arr, p_arr, "k:", alpha=0.4, label="Идеал S = p")
    axes[2].axhline((8.0 / 17.0) * 100.0, color="k", linestyle="--", alpha=0.7, label="Теор. предел (~47,1%)")

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Время выполнения, с (лог. шкала)")
    axes[1].set_ylabel("Ускорение S(p) = T(1) / T(p)")
    axes[2].set_ylabel("Эффективность E(p) = S(p) / p, %")

    for ax, ttl in zip(axes, ["Время выполнения", "Ускорение S(p)", "Параллельная эффективность E(p)"]):
        ax.set_xscale("log", base=2)
        ax.set_xticks(all_p)
        ax.set_xticklabels([str(p) for p in all_p])
        ax.set_xlabel("Число процессов MPI (p)")
        ax.set_title(ttl, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Масштабируемость параллельной неявной схемы ROS1 при различных N и M",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)

    # Отдельный график эффекта оптимизаций (базовая vs оптимизированная)
    if opt_rows:
        o_sorted = sorted(opt_rows, key=lambda x: int(x["processes"]))
        ps = [int(r["processes"]) for r in o_sorted]
        tb = [float(r["basic_sec"]) for r in o_sorted]
        to = [float(r["opt_sec"]) for r in o_sorted]
        x_idx = np.arange(len(ps))
        w = 0.35

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.bar(x_idx - w / 2, tb, w, color="#fc8d62", label="Базовая (циклы Python + NumPy-прогонка)")
        ax.bar(x_idx + w / 2, to, w, color="#66c2a5", label="Оптимизированная (векторизация + списки)")
        for i, (b_val, o_val) in enumerate(zip(tb, to)):
            ax.text(i + w / 2, o_val, f"{b_val/o_val:.1f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x_idx)
        ax.set_xticklabels([f"p = {p}" for p in ps])
        ax.set_ylabel("Время выполнения, с")
        ax.set_title("Эффект оптимизации ROS1 (N = 2 000, M = 200)", fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(Path("images/optimization_effect.png"))
        plt.close(fig)


def main():
    results_dir = Path("results")
    images_dir = Path("images")
    images_dir.mkdir(parents=True, exist_ok=True)

    plot_solution(results_dir / "ros1_snapshots.npz", images_dir / "ros1_solution.png")
    plot_performance(
        read_csv(results_dir / "lab9_performance.csv"),
        read_csv(results_dir / "lab9_optimization.csv"),
        images_dir / "ros1_performance.png",
    )
    print("Графики сохранены в images/: ros1_solution.png, ros1_performance.png, optimization_effect.png")


if __name__ == "__main__":
    main()
