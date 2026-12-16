"""Стенд верификации, оценки оптимизаций и замеров производительности для ЛР9."""

import argparse
import csv
import json
from pathlib import Path

from mpi4py import MPI
import numpy as np

from src.ros1_parallel import solve_ros1_parallel
from src.ros1_sequential import (
    solve_explicit_reference,
    solve_ros1_sequential_basic,
    solve_ros1_sequential_optimized,
)


def append_rows(csv_path, fieldnames, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def measure_mpi(comm, fn, warmup_fn, repeats=3):
    comm.Barrier()
    warmup_fn()
    comm.Barrier()

    times = []
    last_res = None
    for _ in range(repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        last_res = fn()
        comm.Barrier()
        dt = MPI.Wtime() - t0
        max_dt = comm.reduce(dt, op=MPI.MAX, root=0)
        if comm.Get_rank() == 0:
            times.append(float(max_dt))
    return times, last_res


def run_verify(cfg, results_dir, comm):
    """Проверка точности параллельной ROS1, сравнение с явной схемой ЛР8 и эффект оптимизации."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    a, b, t_0, T = float(cfg["a"]), float(cfg["b"]), float(cfg["t_0"]), float(cfg["T"])
    eps = 10.0 ** float(cfg["eps_power"])
    alpha = float(cfg["alpha"])

    vc = cfg["verify_case"]
    N_v, M_v = int(vc["N"]), int(vc["M"])
    oc = cfg["opt_compare_case"]
    N_o, M_o, rep_o = int(oc["N"]), int(oc["M"]), int(oc["repeats"])

    if size == 1:
        # 1. Сохраняем срезы эволюции ROS1 и сравниваем с явной схемой ЛР8
        t0 = MPI.Wtime()
        x, u_ros1, hist_t, hist_u = solve_ros1_sequential_optimized(
            N_v, M_v, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha,
            snapshots=int(vc["snapshots"]),
        )
        t_ros1 = MPI.Wtime() - t0

        M_exp = int(vc["explicit_M"])
        t0 = MPI.Wtime()
        _, u_exp = solve_explicit_reference(N_v, M_exp, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps)
        t_exp = MPI.Wtime() - t0

        diff_exp = float(np.max(np.abs(u_ros1 - u_exp)))
        results_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            results_dir / "ros1_snapshots.npz",
            x=x, t=hist_t, u=hist_u, u_explicit=u_exp,
        )

        # Проверка совпадения базовой и оптимизированной последовательной ROS1
        _, u_basic = solve_ros1_sequential_basic(N_v, M_v, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha)
        diff_basic = float(np.max(np.abs(u_ros1 - u_basic)))

        append_rows(
            results_dir / "lab9_vs_explicit.csv",
            ["N", "T", "ros1_M", "ros1_ms", "explicit_M", "explicit_ms", "max_diff_ros1_vs_exp", "max_diff_opt_vs_basic"],
            [
                {
                    "N": N_v, "T": T, "ros1_M": M_v, "ros1_ms": f"{t_ros1*1000:.3f}",
                    "explicit_M": M_exp, "explicit_ms": f"{t_exp*1000:.3f}",
                    "max_diff_ros1_vs_exp": f"{diff_exp:.3e}",
                    "max_diff_opt_vs_basic": f"{diff_basic:.3e}",
                }
            ],
        )
        print(
            f"[VERIFY p=1] ROS1 (N={N_v}, M={M_v}): {t_ros1*1000:.2f} ms vs Explicit (M={M_exp}): {t_exp*1000:.2f} ms | "
            f"diff={diff_exp:.2e} | opt_vs_basic={diff_basic:.2e}",
            flush=True,
        )

        # 2. Замер ускорения от оптимизации (seq_basic vs seq_opt) на N=2000, M=200
        t_b, _ = measure_mpi(
            comm,
            lambda: solve_ros1_sequential_basic(N_o, M_o, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha),
            lambda: solve_ros1_sequential_basic(N_o, 10, a_dom=a, b_dom=b, t_0=t_0, T=0.1, eps=eps, alpha=alpha),
            repeats=rep_o,
        )
        t_o, _ = measure_mpi(
            comm,
            lambda: solve_ros1_sequential_optimized(N_o, M_o, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha),
            lambda: solve_ros1_sequential_optimized(N_o, 10, a_dom=a, b_dom=b, t_0=t_0, T=0.1, eps=eps, alpha=alpha),
            repeats=rep_o,
        )
        append_rows(
            results_dir / "lab9_optimization.csv",
            ["N", "M", "processes", "basic_sec", "opt_sec", "opt_speedup"],
            [
                {
                    "N": N_o, "M": M_o, "processes": 1,
                    "basic_sec": f"{np.median(t_b):.6f}",
                    "opt_sec": f"{np.median(t_o):.6f}",
                    "opt_speedup": f"{np.median(t_b) / np.median(t_o):.2f}",
                }
            ],
        )
        print(
            f"[OPT p= 1] N={N_o}, M={M_o}: basic={np.median(t_b):.4f} s vs opt={np.median(t_o):.4f} s "
            f"({np.median(t_b)/np.median(t_o):.2f}x)",
            flush=True,
        )
    else:
        # Проверка точности параллельной ROS1 (basic и opt) на N=200, M=300
        u_par_o, rc_o = solve_ros1_parallel(
            N_v, M_v, comm, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha, optimized=True
        )
        u_par_b, rc_b = solve_ros1_parallel(
            N_v, M_v, comm, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha, optimized=False
        )
        u_o_list = comm.gather(u_par_o if rc_o == 0 else None, root=0)
        u_b_list = comm.gather(u_par_b if rc_b == 0 else None, root=0)

        if rank == 0:
            _, u_ref = solve_ros1_sequential_optimized(
                N_v, M_v, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha
            )
            u_o_arr = next(x for x in u_o_list if x is not None)
            u_b_arr = next(x for x in u_b_list if x is not None)
            err_o = float(np.max(np.abs(u_o_arr - u_ref)))
            err_b = float(np.max(np.abs(u_b_arr - u_ref)))
            append_rows(
                results_dir / "lab9_verification.csv",
                ["N", "M", "processes", "max_diff_par_basic", "max_diff_par_opt"],
                [
                    {
                        "N": N_v, "M": M_v, "processes": size,
                        "max_diff_par_basic": f"{err_b:.3e}",
                        "max_diff_par_opt": f"{err_o:.3e}",
                    }
                ],
            )
            print(
                f"[VERIFY p={size:2d}] max diff vs seq (N={N_v}, M={M_v}): basic={err_b:.2e}, opt={err_o:.2e}",
                flush=True,
            )

        # Замер эффекта оптимизации на параллельной версии (N=2000, M=200)
        t_b, _ = measure_mpi(
            comm,
            lambda: solve_ros1_parallel(N_o, M_o, comm, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha, optimized=False),
            lambda: solve_ros1_parallel(N_o, 10, comm, a_dom=a, b_dom=b, t_0=t_0, T=0.1, eps=eps, alpha=alpha, optimized=False),
            repeats=rep_o,
        )
        t_o, _ = measure_mpi(
            comm,
            lambda: solve_ros1_parallel(N_o, M_o, comm, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha, optimized=True),
            lambda: solve_ros1_parallel(N_o, 10, comm, a_dom=a, b_dom=b, t_0=t_0, T=0.1, eps=eps, alpha=alpha, optimized=True),
            repeats=rep_o,
        )
        if rank == 0:
            append_rows(
                results_dir / "lab9_optimization.csv",
                ["N", "M", "processes", "basic_sec", "opt_sec", "opt_speedup"],
                [
                    {
                        "N": N_o, "M": M_o, "processes": size,
                        "basic_sec": f"{np.median(t_b):.6f}",
                        "opt_sec": f"{np.median(t_o):.6f}",
                        "opt_speedup": f"{np.median(t_b) / np.median(t_o):.2f}",
                    }
                ],
            )
            print(
                f"[OPT p={size:2d}] N={N_o}, M={M_o}: basic={np.median(t_b):.4f} s vs opt={np.median(t_o):.4f} s "
                f"({np.median(t_b)/np.median(t_o):.2f}x)",
                flush=True,
            )


def run_benchmarks(cfg, results_dir, comm):
    """Замеры производительности на основном наборе лекции (20000x5000) и дополнительных сетках."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    a, b, t_0, T = float(cfg["a"]), float(cfg["b"]), float(cfg["t_0"]), float(cfg["T"])
    eps = 10.0 ** float(cfg["eps_power"])
    alpha = float(cfg["alpha"])

    agg_rows = []
    raw_rows = []

    for case_name, bc in cfg["benchmarks"].items():
        N = int(bc["N"])
        M = int(bc["M"])
        repeats = int(bc["repeats"])
        w_steps = int(bc["warmup_steps"])
        T_warm = T * (w_steps / M)

        if size == 1:
            var_name = "seq_opt"
            fn = lambda N=N, M=M: solve_ros1_sequential_optimized(
                N, M, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha
            )
            w_fn = lambda N=N, w=w_steps, Tw=T_warm: solve_ros1_sequential_optimized(
                N, w, a_dom=a, b_dom=b, t_0=t_0, T=Tw, eps=eps, alpha=alpha
            )
        else:
            var_name = "par_opt"
            fn = lambda N=N, M=M: solve_ros1_parallel(
                N, M, comm, a_dom=a, b_dom=b, t_0=t_0, T=T, eps=eps, alpha=alpha, optimized=True
            )
            w_fn = lambda N=N, w=w_steps, Tw=T_warm: solve_ros1_parallel(
                N, w, comm, a_dom=a, b_dom=b, t_0=t_0, T=Tw, eps=eps, alpha=alpha, optimized=True
            )

        times, _ = measure_mpi(comm, fn, w_fn, repeats=repeats)
        if rank == 0:
            for idx, tv in enumerate(times, start=1):
                raw_rows.append(
                    {
                        "case": case_name, "N": N, "M": M, "processes": size,
                        "variant": var_name, "run": idx, "time_sec": f"{tv:.6f}",
                    }
                )
            agg_rows.append(
                {
                    "case": case_name, "N": N, "M": M, "processes": size,
                    "variant": var_name,
                    "median_sec": f"{np.median(times):.6f}",
                    "mean_sec": f"{np.mean(times):.6f}",
                    "std_sec": f"{np.std(times):.6f}",
                    "min_sec": f"{np.min(times):.6f}",
                }
            )
            print(
                f"[BENCH] case={case_name:7s} (N={N:5d}, M={M:4d}) p={size:2d} {var_name:7s}: "
                f"median={np.median(times):8.4f} s (std={np.std(times):.4f} s)",
                flush=True,
            )

    if rank == 0:
        append_rows(
            results_dir / "lab9_raw.csv",
            ["case", "N", "M", "processes", "variant", "run", "time_sec"],
            raw_rows,
        )
        append_rows(
            results_dir / "lab9_performance.csv",
            ["case", "N", "M", "processes", "variant", "median_sec", "mean_sec", "std_sec", "min_sec"],
            agg_rows,
        )


def main():
    parser = argparse.ArgumentParser(description="Стенд ЛР9: неявная схема ROS1.")
    parser.add_argument("--config", default="configs/lab9.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--mode", choices=["verify", "benchmark"], required=True)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    results_dir = Path(args.results_dir)

    if args.mode == "verify":
        run_verify(cfg, results_dir, comm)
    else:
        run_benchmarks(cfg, results_dir, comm)


if __name__ == "__main__":
    main()
