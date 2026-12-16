"""Часть 2 ЛР9: параллельная реализация неявной схемы ROS1 на декартовой топологии MPI."""

from mpi4py import MPI
import numpy as np

from src.ros1_problem import build_internal_partition, u_init, u_left, u_right
from src.ros1_sequential import thomas_sequential_optimized


def parallel_tridiagonal_matrix_algorithm(
    local_a, local_b, local_c, local_d, comm_cart, left_nbr, right_nbr,
    red_all_buf, y_pairs_buf, local_y_buf, optimized=True
):
    """
    Параллельный метод прогонки (алгоритм разбиения Ванга) на одномерной декартовой топологии:
      1. Локальный прямой ход (обнуление поддиагонали + заполнение граничного столбца e).
      2. Локальный обратный ход (обнуление наддиагонали для строк 0 .. m-3).
      3. Обмен верхней граничной строкой через Sendrecv (без дедлоков).
      4. Сбор редуцированной трёхдиагональной системы размера p на процессе 0, её решение и Scatter.
      5. Восстановление локальных компонент вектора w_1.
    """
    rank = comm_cart.Get_rank()
    size = comm_cart.Get_size()
    m = len(local_d)

    if size == 1:
        return thomas_sequential_optimized(local_a, local_b, local_c, local_d)

    if optimized:
        la = local_a.tolist()
        lb = local_b.tolist()
        lc = local_c.tolist()
        ld = local_d.tolist()
        f_last = lc[m - 1] if rank < size - 1 else 0.0

        if rank == 0:
            # На процессе 0 столбец e == 0, экономим 25% вычислений
            for i in range(1, m):
                w = la[i] / lb[i - 1]
                lb[i] -= w * lc[i - 1]
                ld[i] -= w * ld[i - 1]
            for i in range(m - 3, -1, -1):
                w = lc[i] / lb[i + 1]
                ld[i] -= w * ld[i + 1]
                lc[i] = -w * lc[i + 1]
            le = None
            le0 = 0.0
            le_last = 0.0
        else:
            le = [0.0] * m
            le[0] = la[0]
            for i in range(1, m):
                w = la[i] / lb[i - 1]
                lb[i] -= w * lc[i - 1]
                ld[i] -= w * ld[i - 1]
                le[i] = -w * le[i - 1]
            for i in range(m - 3, -1, -1):
                w = lc[i] / lb[i + 1]
                ld[i] -= w * ld[i + 1]
                le[i] -= w * le[i + 1]
                lc[i] = -w * lc[i + 1]
            le0 = le[0]
            le_last = le[m - 1]
    else:
        # Базовая версия на массивах NumPy
        la = local_a.copy()
        lb = local_b.copy()
        lc = local_c.copy()
        ld = local_d.copy()
        le = np.zeros(m, dtype=np.float64)
        if rank > 0:
            le[0] = la[0]
        f_last = float(lc[m - 1]) if rank < size - 1 else 0.0

        for i in range(1, m):
            w = la[i] / lb[i - 1]
            lb[i] -= w * lc[i - 1]
            ld[i] -= w * ld[i - 1]
            le[i] -= w * le[i - 1]
        for i in range(m - 3, -1, -1):
            w = lc[i] / lb[i + 1]
            ld[i] -= w * ld[i + 1]
            le[i] -= w * le[i + 1]
            lc[i] = -w * lc[i + 1]
        le0 = float(le[0])
        le_last = float(le[m - 1])

    # Обмен граничными строками между соседями через Sendrecv
    send_top = np.array([le0, lb[0], lc[0], ld[0]], dtype=np.float64)
    recv_next_top = np.zeros(4, dtype=np.float64)
    comm_cart.Sendrecv(
        sendbuf=send_top,
        dest=left_nbr,
        sendtag=10,
        recvbuf=recv_next_top,
        source=right_nbr,
        recvtag=10,
    )

    if rank < size - 1:
        ne0, nb0, nc0, nd0 = recv_next_top
        w = f_last / nb0
        red_local = np.array(
            [le_last, lb[m - 1] - w * ne0, -w * nc0, ld[m - 1] - w * nd0],
            dtype=np.float64,
        )
    else:
        red_local = np.array([le_last, lb[m - 1], 0.0, ld[m - 1]], dtype=np.float64)

    comm_cart.Gather(red_local, red_all_buf, root=0)

    if rank == 0:
        y_bound = thomas_sequential_optimized(
            red_all_buf[:, 0], red_all_buf[:, 1], red_all_buf[:, 2], red_all_buf[:, 3]
        )
        for r in range(size):
            y_pairs_buf[r, 0] = y_bound[r - 1] if r > 0 else 0.0
            y_pairs_buf[r, 1] = y_bound[r]

    comm_cart.Scatter(y_pairs_buf, local_y_buf, root=0)
    y_prev, y_curr = float(local_y_buf[0]), float(local_y_buf[1])

    # Финальное восстановление компонент w_1
    w1_local = np.empty(m, dtype=np.float64)
    if optimized:
        lb_arr = np.asarray(lb[:-1], dtype=np.float64)
        lc_arr = np.asarray(lc[:-1], dtype=np.float64)
        ld_arr = np.asarray(ld[:-1], dtype=np.float64)
        if rank == 0:
            w1_local[:-1] = (ld_arr - lc_arr * y_curr) / lb_arr
        else:
            le_arr = np.asarray(le[:-1], dtype=np.float64)
            w1_local[:-1] = (ld_arr - le_arr * y_prev - lc_arr * y_curr) / lb_arr
        w1_local[m - 1] = y_curr
    else:
        for i in range(m - 1):
            w1_local[i] = (ld[i] - le[i] * y_prev - lc[i] * y_curr) / lb[i]
        w1_local[m - 1] = y_curr

    return w1_local


def solve_ros1_parallel(
    N, M, comm, a_dom=0.0, b_dom=1.0, t_0=0.0, T=2.0, eps=10.0**(-1.5), alpha=0.5, optimized=True
):
    """
    Параллельная неявная схема ROS1 на 1D декартовой топологии MPI:
      - распределение начального условия через Scatterv с ghost-узлами;
      - локальная сборка диагоналей Якобиана и правой части на каждом шаге;
      - решение СЛАУ параллельной прогонкой;
      - обмен граничными значениями с соседями через Sendrecv;
      - итоговый сбор решения Gatherv на rank_cart == 0.
    """
    numprocs = comm.Get_size()
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    left_nbr, right_nbr = comm_cart.Shift(0, 1)

    x, h = np.linspace(a_dom, b_dom, N + 1, retstep=True)
    t, tau = np.linspace(t_0, T, M + 1, retstep=True)

    inv_h2 = 1.0 / (h * h)
    inv_2h = 1.0 / (2.0 * h)
    eps_h2 = eps * inv_h2
    at = alpha * tau
    at_eps_h2 = at * eps_h2
    at_inv_2h = at * inv_2h
    b_const = 1.0 + 2.0 * at_eps_h2

    # Распределение параметров сетки с rank_cart == 0 (как в примере лекции)
    if rank_cart == 0:
        rcounts_int, displs_int, rcounts_aux, displs_aux = build_internal_partition(N, numprocs)
        u_global = u_init(x).astype(np.float64)
        u_global[0] = u_left(t[0])
        u_global[-1] = u_right(t[0])
    else:
        rcounts_int = displs_int = rcounts_aux = displs_aux = None
        u_global = None

    n_part_aux_arr = np.empty(1, dtype=np.int32)
    comm_cart.Scatter(
        [rcounts_aux, 1, MPI.INT] if rank_cart == 0 else None,
        [n_part_aux_arr, 1, MPI.INT],
        root=0,
    )
    n_part_aux = int(n_part_aux_arr[0])
    m_local = n_part_aux - 2

    # Начальное распределение сетки с ghost-узлами через Scatterv
    u_aux = np.empty(n_part_aux, dtype=np.float64)
    comm_cart.Scatterv(
        [u_global, rcounts_aux, displs_aux, MPI.DOUBLE] if rank_cart == 0 else None,
        u_aux,
        root=0,
    )

    # Предвыделенные рабочие буферы размера локального блока
    a_loc = np.empty(m_local, dtype=np.float64)
    b_loc = np.empty(m_local, dtype=np.float64)
    c_loc = np.empty(m_local, dtype=np.float64)
    rhs_loc = np.empty(m_local, dtype=np.float64)
    diff_lr = np.empty(m_local, dtype=np.float64)
    uc_sq = np.empty(m_local, dtype=np.float64)

    red_all_buf = np.empty((numprocs, 4), dtype=np.float64) if rank_cart == 0 else None
    y_pairs_buf = np.empty((numprocs, 2), dtype=np.float64) if rank_cart == 0 else None
    local_y_buf = np.empty(2, dtype=np.float64)

    for m in range(M):
        if rank_cart == 0:
            u_aux[0] = u_left(t[m])
        if rank_cart == numprocs - 1:
            u_aux[-1] = u_right(t[m])

        ul = u_aux[:-2]
        uc = u_aux[1:-1]
        ur = u_aux[2:]

        if optimized:
            np.subtract(ur, ul, out=diff_lr)
            np.multiply(uc, uc, out=uc_sq)

            a_loc[:] = -at_eps_h2 + at_inv_2h * uc
            b_loc[:] = b_const - at_inv_2h * diff_lr - (3.0 * at) * uc_sq
            c_loc[:] = -at_eps_h2 - at_inv_2h * uc

            if rank_cart == 0:
                a_loc[0] = 0.0
            if rank_cart == numprocs - 1:
                c_loc[m_local - 1] = 0.0

            rhs_loc[:] = eps_h2 * (ur - 2.0 * uc + ul) + inv_2h * uc * diff_lr + uc_sq * uc
        else:
            # Неоптимизированная поэлементная сборка на чистом Python (для сравнения в отчёте)
            for k in range(m_local):
                uk_l = u_aux[k]
                uk = u_aux[k + 1]
                uk_r = u_aux[k + 2]
                a_loc[k] = -at * (eps_h2 - uk * inv_2h)
                b_loc[k] = 1.0 - at * (-2.0 * eps_h2 + (uk_r - uk_l) * inv_2h + 3.0 * uk * uk)
                c_loc[k] = -at * (eps_h2 + uk * inv_2h)
                rhs_loc[k] = (
                    eps_h2 * (uk_r - 2.0 * uk + uk_l) + uk * (uk_r - uk_l) * inv_2h + uk * uk * uk
                )
            if rank_cart == 0:
                a_loc[0] = 0.0
            if rank_cart == numprocs - 1:
                c_loc[m_local - 1] = 0.0

        w1_part = parallel_tridiagonal_matrix_algorithm(
            a_loc, b_loc, c_loc, rhs_loc,
            comm_cart, left_nbr, right_nbr,
            red_all_buf, y_pairs_buf, local_y_buf,
            optimized=optimized,
        )

        # Обновляем локальный слой решения
        u_aux[1:-1] += tau * w1_part.real

        if rank_cart == 0:
            u_aux[0] = u_left(t[m + 1])
        if rank_cart == numprocs - 1:
            u_aux[-1] = u_right(t[m + 1])

        # Обмен граничными значениями между соседями через Sendrecv
        if numprocs > 1:
            comm_cart.Sendrecv(
                sendbuf=u_aux[n_part_aux - 2 : n_part_aux - 1],
                dest=right_nbr,
                sendtag=0,
                recvbuf=u_aux[0:1],
                source=left_nbr,
                recvtag=0,
            )
            comm_cart.Sendrecv(
                sendbuf=u_aux[1:2],
                dest=left_nbr,
                sendtag=1,
                recvbuf=u_aux[n_part_aux - 1 : n_part_aux],
                source=right_nbr,
                recvtag=1,
            )

    # Сбор итогового решения на rank_cart == 0
    u_result = None
    if rank_cart == 0:
        u_result = np.empty(N + 1, dtype=np.float64)
        u_result[0] = u_left(t[M])
        u_result[-1] = u_right(t[M])

    comm_cart.Gatherv(
        u_aux[1:-1],
        [u_result[1:-1], rcounts_int, displs_int, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )

    comm_cart.Free()
    return u_result, rank_cart
