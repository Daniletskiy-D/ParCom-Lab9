"""Постановка краевой задачи для неявной схемы ROS1 и разбиение сетки с ghost-узлами."""

import numpy as np


def u_init(x):
    """Начальное условие из лекции: u(x, 0) = sin(3*pi*(x - 1/6))."""
    return np.sin(3.0 * np.pi * (x - 1.0 / 6.0))


def u_left(t):
    """Левое граничное условие Дирихле."""
    return -1.0


def u_right(t):
    """Правое граничное условие Дирихле."""
    return 1.0


def build_internal_partition(N, numprocs):
    """
    Разбивает (N - 1) внутренних неизвестных сетки (глобальные индексы 1 .. N-1)
    между numprocs процессами:
      - rcounts_int, displs_int: число собственных неизвестных и смещение среди (N - 1);
      - rcounts_aux, displs_aux: параметры для Scatterv из глобального массива u длины (N + 1),
        чтобы каждый процесс получил буфер u_aux длины (m_r + 2), где:
          u_aux[1:-1] — собственные m_r неизвестных,
          u_aux[0]    — левый сосед (или u_left при rank == 0),
          u_aux[-1]   — правый сосед (или u_right при rank == p - 1).
    """
    n_int = int(N) - 1
    p = int(numprocs)
    if n_int < 2 * p:
        raise ValueError(f"Требуется N - 1 >= 2*p (получено N={N}, p={p}).")

    ave, res = divmod(n_int, p)
    rcounts_int = np.empty(p, dtype=np.int32)
    displs_int = np.empty(p, dtype=np.int32)
    for k in range(p):
        rcounts_int[k] = ave + 1 if k < res else ave
        displs_int[k] = 0 if k == 0 else displs_int[k - 1] + rcounts_int[k - 1]

    rcounts_aux = rcounts_int + 2
    displs_aux = displs_int.copy()
    return rcounts_int, displs_int, rcounts_aux, displs_aux
