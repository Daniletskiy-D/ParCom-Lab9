"""Часть 1 ЛР9: последовательная реализация неявной схемы Розенброка ROS1."""

import numpy as np

from src.ros1_problem import u_init, u_left, u_right


def f(y, t, h, N, u_left_fn, u_right_fn, eps):
    """Правая часть системы (по примеру из лекции)."""
    rhs = np.empty(N - 1, dtype=np.float64)
    rhs[0] = (
        eps * (y[1] - 2.0 * y[0] + u_left_fn(t)) / (h * h)
        + y[0] * (y[1] - u_left_fn(t)) / (2.0 * h)
        + y[0] ** 3
    )
    for n in range(1, N - 2):
        rhs[n] = (
            eps * (y[n + 1] - 2.0 * y[n] + y[n - 1]) / (h * h)
            + y[n] * (y[n + 1] - y[n - 1]) / (2.0 * h)
            + y[n] ** 3
        )
    rhs[N - 2] = (
        eps * (u_right_fn(t) - 2.0 * y[N - 2] + y[N - 3]) / (h * h)
        + y[N - 2] * (u_right_fn(t) - y[N - 3]) / (2.0 * h)
        + y[N - 2] ** 3
    )
    return rhs


def diagonal_preparation(y, t, h, N, u_left_fn, u_right_fn, eps, tau, alpha):
    """Формирование трёх диагоналей матрицы [E - alpha*tau*f_y] (по примеру из лекции)."""
    a = np.zeros(N - 1, dtype=np.float64)
    b = np.empty(N - 1, dtype=np.float64)
    c = np.zeros(N - 1, dtype=np.float64)

    b[0] = 1.0 - alpha * tau * (
        -2.0 * eps / (h * h) + (y[1] - u_left_fn(t)) / (2.0 * h) + 3.0 * y[0] ** 2
    )
    c[0] = -alpha * tau * (eps / (h * h) + y[0] / (2.0 * h))

    for n in range(1, N - 2):
        a[n] = -alpha * tau * (eps / (h * h) - y[n] / (2.0 * h))
        b[n] = 1.0 - alpha * tau * (
            -2.0 * eps / (h * h) + (y[n + 1] - y[n - 1]) / (2.0 * h) + 3.0 * y[n] ** 2
        )
        c[n] = -alpha * tau * (eps / (h * h) + y[n] / (2.0 * h))

    a[N - 2] = -alpha * tau * (eps / (h * h) - y[N - 2] / (2.0 * h))
    b[N - 2] = 1.0 - alpha * tau * (
        -2.0 * eps / (h * h) + (u_right_fn(t) - y[N - 3]) / (2.0 * h) + 3.0 * y[N - 2] ** 2
    )
    return a, b, c


def consecutive_tridiagonal_matrix_algorithm(a, b, c, d):
    """Последовательный метод прогонки (по примеру из лекции)."""
    n_len = len(d)
    x = np.empty(n_len, dtype=np.float64)
    for n in range(1, n_len):
        coef = a[n] / b[n - 1]
        b[n] = b[n] - coef * c[n - 1]
        d[n] = d[n] - coef * d[n - 1]
    x[n_len - 1] = d[n_len - 1] / b[n_len - 1]
    for n in range(n_len - 2, -1, -1):
        x[n] = (d[n] - c[n] * x[n + 1]) / b[n]
    return x


def thomas_sequential_optimized(a, b, c, d):
    """Оптимизированный последовательный метод прогонки (одно деление на шаг + нативные списки)."""
    n_len = len(d)
    if n_len == 1:
        return np.array([float(d[0]) / float(b[0])], dtype=np.float64)

    al = a.tolist()
    bl = b.tolist()
    cl = c.tolist()
    dl = d.tolist()

    cm = [0.0] * n_len
    dm = [0.0] * n_len

    inv = 1.0 / bl[0]
    cp = cl[0] * inv
    dp = dl[0] * inv
    cm[0] = cp
    dm[0] = dp

    for i in range(1, n_len):
        ai = al[i]
        inv = 1.0 / (bl[i] - ai * cp)
        cp = cl[i] * inv
        dp = (dl[i] - ai * dp) * inv
        cm[i] = cp
        dm[i] = dp

    x = [0.0] * n_len
    xi = dp
    x[n_len - 1] = xi
    for i in range(n_len - 2, -1, -1):
        xi = dm[i] - cm[i] * xi
        x[i] = xi
    return np.array(x, dtype=np.float64)


def solve_ros1_sequential_basic(N, M, a_dom=0.0, b_dom=1.0, t_0=0.0, T=2.0, eps=10.0**(-1.5), alpha=0.5):
    """Базовая последовательная ROS1 с циклами на чистом Python (из примера лекции)."""
    x, h = np.linspace(a_dom, b_dom, N + 1, retstep=True)
    t, tau = np.linspace(t_0, T, M + 1, retstep=True)

    y = u_init(x[1:-1]).astype(np.float64)
    for m in range(M):
        a_d, b_d, c_d = diagonal_preparation(y, t[m], h, N, u_left, u_right, eps, tau, alpha)
        rhs = f(y, t[m] + 0.5 * tau, h, N, u_left, u_right, eps)
        w1 = consecutive_tridiagonal_matrix_algorithm(a_d, b_d, c_d, rhs)
        y = y + tau * w1.real

    u_full = np.empty(N + 1, dtype=np.float64)
    u_full[0] = u_left(t[M])
    u_full[-1] = u_right(t[M])
    u_full[1:-1] = y
    return x, u_full


def solve_ros1_sequential_optimized(
    N, M, a_dom=0.0, b_dom=1.0, t_0=0.0, T=2.0, eps=10.0**(-1.5), alpha=0.5, snapshots=0
):
    """
    Оптимизированная последовательная ROS1:
      - 2 слоя памяти O(N) вместо матрицы O(MN);
      - векторизованная сборка правой части f и трёх диагоналей Якобиана;
      - оптимизированный метод прогонки thomas_sequential_optimized.
    """
    x, h = np.linspace(a_dom, b_dom, N + 1, retstep=True)
    t, tau = np.linspace(t_0, T, M + 1, retstep=True)

    u = u_init(x).astype(np.float64)
    u[0] = u_left(t[0])
    u[-1] = u_right(t[0])

    inv_h2 = 1.0 / (h * h)
    inv_2h = 1.0 / (2.0 * h)
    eps_h2 = eps * inv_h2
    at = alpha * tau
    at_eps_h2 = at * eps_h2
    at_inv_2h = at * inv_2h
    b_const = 1.0 + 2.0 * at_eps_h2

    n_int = N - 1
    a_d = np.zeros(n_int, dtype=np.float64)
    b_d = np.empty(n_int, dtype=np.float64)
    c_d = np.zeros(n_int, dtype=np.float64)
    rhs = np.empty(n_int, dtype=np.float64)
    diff_lr = np.empty(n_int, dtype=np.float64)
    uc_sq = np.empty(n_int, dtype=np.float64)

    hist_u = hist_t = save_steps = None
    save_idx = 0
    if snapshots and snapshots > 1:
        save_steps = set(np.linspace(0, M, snapshots, dtype=int).tolist())
        hist_u = np.empty((len(save_steps), N + 1), dtype=np.float64)
        hist_t = np.empty(len(save_steps), dtype=np.float64)
        if 0 in save_steps:
            hist_u[save_idx] = u
            hist_t[save_idx] = t[0]
            save_idx += 1

    for m in range(M):
        t_mid = t[m] + 0.5 * tau
        # Граничные значения для правой части (в данной задаче постоянны, но сохраняем общность)
        u[0] = u_left(t[m])
        u[-1] = u_right(t[m])

        ul = u[:-2]
        uc = u[1:-1]
        ur = u[2:]

        np.subtract(ur, ul, out=diff_lr)
        np.multiply(uc, uc, out=uc_sq)

        # Диагонали матрицы [E - alpha * tau * f_y]
        a_d[1:] = -at_eps_h2 + at_inv_2h * uc[1:]
        b_d[:] = b_const - at_inv_2h * diff_lr - (3.0 * at) * uc_sq
        c_d[:-1] = -at_eps_h2 - at_inv_2h * uc[:-1]

        # Правая часть f(y_m, t_m + tau/2)
        if u_left(t_mid) != u[0] or u_right(t_mid) != u[-1]:
            u[0] = u_left(t_mid)
            u[-1] = u_right(t_mid)
            np.subtract(ur, ul, out=diff_lr)

        rhs[:] = eps_h2 * (ur - 2.0 * uc + ul) + inv_2h * uc * diff_lr + uc_sq * uc

        w1 = thomas_sequential_optimized(a_d, b_d, c_d, rhs)
        u[1:-1] += tau * w1
        u[0] = u_left(t[m + 1])
        u[-1] = u_right(t[m + 1])

        if save_steps is not None and (m + 1) in save_steps:
            hist_u[save_idx] = u
            hist_t[save_idx] = t[m + 1]
            save_idx += 1

    if snapshots and snapshots > 1:
        return x, u, hist_t, hist_u
    return x, u


def solve_explicit_reference(N, M, a_dom=0.0, b_dom=1.0, t_0=0.0, T=2.0, eps=10.0**(-1.5)):
    """Явная схема из ЛР8 для сравнительной верификации с неявной ROS1."""
    x, h = np.linspace(a_dom, b_dom, N + 1, retstep=True)
    _, tau = np.linspace(t_0, T, M + 1, retstep=True)
    u = u_init(x).astype(np.float64)
    u[0] = u_left(t_0)
    u[-1] = u_right(t_0)
    u_next = u.copy()
    c_diff = eps * tau / (h * h)
    c_adv = tau / (2.0 * h)
    for _ in range(M):
        uc = u[1:-1]
        u_next[1:-1] = (
            uc
            + c_diff * (u[2:] - 2.0 * uc + u[:-2])
            + c_adv * uc * (u[2:] - u[:-2])
            + tau * (uc * uc * uc)
        )
        u_next[0] = u_left(0.0)
        u_next[-1] = u_right(0.0)
        u, u_next = u_next, u
    return x, u
