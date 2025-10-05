#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Інтегрування методом Монте-Карло для f(x)=x^2 на відрізку [0, 2].
Скрипт обчислює оцінку інтеграла, стандартну похибку, 95% довірчий інтервал,
а також абсолютну/відносну похибки щодо аналітичного значення (8/3).
За наявності SciPy додатково виконується перевірка функцією quad.

Приклади запуску (PowerShell / Bash):
  python ./monte_carlo_integral_ua.py                  # стандартно N=100000
  python ./monte_carlo_integral_ua.py -n 1000 10000 100000
  python ./monte_carlo_integral_ua.py --seed 123 -n 500000
"""

from __future__ import annotations
import argparse
import math
import random
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

# ----- Додаткова перевірка SciPy (за наявності) -----
try:
    import scipy.integrate as spi  # type: ignore
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

# ----- Означення задачі -----
def f(x: float) -> float:
    """Підінтегральна функція f(x) = x^2."""
    return x * x

A: float = 0.0  # нижня межа інтегрування
B: float = 2.0  # верхня межа інтегрування

# Аналітичне значення інтеграла ∫_0^2 x^2 dx = 8/3
ANALYTIC_VALUE: float = (B ** 3 - A ** 3) / 3.0


@dataclass
class MCResult:
    """Результат одного запуску Монте-Карло для вибраного N."""
    N: int
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    abs_err_vs_analytic: float
    rel_err_vs_analytic: float


def mc_integral(n: int, seed: int = 42) -> Tuple[float, float]:
    """
    Оцінювання інтеграла методом Монте-Карло з рівномірним вибірковим.
    Повертає пару (estimate, standard_error).

    Формула оцінювача:
      I_N = (B-A) * (1/N) * Σ f(U_i), де U_i ~ U(A,B).

    Оцінка стандартної похибки:
      SE ≈ (B-A) * σ[f(U)] / sqrt(N), де σ – стандартне відхилення f(U).
    """
    rnd = random.Random(seed)
    vals = [f(A + (B - A) * rnd.random()) for _ in range(n)]
    avg = sum(vals) / n

    # Оцінка стандартного відхилення (населення) для стабільності
    mean_sq = sum((v - avg) ** 2 for v in vals) / n
    pop_std = math.sqrt(mean_sq)
    se = (B - A) * pop_std / math.sqrt(n)

    estimate = (B - A) * avg
    return estimate, se


def benchmark_ns(ns: Iterable[int], base_seed: int = 12345) -> List[MCResult]:
    """Запускає оцінювання для набору розмірів вибірки ns і повертає зведені результати."""
    out: List[MCResult] = []
    for i, N in enumerate(ns):
        est, se = mc_integral(N, seed=base_seed + i)
        abs_err = abs(est - ANALYTIC_VALUE)
        rel_err = abs_err / ANALYTIC_VALUE if ANALYTIC_VALUE != 0 else float('nan')
        ci_low = est - 1.96 * se
        ci_high = est + 1.96 * se
        out.append(MCResult(
            N=N,
            estimate=est,
            se=se,
            ci_low=ci_low,
            ci_high=ci_high,
            abs_err_vs_analytic=abs_err,
            rel_err_vs_analytic=rel_err,
        ))
    return out


def maybe_scipy_quad() -> Tuple[Optional[float], Optional[float]]:
    """Повертає результат SciPy quad (значення, оцінка похибки) або (None, None) якщо SciPy недоступний."""
    if not SCIPY_AVAILABLE:
        return None, None
    val, err = spi.quad(f, A, B)  # type: ignore
    return float(val), float(err)


def format_row(res: MCResult) -> str:
    """Форматований рядок для табличного виводу результатів."""
    return (f"{res.N:>9d} | {res.estimate: .10f} | {res.se: .6e} | "
            f"[{res.ci_low: .10f}, {res.ci_high: .10f}] | "
            f"{res.abs_err_vs_analytic: .10f} | {res.rel_err_vs_analytic: .6%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Інтегрування методом Монте-Карло для f(x)=x^2 на [0,2] з перевіркою (аналітика / SciPy)."
    )
    parser.add_argument(
        "-n", "--samples", type=int, nargs="+", default=[100_000],
        help="список розмірів вибірки N (за замовчуванням: 100000)"
    )
    parser.add_argument(
        "--seed", type=int, default=12345,
        help="базове зерно ГВЧ (за замовчуванням: 12345); для кожного N береться seed+index"
    )
    args = parser.parse_args()

    print("=== Монте-Карло інтегрування f(x)=x^2 на [0,2] ===")
    print(f"Аналітичне значення: 8/3 = {ANALYTIC_VALUE:.12f}")
    quad_val, quad_err = maybe_scipy_quad()
    if quad_val is not None:
        print(f"SciPy quad       : {quad_val:.12f} (оцінка похибки {quad_err:g})")
    else:
        print("SciPy quad       : недоступно (SciPy не встановлено)")

    print("\nN (вибірка) | Оцінка MC     | Std. похибка | 95% ДІ                        | Абс. похибка   | Відн. похибка")
    print("-" * 110)
    results = benchmark_ns(args.samples, base_seed=args.seed)
    for r in results:
        print(format_row(r))

    print("\nПримітки:")
    print(" - Оцінювач Монте-Карло несмещений і збігається як O(1/sqrt(N)).")
    print(" - Для простої 1D-функції аналітика/quad швидші й точніші,")
    print("   але Монте-Карло універсальний і добре масштабується на багатовимірні інтеграли.")


if __name__ == "__main__":
    main()
