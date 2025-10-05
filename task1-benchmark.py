import random
import time
from typing import Dict, List, Tuple

COINS: List[int] = [50, 25, 10, 5, 2, 1]


# ------- Алгоритми з ДЗ -------

def find_coins_greedy(amount: int, coins: List[int] = COINS) -> Dict[int, int]:
    if amount < 0:
        raise ValueError("amount must be non-negative")
    change: Dict[int, int] = {}
    remaining = amount
    for c in sorted(coins, reverse=True):
        if remaining == 0:
            break
        cnt, remaining = divmod(remaining, c)
        if cnt:
            change[c] = cnt
    return change


def find_min_coins(amount: int, coins: List[int] = COINS) -> Dict[int, int]:
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if amount == 0:
        return {}
    INF = amount + 1
    dp = [0] + [INF] * amount
    prev = [-1] * (amount + 1)
    for i in range(1, amount + 1):
        best = INF
        last = -1
        for c in coins:
            if c <= i and dp[i - c] + 1 < best:
                best = dp[i - c] + 1
                last = c
        dp[i] = best
        prev[i] = last
    if dp[amount] == INF:
        raise ValueError("amount cannot be formed with given coins")
    res: Dict[int, int] = {}
    cur = amount
    while cur > 0:
        c = prev[cur]
        res[c] = res.get(c, 0) + 1
        cur -= c
    return dict(sorted(res.items(), key=lambda kv: -kv[0]))


# ------- Опційний «попередньо прорахований» ДП для багаторазових запитів -------

def dp_precompute(max_amount: int, coins: List[int] = COINS) -> Tuple[List[int], List[int]]:
    """
    Одна велика побудова DP/prev для всіх сум від 0..max_amount.
    Після цього відповідь для конкретної суми — швидке відновлення.
    Пам'ять ~ O(max_amount).
    """
    INF = max_amount + 1
    dp = [0] + [INF] * max_amount
    prev = [-1] * (max_amount + 1)
    for i in range(1, max_amount + 1):
        best = INF
        last = -1
        for c in coins:
            if c <= i and dp[i - c] + 1 < best:
                best = dp[i - c] + 1
                last = c
        dp[i] = best
        prev[i] = last
    return dp, prev


def reconstruct_from_prev(amount: int, prev: List[int]) -> Dict[int, int]:
    if amount == 0:
        return {}
    res: Dict[int, int] = {}
    cur = amount
    while cur > 0:
        c = prev[cur]
        if c == -1:
            raise ValueError("amount cannot be formed with given coins")
        res[c] = res.get(c, 0) + 1
        cur -= c
    return dict(sorted(res.items(), key=lambda kv: -kv[0]))


# ------- Бенчмарк -------

def bench_loop(func, amounts: List[int], label: str) -> float:
    t0 = time.perf_counter()
    for a in amounts:
        func(a)
    t1 = time.perf_counter()
    dt = t1 - t0
    print(f"{label:32s}  total={dt:.3f}s   avg={dt/len(amounts)*1e6:.1f} µs/call")
    return dt


def main():
    random.seed(42)

    N = 1000
    # Набір 1: великі суми для greedy (і для dp_precomputed):
    amounts_big = [random.randint(1, 1_000_000) for _ in range(N)]
    # Набір 2: помірні суми для «наївного» ДП:
    MAX_FOR_NAIVE_DP = 50_000
    amounts_mid = [random.randint(1, MAX_FOR_NAIVE_DP) for _ in range(N)]

    print("=== Correctness sanity check (кілька значень) ===")
    for a in [1, 2, 3, 6, 17, 99, 113, 9999]:
        g = find_coins_greedy(a)
        d = find_min_coins(a)
        if sum(g.values()) != sum(d.values()):
            raise AssertionError(f"Mismatch at amount={a}: greedy={g}, dp={d}")
    print("OK: greedy == DP за кількістю монет для канонічного набору монет.\n")

    print("=== Benchmark A: великий діапазон (1..1_000_000) ===")
    bench_loop(lambda a: find_coins_greedy(a), amounts_big, "Greedy (1..1e6)")

    print("\n=== Benchmark B: наївний DP на помірних сумах ===")
    bench_loop(lambda a: find_min_coins(a), amounts_mid, f"DP naive (1..{MAX_FOR_NAIVE_DP:_})")

    print("\n=== Benchmark C: Precomputed DP (1 раз до 1e6, потім відповіді) ===")
    print("Precomputing DP up to 1_000_000 ... (це може зайняти помітний час і RAM)")
    t0 = time.perf_counter()
    dp, prev = dp_precompute(1_000_000)
    t1 = time.perf_counter()
    build_time = t1 - t0
    approx_ram = (len(dp) + len(prev)) * 8  # грубо: int ~ 8 байт у CPython
    print(f"DP precompute done in {build_time:.2f}s, ~{approx_ram/1e6:.1f} MB RAM (груба оцінка).")

    bench_loop(lambda a: reconstruct_from_prev(a, prev), amounts_big, "DP precomputed (answers)")

    # Зведення
    print("\n=== Пояснення ===")
    print("* Greedy має O(k) і практично миттєвий час навіть для 1e6.")
    print("* Наївний DP має O(k*S) на кожен виклик — тому обмежили суми 50k.")
    print("* Precomputed DP виконує важку роботу один раз (O(k*MAX)),")
    print("  після чого відповіді швидкі; але потребує багато часу й пам'яті для побудови.")


if __name__ == "__main__":
    main()
