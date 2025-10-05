from typing import Dict, List

COINS: List[int] = [50, 25, 10, 5, 2, 1]  # за спаданням

def find_coins_greedy(amount: int, coins: List[int] = COINS) -> Dict[int, int]:
    """
    Жадібний алгоритм: спочатку максимально використовуємо найбільшу монету.
    Повертає словник {номінал: кількість} тільки для використаних номіналів.
    """
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if any(c <= 0 for c in coins):
        raise ValueError("coin denominations must be positive")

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
    """
    Динамічне програмування (мінімальна кількість монет).
    Повертає словник {номінал: кількість}.
    Час: O(amount * k), пам'ять: O(amount), де k = кількість номіналів.
    """
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if amount == 0:
        return {}

    # dp[i] = мін. к-ть монет для суми i; prev[i] = номінал останньої монети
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
        # якщо набір монет не може скласти суму (не наш випадок), кинути помилку
        raise ValueError("amount cannot be formed with given coins")

    # відновлення відповіді
    res: Dict[int, int] = {}
    cur = amount
    while cur > 0:
        c = prev[cur]
        res[c] = res.get(c, 0) + 1
        cur -= c

    # необов'язково: впорядкувати ключі спаданням для зручності перегляду
    return dict(sorted(res.items(), key=lambda kv: -kv[0]))


# --- невеличкі тести ---
if __name__ == "__main__":
    # приклад з умови: 113 -> {50: 2, 10: 1, 2: 1, 1: 1}
    amt = 113
    print("Greedy:", find_coins_greedy(amt))
    print("DP    :", find_min_coins(amt))

    # кілька перевірок коректності (жадібний == ДП для цього "канонічного" набору монет)
    for x in [0, 1, 2, 3, 4, 5, 6, 17, 99, 113, 9999]:
        assert sum(k*v for k, v in find_coins_greedy(x).items()) == x
        assert sum(k*v for k, v in find_min_coins(x).items()) == x
        assert sum(find_coins_greedy(x).values()) == sum(find_min_coins(x).values())
