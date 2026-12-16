from __future__ import annotations

from typing import Any


def _validate_pair(a: int, b: int) -> tuple[int, int]:
    # bool adalah subclass int di Python, jadi harus ditolak eksplisit
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("Input a dan b harus berupa bilangan bulat (int).")
    if a == 0 and b == 0:
        raise ValueError("Kedua bilangan tidak boleh bernilai 0 secara bersamaan (gcd(0, 0) tidak terdefinisi).")
    return abs(a), abs(b)


def gcd_iterative(a: int, b: int) -> tuple[int, int]:
    a_val, b_val = _validate_pair(a, b)
    steps = 0
    while b_val != 0:
        a_val, b_val = b_val, a_val % b_val
        steps += 1
    return a_val, steps


def _gcd_recursive_core(a: int, b: int, steps: int) -> tuple[int, int]:
    if b == 0:
        return a, steps
    return _gcd_recursive_core(b, a % b, steps + 1)


def gcd_recursive(a: int, b: int) -> tuple[int, int]:
    a_val, b_val = _validate_pair(a, b)
    return _gcd_recursive_core(a_val, b_val, 0)


_METHODS = {
    "iterative": gcd_iterative,
    "recursive": gcd_recursive,
}


def simplify_ratio(a: int, b: int, method: str = "iterative") -> dict[str, Any]:
    method_norm = method.strip().lower()
    fn = _METHODS.get(method_norm)
    if fn is None:
        raise ValueError(f"Metode tidak dikenal: '{method}'. Gunakan 'iterative' atau 'recursive'.")

    gcd_value, steps = fn(a, b)
    a_abs, b_abs = abs(a), abs(b)
    simplified_a = a_abs // gcd_value
    simplified_b = b_abs // gcd_value

    return {
        "a": a_abs,
        "b": b_abs,
        "gcd": gcd_value,
        "simplified_a": simplified_a,
        "simplified_b": simplified_b,
        "initial_ratio": f"{a_abs}:{b_abs}",
        "simplified_ratio": f"{simplified_a}:{simplified_b}",
        "steps": steps,
        "method": method_norm,
    }
