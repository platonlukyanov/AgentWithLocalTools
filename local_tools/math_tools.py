"""Local arithmetic, digit manipulation, prime factorization, and palindrome helpers."""

import re

from local_tools.dates import parse_date


def _clean_number(value: float | int) -> float | int:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def arithmetic(operation: str, numbers: list[float | int]) -> float | int:
    """Perform arithmetic on numbers.

    Supported operations: 'add', 'subtract', 'multiply', 'divide', 'abs_difference'.
    """
    if not numbers:
        raise ValueError("At least one number is required")
    op = operation.lower().strip()
    if op in {"add", "sum", "plus", "+"}:
        return _clean_number(sum(numbers))
    if len(numbers) < 2:
        raise ValueError(f"Operation {operation!r} requires at least two numbers")
    if op in {"subtract", "subtraction", "minus", "-"}:
        result = numbers[0]
        for n in numbers[1:]:
            result -= n
        return _clean_number(result)
    if op in {"abs_difference", "difference", "diff"}:
        return _clean_number(abs(numbers[0] - numbers[1]))
    if op in {"multiply", "multiplication", "product", "times", "*"}:
        result: float | int = 1
        for n in numbers:
            result *= n
        return _clean_number(result)
    if op in {"divide", "division", "/"}:
        result = numbers[0]
        for n in numbers[1:]:
            result /= n
        return _clean_number(result)
    raise ValueError(f"Unsupported operation: {operation!r}")


def sum_numbers(numbers: list[float | int]) -> float | int:
    """Return the sum of a list of numbers."""
    return _clean_number(sum(numbers))


def digit_sum(number: int) -> int:
    """Return the sum of the decimal digits of an integer."""
    return sum(int(d) for d in str(abs(int(number))))


def date_digit_sum(date_text: str) -> int:
    """Return the sum of all digits in a date's day, month, and year (format-independent)."""
    try:
        parsed = parse_date(date_text)
        digits = f"{parsed.day:02d}{parsed.month:02d}{parsed.year:04d}"
        return sum(int(d) for d in digits)
    except ValueError:
        digits = re.findall(r"\d", date_text)
        if not digits:
            raise ValueError(f"No digits found in date {date_text!r}") from None
        return sum(int(d) for d in digits)


def digit_product(number: int) -> int:
    """Return the product of the decimal digits of an integer."""
    product = 1
    for d in str(abs(int(number))):
        product *= int(d)
    return product


def reverse_number(number: int) -> int:
    """Return an integer with its decimal digits reversed."""
    return int(str(abs(int(number)))[::-1])


def _format_digit_result(result: str, output_format: str | None) -> str | int:
    if str(output_format or "string").lower() in {"integer", "int", "number"}:
        return int(result)
    return result


def first_digit(
    number: object,
    *,
    strip_leading_zeros: bool = True,
    output_format: str | None = "string",
) -> str | int:
    """Extract the first digit from a numeric value or its string representation."""
    digits = "".join(ch for ch in str(number).strip() if ch.isdigit())
    if not digits:
        raise ValueError(f"No digits found in {number!r}")
    if strip_leading_zeros:
        digits = digits.lstrip("0") or "0"
    return _format_digit_result(digits[0], output_format)


def last_digit(
    number: object,
    *,
    digits_to_extract: int = 1,
    output_format: str | None = "string",
) -> str | int:
    """Extract the last digit (or last N digits) from a numeric value."""
    digits = "".join(ch for ch in str(number).strip() if ch.isdigit())
    if not digits:
        raise ValueError(f"No digits found in {number!r}")
    count = max(1, int(digits_to_extract or 1))
    return _format_digit_result(digits[-count:], output_format)


def prime_factorization(number: int) -> list[int]:
    """Return the sorted list of distinct prime factors of an integer."""
    n = abs(int(number))
    if n < 2:
        return []
    factors: list[int] = []
    while n % 2 == 0:
        factors.append(2)
        n //= 2
    divisor = 3
    while divisor * divisor <= n:
        while n % divisor == 0:
            factors.append(divisor)
            n //= divisor
        divisor += 2
    if n > 1:
        factors.append(n)
    return sorted(set(factors))


def sum_distinct_prime_factors(number: int) -> int:
    """Return the sum of the distinct prime factors of an integer."""
    return sum(prime_factorization(number))


def closest_palindrome(number: int) -> int:
    """Return the nearest palindromic integer to the input, preferring the smaller one on ties."""
    target = int(number)
    if target <= 0:
        return 0
    if str(target) == str(target)[::-1]:
        return target
    for distance in range(1, target + 1):
        lower = target - distance
        upper = target + distance
        if lower >= 0 and str(lower) == str(lower)[::-1]:
            return lower
        if str(upper) == str(upper)[::-1]:
            return upper
    raise ValueError(f"No palindrome found near {target}")
