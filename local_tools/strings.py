"""Local deterministic string transformations."""

import re
from collections import Counter
from itertools import combinations


def _letters(text: str) -> list[str]:
    return [ch for ch in text if ch.isalpha()]


def first_letter(text: str, lowercase: bool = False) -> str:
    """Return the first alphabetic character of a string, optionally lowercased."""
    letters = _letters(text.strip())
    if not letters:
        raise ValueError(f"No letters found in {text!r}")
    ch = letters[0]
    return ch.lower() if lowercase else ch


def last_letter(text: str, lowercase: bool = False) -> str:
    """Return the last alphabetic character of a string, optionally lowercased."""
    letters = _letters(text.strip())
    if not letters:
        raise ValueError(f"No letters found in {text!r}")
    ch = letters[-1]
    return ch.lower() if lowercase else ch


def extract_character(text: str, position: int = 1) -> str:
    """Return the character at a 1-based position (negative positions count from the end)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Cannot extract a character from an empty string")
    if position == 0 or abs(position) > len(stripped):
        raise ValueError(f"Position {position} is out of range for string of length {len(stripped)}")
    return stripped[position - 1] if position > 0 else stripped[position]


def reverse_string(text: str) -> str:
    """Return the input string with its character order reversed."""
    return text[::-1]


def reverse_words(text: str) -> str:
    """Return the words of a string in reverse order."""
    return " ".join(reversed(text.split()))


def alphabetical_sort(text: str, keep_case: bool = False) -> str:
    """Return the letters of a string sorted alphabetically, ignoring spaces and punctuation."""
    letters = _letters(text)
    if keep_case:
        return "".join(sorted(letters, key=lambda c: (c.lower(), c.isupper())))
    return "".join(sorted(letters, key=str.lower)).lower()


def substring_extract(
    text: str, length: int, from_end: bool = False, ignore_spaces: bool = False
) -> str:
    """Return the first (or last, if from_end=True) `length` characters of a string."""
    cleaned = re.sub(r"\s+", "", text) if ignore_spaces else text.strip()
    if length <= 0:
        return ""
    return cleaned[-length:] if from_end else cleaned[:length]


def string_concatenate(parts: list[str], separator: str = "", lowercase: bool = False) -> str:
    """Concatenate strings with an optional separator, optionally converting to lowercase."""
    cleaned = [str(p).strip() for p in parts]
    if lowercase:
        cleaned = [p.lower() for p in cleaned]
    return separator.join(cleaned)


def longest_word(text: str) -> str:
    """Return the longest alphabetic word in a string (the first one if tied)."""
    words = re.findall(r"[A-Za-zÀ-ÿ]+(?:[-'][A-Za-zÀ-ÿ]+)*", text)
    if not words:
        raise ValueError(f"No words found in {text!r}")
    return max(words, key=len)


def alphabetical_run(text: str, mode: str = "consecutive") -> dict[str, object]:
    """Find the longest alphabetical letter run in a string.

    mode='consecutive': each letter immediately follows the previous in the alphabet (ab, abc).
    mode='nondecreasing': each letter is >= the previous in the alphabet (aab, abbc).
    Ties keep the earliest run. Returns {'run': substring, 'length': int}.
    """
    letters = _letters(text.lower())
    if not letters:
        return {"run": "", "length": 0}
    best_start = best_end = 0
    cur_start = 0
    for i in range(1, len(letters)):
        diff = ord(letters[i]) - ord(letters[i - 1])
        ok = (diff == 1) if mode == "consecutive" else (diff >= 0)
        if not ok:
            if (i - cur_start) > (best_end - best_start):
                best_start, best_end = cur_start, i
            cur_start = i
    if (len(letters) - cur_start) > (best_end - best_start):
        best_start, best_end = cur_start, len(letters)
    run = "".join(letters[best_start:best_end])
    return {"run": run, "length": len(run)}


def distinct_substrings(
    text: str, length: int = 2, lowercase: bool = False, contiguous: bool = False
) -> dict[str, object]:
    """Count distinct combinations of letters in their original order.

    By default counts order-preserving selections of `length` characters (e.g. for 'Kira'
    with length=2: Ki, Kr, Ka, ir, ia, ra). Set contiguous=True to count only adjacent substrings.
    """
    source = text.lower() if lowercase else text
    if contiguous:
        candidates = (source[i : i + length] for i in range(len(source) - length + 1))
    else:
        candidates = ("".join(source[i] for i in idxs) for idxs in combinations(range(len(source)), length))
    seen: list[str] = []
    for piece in candidates:
        if piece not in seen:
            seen.append(piece)
    return {"combinations": seen, "count": len(seen)}


def count_syllables(word: str) -> int:
    """Estimate the number of English syllables in a single word using standard vowel rules."""
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return 0
    exceptions = {
        "the": 1, "are": 1, "were": 1, "where": 1, "there": 1, "here": 1,
        "one": 1, "once": 1, "queue": 1, "people": 2, "leopard": 2,
    }
    if cleaned in exceptions:
        return exceptions[cleaned]
    groups = re.findall(r"[aeiouy]+", cleaned)
    count = len(groups)
    if cleaned.endswith("e") and not cleaned.endswith(("ee", "oe", "ye", "ue")):
        if len(cleaned) >= 3 and cleaned[-3] not in "aeiouy" and not cleaned.endswith("le"):
            count -= 1
        elif cleaned.endswith("le") and cleaned[-3] not in "aeiouy":
            count = max(1, count)
        elif len(cleaned) >= 2 and cleaned[-2] not in "aeiouy":
            count -= 1
    return max(1, count)
