"""Local helpers for counting characters, vowels, consonants, and letter frequencies."""

from collections import Counter

VOWELS = set("aeiou")


def string_length(text: str, letters_only: bool = True) -> int:
    """Return the length of a string; by default counts only letters (ignoring spaces/punctuation)."""
    if letters_only:
        return sum(1 for ch in text if ch.isalpha())
    return len(text)


def combined_length(parts: list[str]) -> int:
    """Return the total number of letters across all provided strings."""
    return sum(string_length(part, letters_only=True) for part in parts)


def count_character(text: str, character: str, case_sensitive: bool = False) -> int:
    """Count how many times a specific character appears in a string."""
    if not character:
        return 0
    target = character if case_sensitive else character.lower()
    source = text if case_sensitive else text.lower()
    return source.count(target)


def count_vowels(text: str) -> int:
    """Count English vowels (a, e, i, o, u), case-insensitively."""
    return sum(1 for ch in text.lower() if ch in VOWELS)


def count_consonants(text: str) -> int:
    """Count consonant letters (alphabetic characters other than a, e, i, o, u)."""
    return sum(1 for ch in text.lower() if ch.isalpha() and ch not in VOWELS)


def count_unique_letters(text: str) -> int:
    """Count the number of distinct letters in a string, case-insensitively."""
    return len({ch for ch in text.lower() if ch.isalpha()})


def count_repeated_letters(text: str) -> int:
    """Count how many distinct letters occur more than once in a string, case-insensitively."""
    counts = Counter(ch for ch in text.lower() if ch.isalpha())
    return sum(1 for freq in counts.values() if freq > 1)
