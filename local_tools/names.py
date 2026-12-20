"""Local helpers for splitting personal names into components."""

import re

TITLES = {
    "mr", "mrs", "ms", "miss", "dr", "doctor", "prof", "professor", "sir", "dame",
    "king", "queen", "prince", "princess", "emperor", "empress", "president",
    "governor", "senator", "captain", "capt", "rev", "reverend", "father", "lord",
    "lady", "duke", "duchess", "archduke", "archduchess", "saint", "st",
}

SUFFIXES = {
    "jr", "sr", "i", "ii", "iii", "iv", "v", "vi", "vii", "phd", "md", "esq",
    "junior", "senior",
}

PARTICLES = {"van", "von", "de", "del", "della", "da", "di", "la", "le", "bin", "ibn"}


def _clean_tokens(full_name: str) -> list[str]:
    name = full_name.strip()
    name = re.sub(r"^['\"]|['\"]$", "", name).strip()
    tokens = [t for t in name.split() if t]
    while tokens and tokens[0].lower().rstrip(".") in TITLES:
        tokens.pop(0)
    while len(tokens) > 1 and tokens[-1].lower().rstrip(".") in SUFFIXES:
        tokens.pop()
    if tokens:
        tokens[-1] = tokens[-1].rstrip(",.")
    return tokens


def extract_first_name(full_name: str) -> str:
    """Return the first given name of a person, ignoring titles such as Dr. or Empress."""
    tokens = _clean_tokens(full_name)
    return tokens[0] if tokens else ""


def extract_middle_name(full_name: str) -> str:
    """Return the middle name(s) or initial(s) of a person, or an empty string if none."""
    tokens = _clean_tokens(full_name)
    if len(tokens) <= 2:
        return ""
    return " ".join(tokens[1:-1])


def extract_last_name(full_name: str) -> str:
    """Return the surname of a person, keeping lowercase prefixes (e.g. van Beethoven)."""
    tokens = _clean_tokens(full_name)
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    if tokens[-2].lower() == "of":
        return tokens[-1]
    start = len(tokens) - 1
    while start > 0 and tokens[start - 1].lower() in PARTICLES:
        start -= 1
    return " ".join(tokens[start:])


def extract_name_components(full_name: str) -> dict[str, str]:
    """Return a dictionary with 'first', 'middle', and 'last' components of a full name."""
    return {
        "first": extract_first_name(full_name),
        "middle": extract_middle_name(full_name),
        "last": extract_last_name(full_name),
    }
