"""Local ASCII and binary character encoding helpers."""


def ascii_code(character: str, lowercase: bool = True) -> int:
    """Return the decimal ASCII code of a character (lowercased by default)."""
    if not character:
        raise ValueError("Cannot compute ASCII code of an empty string")
    ch = character[0]
    if lowercase:
        ch = ch.lower()
    return ord(ch)


def char_to_binary(character: str, bit_length: int = 8, lowercase: bool = True) -> str:
    """Return the zero-padded binary ASCII representation of a character (8 bits by default)."""
    code = ascii_code(character, lowercase=lowercase)
    return format(code, f"0{bit_length}b")
