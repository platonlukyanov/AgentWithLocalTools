"""Registry mapping server utility tool names to local implementations."""

from typing import Any, Callable

from langchain_core.tools import StructuredTool

from local_tools import counting, dates, encoding, math_tools, names, strings

SERVER_PREFERRED_TOOLS = frozenset({"syllable_counter"})

SERVER_TOOL_ALIASES: dict[str, str] = {
    "extract_first_name": "extract_first_name",
    "extract_last_name": "extract_last_name",
    "extract_name_components": "extract_name_components",
    "extract_name_component": "extract_name_component",
    "first_letter_extractor": "first_letter",
    "first_letter_extractor_v2": "first_letter",
    "advanced_first_letter_extractor": "first_letter",
    "enhanced_first_letter_extractor": "first_letter",
    "extract_first_letter": "first_letter",
    "get_last_letter": "last_letter",
    "last_letter_extractor": "last_letter",
    "last_letter_extractor_v2": "last_letter",
    "extract_last_letter": "last_letter",
    "extract_last_letter_v2": "last_letter",
    "extract_last_character": "last_letter",
    "extract_last_character_v2": "last_letter",
    "get_last_character": "last_letter",
    "extract_character": "extract_character",
    "character_extractor_v2": "extract_character",
    "reverse_string": "reverse_string",
    "reverse_order": "reverse_string",
    "reverse_number": "reverse_number",
    "enhanced_alphabetical_sorter": "alphabetical_sort",
    "alphabetical_sorter": "alphabetical_sort",
    "substring_extractor": "substring_extract",
    "string_concatenator": "string_concatenate",
    "advanced_string_concatenator": "string_concatenate",
    "find_longest_word": "longest_word",
    "longest_word_finder": "longest_word",
    "longest_alphabetical_substring": "alphabetical_run",
    "distinct_combinations": "distinct_substrings",
    "syllable_counter": "count_syllables",
    "string_length_counter": "string_length",
    "string_length_calculator": "string_length",
    "count_letters": "string_length",
    "sum_string_lengths_v2": "combined_length",
    "enhanced_combined_length_calculator": "combined_length",
    "count_repeated_characters": "count_repeated_letters",
    "count_repeated_letters": "count_repeated_letters",
    "unique_letter_counter": "count_unique_letters",
    "enhanced_unique_letter_counter": "count_unique_letters",
    "enhanced_unique_character_counter": "count_unique_letters",
    "consonant_counter": "count_consonants",
    "advanced_consonant_counter": "count_consonants",
    "vowel_counter_plus": "count_vowels",
    "char_to_binary": "char_to_binary",
    "character_to_binary": "char_to_binary",
    "ascii_lookup": "ascii_code",
    "ascii_lookup_plus": "ascii_code",
    "ascii_converter": "ascii_code",
    "ascii_converter_plus": "ascii_code",
    "enhanced_ascii_code_finder": "ascii_code",
    "difference_calculator": "abs_difference",
    "calculate_difference": "abs_difference",
    "advanced_difference_calculator": "abs_difference",
    "advanced_arithmetic": "arithmetic",
    "advanced_arithmetic_calculator": "arithmetic",
    "advanced_sum_calculator": "sum_numbers",
    "sum_calculator": "sum_numbers",
    "digit_sum_calculator": "digit_sum",
    "date_digit_sum": "date_digit_sum",
    "digit_product_calculator": "digit_product",
    "first_digit_extractor": "first_digit",
    "first_digit_extractor_v2": "first_digit",
    "last_digit_extractor": "last_digit",
    "prime_factorization": "prime_factorization",
    "prime_factorizer": "prime_factorization",
    "closest_palindrome_finder": "closest_palindrome",
    "find_closest_palindrome": "closest_palindrome",
    "next_year_calculator": "next_year",
    "enhanced_previous_year_calculator": "previous_year",
    "enhanced_year_calculator": "year_offset",
    "enhanced_day_of_week_calculator": "day_of_week",
    "character_counter": "character_counter",
    "letter_counter": "letter_counter",
    "advanced_letter_counter": "letter_counter",
}


def _first_present(arguments: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in arguments and arguments[key] is not None and arguments[key] != "":
            return arguments[key]
    return None


def _is_lower(arguments: dict[str, Any]) -> bool:
    case_sensitive = arguments.get("case_sensitive")
    if case_sensitive is not None:
        return not bool(case_sensitive)
    if str(arguments.get("output_case", "")).lower() == "lower":
        return True
    if str(arguments.get("case_conversion", "")).lower() == "lower":
        return True
    if str(arguments.get("case_transformation", "")).lower() == "lower":
        return True
    return True


def _handle_name_component(arguments: dict[str, Any]) -> str:
    full_name = str(_first_present(arguments, ("full_name", "name", "input", "names")) or "")
    if isinstance(arguments.get("names"), list):
        full_name = str(arguments["names"][0])
    component = str(arguments.get("component", "first")).lower()
    if "last" in component or "sur" in component or "family" in component:
        return names.extract_last_name(full_name)
    if "middle" in component:
        return names.extract_middle_name(full_name)
    return names.extract_first_name(full_name)


def _handle_first_letter(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("name", "input", "names", "inputs", "text", "full_name"))
    lower = _is_lower(arguments)
    if isinstance(value, list):
        return [strings.first_letter(str(v), lowercase=lower) for v in value]
    return strings.first_letter(str(value or ""), lowercase=lower)


def _handle_last_letter(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("name", "input", "names", "inputs", "text", "full_name"))
    lower = _is_lower(arguments)
    if isinstance(value, list):
        return [strings.last_letter(str(v), lowercase=lower) for v in value]
    return strings.last_letter(str(value or ""), lowercase=lower)


def _handle_extract_character(arguments: dict[str, Any]) -> str:
    value = str(_first_present(arguments, ("input", "name", "text")) or "")
    pos = _first_present(arguments, ("custom_index", "position_index", "index"))
    if pos is None:
        pos_str = str(arguments.get("position", "-1")).lower()
        pos = 1 if pos_str in {"first", "start", "1"} else -1
    return strings.extract_character(value, int(pos))


def _handle_alphabetical_sort(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("input_string", "input", "names", "text"))
    keep_case = bool(arguments.get("case_sensitive", False))
    if isinstance(value, list):
        return [strings.alphabetical_sort(str(v), keep_case=keep_case) for v in value]
    return strings.alphabetical_sort(str(value or ""), keep_case=keep_case)


def _handle_substring(arguments: dict[str, Any]) -> str:
    value = str(_first_present(arguments, ("input", "text", "name")) or "")
    length = int(_first_present(arguments, ("length", "count", "num_characters")) or 1)
    position = str(arguments.get("position", "start")).lower()
    return strings.substring_extract(
        value,
        length,
        from_end=position in {"end", "last", "right"},
        ignore_spaces=bool(arguments.get("ignore_whitespace", True)),
    )


def _handle_concatenate(arguments: dict[str, Any]) -> str:
    parts = _first_present(arguments, ("strings", "inputs", "parts"))
    if parts is None:
        parts = [arguments[k] for k in ("first", "second", "string1", "string2") if k in arguments]
    if not isinstance(parts, list):
        parts = [str(parts)]
    sep = _first_present(arguments, ("separator", "delimiter"))
    if isinstance(sep, list):
        sep = sep[0] if sep else ""
    return strings.string_concatenate(
        [str(p) for p in parts],
        separator=str(sep or ""),
        lowercase=str(arguments.get("case_transformation", "")).lower() == "lower",
    )


def _handle_alphabetical_run(arguments: dict[str, Any]) -> Any:
    value = str(_first_present(arguments, ("input_string", "input", "text")) or "")
    mode = "consecutive"
    hint = str(arguments.get("mode", "")).lower()
    if "nondecreasing" in hint or "non_decreasing" in hint or "non-decreasing" in hint:
        mode = "nondecreasing"
    result = strings.alphabetical_run(value, mode=mode)
    output_format = str(arguments.get("output_format", "")).lower()
    if output_format == "length":
        return result["length"]
    return result


def _handle_distinct_substrings(arguments: dict[str, Any]) -> Any:
    value = str(_first_present(arguments, ("input_string", "input", "text")) or "")
    if str(arguments.get("character_type_filter", "")).lower() == "alphabetic":
        value = "".join(ch for ch in value if ch.isalpha())
    length = _first_present(arguments, ("combination_length", "length"))
    if isinstance(length, list):
        length = length[0] if length else 2
    result = strings.distinct_substrings(
        value,
        length=int(length or 2),
        lowercase=not bool(arguments.get("case_sensitive", True)),
        contiguous=bool(arguments.get("contiguous", False)),
    )
    combinations = result["combinations"]
    include = arguments.get("include_characters")
    exclude = arguments.get("exclude_characters")
    if include:
        required = set(str(include))
        combinations = [c for c in combinations if required.issubset(c)]
    if exclude:
        excluded = set(str(exclude))
        combinations = [c for c in combinations if not (excluded & set(c))]
    output_format = str(arguments.get("output_format", "integer")).lower()
    if output_format in {"integer", "count", "number", "int"}:
        return len(combinations)
    if output_format == "list":
        return combinations
    return {"combinations": combinations, "count": len(combinations)}


def _handle_string_length(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("input", "text", "name", "input_string"))
    letters_only = not bool(arguments.get("include_special_characters", False))
    if isinstance(value, list):
        return sum(strings_len for strings_len in (counting.string_length(str(v), letters_only) for v in value))
    return counting.string_length(str(value or ""), letters_only)


def _handle_combined_length(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("input", "names", "strings", "parts", "text"))
    if isinstance(value, list):
        return counting.combined_length([str(v) for v in value])
    return counting.combined_length([str(value or "")])


def _handle_character_counter(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("input", "text", "input_string", "input_strings"))
    if isinstance(value, list):
        value = "".join(str(v) for v in value)
    text = str(value or "")
    target = _first_present(arguments, ("characters", "letters", "character", "letter"))
    if target is not None:
        targets = target if isinstance(target, list) else [target]
        return sum(
            counting.count_character(text, str(t), case_sensitive=bool(arguments.get("case_sensitive", False)))
            for t in targets
        )
    return counting.string_length(text, letters_only=not bool(arguments.get("ignore_whitespace", True)))


def _handle_char_to_binary(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("character", "characters", "input", "text"))
    bit_length = int(arguments.get("bit_length") or arguments.get("pad_length") or 8)
    lower = _is_lower(arguments)
    if isinstance(value, list):
        return [encoding.char_to_binary(str(v), bit_length=bit_length, lowercase=lower) for v in value]
    return encoding.char_to_binary(str(value or ""), bit_length=bit_length, lowercase=lower)


def _handle_ascii_code(arguments: dict[str, Any]) -> Any:
    value = _first_present(arguments, ("characters", "character", "input", "text"))
    lower = _is_lower(arguments)
    if isinstance(value, list):
        return [encoding.ascii_code(str(v), lowercase=lower) for v in value]
    return encoding.ascii_code(str(value or ""), lowercase=lower)


def _handle_arithmetic(arguments: dict[str, Any]) -> float | int:
    op = str(_first_present(arguments, ("operation", "op")) or "add").lower()
    nums = _first_present(arguments, ("numbers", "operands"))
    if nums is None and "number1" in arguments and "number2" in arguments:
        nums = [arguments["number1"], arguments["number2"]]
    return math_tools.arithmetic(op, [float(n) if "." in str(n) else int(n) for n in (nums or [])])


def _handle_digit_sum(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("number", "year", "integer"))
    return math_tools.digit_sum(int(value))


def _handle_date_digit_sum(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("date_input", "date", "input"))
    return math_tools.date_digit_sum(str(value or ""))


def _handle_prime_factorization(arguments: dict[str, Any]) -> list[int]:
    value = _first_present(arguments, ("number", "year", "integer"))
    return math_tools.prime_factorization(int(value))


def _handle_sum_distinct_prime_factors(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("number", "year", "integer"))
    return math_tools.sum_distinct_prime_factors(int(value))


def _handle_closest_palindrome(arguments: dict[str, Any]) -> int:
    value = _first_present(arguments, ("input_number", "year", "number", "input"))
    return math_tools.closest_palindrome(int(value))


def _year_offset_is_previous(arguments: dict[str, Any]) -> bool:
    spec = arguments.get("_spec") or {}
    properties = (spec.get("parameters") or {}).get("properties") or {}
    param_desc = " ".join(
        str((properties.get(key) or {}).get("description", ""))
        for key in ("year", "current_year", "input_year")
    ).lower()
    name_text = f"{arguments.get('_tool_name', '')} {spec.get('name', '')}".lower()
    tool_desc = str(spec.get("description", "")).lower()
    for text in (param_desc, name_text, tool_desc):
        if "previous" in text or "preceding" in text:
            return True
        if "next year" in text or "subsequent" in text or "following year" in text:
            return False
    return False


def _handle_year_offset(arguments: dict[str, Any]) -> int:
    year = int(_first_present(arguments, ("year", "current_year", "input_year")) or 0)
    explicit = arguments.get("offset")
    if explicit is not None and int(explicit) < 0:
        return dates.year_offset(year, int(explicit))
    count = _first_present(arguments, ("number_of_years", "offset"))
    magnitude = abs(int(count)) if count is not None else 1
    return dates.year_offset(year, -magnitude if _year_offset_is_previous(arguments) else magnitude)


def _handle_day_of_week(arguments: dict[str, Any]) -> str:
    value = _first_present(arguments, ("date", "date_input", "input"))
    return dates.day_of_week(str(value or ""))


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "extract_first_name": lambda a: names.extract_first_name(str(_first_present(a, ("full_name", "name", "input", "text")) or (a.get("names") or [""])[0])),
    "extract_last_name": lambda a: names.extract_last_name(str(_first_present(a, ("full_name", "name", "input", "text")) or (a.get("names") or [""])[0])),
    "extract_name_components": lambda a: names.extract_name_components(str(_first_present(a, ("full_name", "name", "input")) or (a.get("names") or [""])[0])),
    "extract_name_component": _handle_name_component,
    "first_letter": _handle_first_letter,
    "last_letter": _handle_last_letter,
    "extract_character": _handle_extract_character,
    "reverse_string": lambda a: strings.reverse_string(str(_first_present(a, ("input", "text", "name")) or (a.get("input") if isinstance(a.get("input"), str) else (a.get("input") or [""])[0]))),
    "reverse_number": lambda a: math_tools.reverse_number(int(_first_present(a, ("number", "year", "input")) or 0)),
    "alphabetical_sort": _handle_alphabetical_sort,
    "substring_extract": _handle_substring,
    "string_concatenate": _handle_concatenate,
    "longest_word": lambda a: strings.longest_word(str(_first_present(a, ("input_string", "input", "text")) or "")),
    "alphabetical_run": _handle_alphabetical_run,
    "distinct_substrings": _handle_distinct_substrings,
    "count_syllables": lambda a: strings.count_syllables(str(_first_present(a, ("input", "word", "text")) or "")),
    "string_length": _handle_string_length,
    "combined_length": _handle_combined_length,
    "character_counter": _handle_character_counter,
    "letter_counter": _handle_character_counter,
    "count_repeated_letters": lambda a: counting.count_repeated_letters(str(_first_present(a, ("input", "text", "input_string")) or "")),
    "count_unique_letters": lambda a: counting.count_unique_letters(str(_first_present(a, ("input", "input_string", "text", "input_strings")) or "")),
    "count_consonants": lambda a: counting.count_consonants(str(_first_present(a, ("input", "text")) or "")),
    "count_vowels": lambda a: counting.count_vowels(" ".join(a["inputs"]) if isinstance(a.get("inputs"), list) else str(_first_present(a, ("input", "text")) or "")),
    "char_to_binary": _handle_char_to_binary,
    "ascii_code": _handle_ascii_code,
    "abs_difference": lambda a: math_tools.arithmetic("abs_difference", [a["number1"], a["number2"]]),
    "arithmetic": _handle_arithmetic,
    "sum_numbers": lambda a: math_tools.sum_numbers(list(a.get("numbers") or [])),
    "digit_sum": _handle_digit_sum,
    "date_digit_sum": _handle_date_digit_sum,
    "digit_product": lambda a: math_tools.digit_product(int(_first_present(a, ("year", "number")) or 0)),
    "first_digit": lambda a: math_tools.first_digit(
        _first_present(a, ("number", "year", "input", "text")) or "",
        strip_leading_zeros=bool(a.get("strip_leading_zeros", True)),
        output_format=a.get("output_format"),
    ),
    "last_digit": lambda a: math_tools.last_digit(
        _first_present(a, ("number", "year", "input", "text")) or "",
        digits_to_extract=int(a.get("digits_to_extract") or 1),
        output_format=a.get("output_format"),
    ),
    "prime_factorization": _handle_prime_factorization,
    "sum_distinct_prime_factors": _handle_sum_distinct_prime_factors,
    "closest_palindrome": _handle_closest_palindrome,
    "next_year": lambda a: dates.year_offset(int(_first_present(a, ("year", "current_year")) or 0), int(a.get("number_of_years", 1))),
    "previous_year": lambda a: dates.year_offset(int(_first_present(a, ("year", "current_year")) or 0), -1),
    "year_offset": _handle_year_offset,
    "day_of_week": _handle_day_of_week,
}


def is_local_server_tool(tool_name: str) -> bool:
    """Return True if the server tool name is a deterministic utility handled locally."""
    return tool_name in SERVER_TOOL_ALIASES


def call_local_for_server_tool(
    tool_name: str, arguments: dict[str, Any], *, spec: dict[str, Any] | None = None
) -> Any:
    """Execute a server-named utility tool locally using the provided arguments."""
    key = SERVER_TOOL_ALIASES[tool_name]
    payload = dict(arguments)
    if spec is not None:
        payload["_spec"] = spec
    return HANDLERS[key](payload)


def build_local_tool_for_server_spec(spec: dict[str, Any]) -> StructuredTool:
    """Create a StructuredTool that keeps the server schema but executes locally."""
    name = spec["name"]

    def run(**kwargs: Any) -> Any:
        return call_local_for_server_tool(name, kwargs, spec=spec)

    return StructuredTool.from_function(
        func=run,
        name=name,
        description=spec["description"],
        args_schema=spec["parameters"],
    )


def get_fallback_local_tools(covered_keys: set[str]) -> list[StructuredTool]:
    """Return core local tools not already provided by the task's server toolset."""
    candidates: list[tuple[str, Callable[..., Any]]] = [
        ("extract_first_name", names.extract_first_name),
        ("extract_last_name", names.extract_last_name),
        ("first_letter", strings.first_letter),
        ("last_letter", strings.last_letter),
        ("string_length", counting.string_length),
        ("count_character", counting.count_character),
        ("char_to_binary", encoding.char_to_binary),
        ("ascii_code", encoding.ascii_code),
        ("arithmetic", math_tools.arithmetic),
        ("closest_palindrome", math_tools.closest_palindrome),
        ("distinct_substrings", strings.distinct_substrings),
        ("count_syllables", strings.count_syllables),
    ]
    return [
        StructuredTool.from_function(func=func)
        for key, func in candidates
        if key not in covered_keys
    ]
