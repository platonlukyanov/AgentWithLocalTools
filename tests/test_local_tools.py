import pytest

from local_tools import counting, dates, encoding, math_tools, names, strings
from local_tools.registry import (
    build_local_tool_for_server_spec,
    call_local_for_server_tool,
    is_local_server_tool,
)


def test_extract_first_name():
    assert names.extract_first_name("Armand II") == "Armand"
    assert names.extract_first_name("Renald of Estin") == "Renald"
    assert names.extract_first_name("Dr. John A. Smith") == "John"
    assert names.extract_first_name("Empress Mirelle") == "Mirelle"
    assert names.extract_first_name("Cher") == "Cher"


def test_extract_last_name():
    assert names.extract_last_name("Dorian Keswick") == "Keswick"
    assert names.extract_last_name("Armand II") == "Armand"
    assert names.extract_last_name("Empress Mirelle") == "Mirelle"
    assert names.extract_last_name("John Smith Jr.") == "Smith"
    assert names.extract_last_name("Ludwig van Beethoven") == "van Beethoven"


def test_extract_middle_name_and_components():
    assert names.extract_middle_name("John A. Smith") == "A."
    assert names.extract_middle_name("John Smith") == ""
    assert names.extract_name_components("Dr. John A. Smith Jr.") == {
        "first": "John",
        "middle": "A.",
        "last": "Smith",
    }


def test_first_and_last_letter():
    assert strings.first_letter("Sophie", lowercase=True) == "s"
    assert strings.last_letter("Keswick", lowercase=True) == "k"
    assert strings.last_letter("Mary Jane", lowercase=True) == "e"
    assert strings.first_letter("The Glass Ferry") == "T"


def test_extract_character():
    assert strings.extract_character("abcd", 1) == "a"
    assert strings.extract_character("abcd", -1) == "d"
    with pytest.raises(ValueError):
        strings.extract_character("abc", 5)


def test_reverse_and_alphabetical_sort():
    assert strings.reverse_string("1934") == "4391"
    assert strings.reverse_string("Keswick") == "kciwseK"
    assert strings.alphabetical_sort("Brecht") == "bcehrt"
    assert strings.alphabetical_sort("Meadow", keep_case=True) == "adeMow"


def test_substring_extract():
    assert strings.substring_extract("University of California", 10, ignore_spaces=True) == (
        "University"
    )
    assert strings.substring_extract("abcdef", 3) == "abc"
    assert strings.substring_extract("abcdef", 3, from_end=True) == "def"


def test_string_concatenate():
    assert strings.string_concatenate(["a", "b"], lowercase=True) == "ab"
    assert strings.string_concatenate(["199", "1"], separator="-") == "199-1"


def test_longest_word():
    assert strings.longest_word("The Massachusetts Institute of Technology") == "Massachusetts"
    assert strings.longest_word("New York University") == "University"


def test_alphabetical_run_consecutive_and_nondecreasing():
    assert strings.alphabetical_run("xbcdefghyz") == {"run": "bcdefgh", "length": 7}
    assert strings.alphabetical_run("abba") == {"run": "ab", "length": 2}
    assert strings.alphabetical_run("abba", mode="nondecreasing") == {
        "run": "abb",
        "length": 3,
    }
    assert strings.alphabetical_run("aabbcc", mode="nondecreasing") == {
        "run": "aabbcc",
        "length": 6,
    }
    assert strings.alphabetical_run("dcba") == {"run": "d", "length": 1}


def test_distinct_substrings():
    assert strings.distinct_substrings("Kira", length=2) == {
        "combinations": ["Ki", "Kr", "Ka", "ir", "ia", "ra"],
        "count": 6,
    }
    assert strings.distinct_substrings("Anna", length=2) == {
        "combinations": ["An", "Aa", "nn", "na"],
        "count": 4,
    }
    assert strings.distinct_substrings("Banana", length=2, lowercase=True) == {
        "combinations": ["ba", "bn", "an", "aa", "na", "nn"],
        "count": 6,
    }
    assert strings.distinct_substrings("Kira", length=2, contiguous=True) == {
        "combinations": ["Ki", "ir", "ra"],
        "count": 3,
    }


def test_count_syllables():
    assert strings.count_syllables("Keswick") == 2
    assert strings.count_syllables("Winterbourne") == 3
    assert strings.count_syllables("Smith") == 1


def test_string_and_combined_length():
    assert counting.string_length("Mary Jane") == 8
    assert counting.string_length("Mary Jane", letters_only=False) == 9
    assert counting.combined_length(["John", "Smith"]) == 9
    assert counting.combined_length(["Ann", "Lee"]) == 6


def test_count_characters_vowels_consonants():
    assert counting.count_character("Banana", "a") == 3
    assert counting.count_character("Banana", "B") == 1
    assert counting.count_character("Banana", "b", case_sensitive=True) == 0
    assert counting.count_vowels("Eleanor") == 4
    assert counting.count_consonants("Eleanor") == 3


def test_unique_and_repeated_letters():
    assert counting.count_unique_letters("Banana") == 3
    assert counting.count_repeated_letters("Keswick") == 1
    assert counting.count_repeated_letters("Banana") == 2
    assert counting.count_repeated_letters("Smith") == 0


def test_ascii_and_binary():
    assert encoding.ascii_code("s") == 115
    assert encoding.ascii_code("S") == 115
    assert encoding.ascii_code("A", lowercase=False) == 65
    assert encoding.char_to_binary("a") == "01100001"
    assert encoding.char_to_binary("A") == "01100001"
    assert encoding.char_to_binary("S", lowercase=False) == "01010011"


def test_arithmetic_and_sum():
    assert math_tools.arithmetic("subtract", [5, 3]) == 2
    assert math_tools.arithmetic("multiply", [8, 4391]) == 35128
    assert math_tools.arithmetic("add", [1, 2, 3]) == 6
    assert math_tools.arithmetic("divide", [10, 4]) == 2.5
    assert math_tools.arithmetic("abs_difference", [3, 7]) == 4
    assert math_tools.sum_numbers([1, 2, 3, 4]) == 10


def test_digit_sum_product_and_date_digit_sum():
    assert math_tools.digit_sum(1994) == 23
    assert math_tools.digit_product(1984) == 288
    assert math_tools.date_digit_sum("14 March 1892") == 28
    assert math_tools.date_digit_sum("1892-03-14") == 28


def test_reverse_number_and_prime_factors():
    assert math_tools.reverse_number(1934) == 4391
    assert math_tools.prime_factorization(1994) == [2, 997]
    assert math_tools.sum_distinct_prime_factors(1994) == 999
    assert math_tools.prime_factorization(1892) == [2, 11, 43]
    assert math_tools.sum_distinct_prime_factors(1892) == 56


def test_closest_palindrome():
    assert math_tools.closest_palindrome(1994) == 1991
    assert math_tools.closest_palindrome(1989) == 1991
    assert math_tools.closest_palindrome(2000) == 2002
    assert math_tools.closest_palindrome(1917) == 1881
    assert math_tools.closest_palindrome(1999) == 2002
    assert math_tools.closest_palindrome(2002) == 2002


def test_dates():
    assert dates.day_of_week("1892-03-14") == "Monday"
    assert dates.day_of_week("March 14, 1892") == "Monday"
    assert dates.day_of_week("14 March 1892") == "Monday"
    assert dates.year_offset(1892, -1) == 1891
    assert dates.year_offset(1892, 1) == 1893


def test_registry_local_server_tool_dispatch():
    assert is_local_server_tool("extract_first_name")
    assert is_local_server_tool("char_to_binary")
    assert is_local_server_tool("closest_palindrome_finder")
    assert not is_local_server_tool("composer_lookup")
    assert not is_local_server_tool("genealogy_query")

    assert call_local_for_server_tool("extract_first_name", {"full_name": "Armand II"}) == "Armand"
    assert (
        call_local_for_server_tool(
            "char_to_binary", {"characters": "a", "bit_length": 8, "output_format": "binary"}
        )
        == "01100001"
    )
    assert (
        call_local_for_server_tool("ascii_lookup", {"characters": ["a"]}) == [97]
    )
    assert (
        call_local_for_server_tool("difference_calculator", {"number1": 5, "number2": 3}) == 2
    )
    assert call_local_for_server_tool("closest_palindrome_finder", {"year": 1994}) == 1991
    assert (
        call_local_for_server_tool(
            "distinct_combinations",
            {"input_string": "Kira", "combination_length": 2, "output_format": "integer"},
        )
        == 6
    )


def test_nondecreasing_edith_and_output_length():
    assert strings.alphabetical_run("Edith", mode="nondecreasing") == {
        "run": "dit",
        "length": 3,
    }
    assert call_local_for_server_tool(
        "longest_alphabetical_substring",
        {"input_string": "Edith", "mode": "nondecreasing", "output_format": "length"},
    ) == 3


def test_enhanced_year_calculator_direction_from_spec():
    previous_spec = {
        "name": "enhanced_year_calculator",
        "description": "Calculate a year offset.",
        "parameters": {
            "type": "object",
            "properties": {
                "year": {
                    "type": "integer",
                    "description": "The year for which the previous year is to be calculated.",
                }
            },
            "required": ["year"],
        },
    }
    next_spec = {
        "name": "enhanced_year_calculator",
        "description": "Calculate subsequent years.",
        "parameters": {
            "type": "object",
            "properties": {
                "current_year": {
                    "type": "integer",
                    "description": "The current year for which the next year(s) is to be calculated.",
                },
                "number_of_years": {"type": "integer"},
            },
            "required": ["current_year"],
        },
    }
    prev_tool = build_local_tool_for_server_spec(previous_spec)
    next_tool = build_local_tool_for_server_spec(next_spec)
    assert prev_tool.invoke({"year": 1975}) == 1974
    assert next_tool.invoke({"current_year": 1999, "number_of_years": 1}) == 2000


def test_digit_extractors_local():
    assert math_tools.first_digit("1975") == "1"
    assert math_tools.first_digit("1975", output_format="integer") == 1
    assert math_tools.last_digit("1975") == "5"
    assert math_tools.last_digit("1975", digits_to_extract=2) == "75"
    assert call_local_for_server_tool("first_digit_extractor_v2", {"number": "1975"}) == "1"
    assert (
        call_local_for_server_tool(
            "last_digit_extractor", {"number": "1975", "output_format": "string"}
        )
        == "5"
    )
