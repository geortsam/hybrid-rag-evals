"""Token counters used to size chunks.

``regex`` is exact, dependency-free and offline (tests, CI). ``tiktoken`` encodings
match OpenAI-family models; note tiktoken downloads its BPE file on first use unless
``TIKTOKEN_CACHE_DIR`` points at a pre-populated cache (bake it into the image).
"""

import re
from functools import lru_cache
from typing import Any, Protocol

_REGEX_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Tokenizer(Protocol):
    @property
    def name(self) -> str: ...

    def count(self, text: str) -> int: ...


class RegexTokenizer:
    """Words and individual punctuation marks. Whitespace never forms a token, so counts
    are additive across whitespace boundaries - which makes chunk-size bounds exact."""

    @property
    def name(self) -> str:
        return "regex"

    def count(self, text: str) -> int:
        return len(_REGEX_TOKEN.findall(text))


class TiktokenTokenizer:
    def __init__(self, encoding: str) -> None:
        import tiktoken

        self._name = encoding
        self._enc: Any = tiktoken.get_encoding(encoding)

    @property
    def name(self) -> str:
        return self._name

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))


@lru_cache(maxsize=8)
def get_tokenizer(name: str) -> Tokenizer:
    if name == "regex":
        return RegexTokenizer()
    return TiktokenTokenizer(name)
