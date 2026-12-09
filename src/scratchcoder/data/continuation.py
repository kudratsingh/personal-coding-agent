"""Fingerprint-only overlap checks for adding documents to a frozen corpus."""

from __future__ import annotations

import ast
import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unicodedata import normalize

import numpy as np

from scratchcoder.data.filters import content_hash, words

_HEX = frozenset("0123456789abcdef")
_BANDS = (0, 16, 32, 48)
_NEAR_DISTANCE = 3
FINGERPRINT_KEYS = frozenset(
    {"content_sha256", "tokens_sha256", "normalized_sha256", "ast_sha256", "simhash64"}
)
POLICY = "continuation-fingerprint-v1"


def hex_digest(value: object, name: str, *, size: int = 64) -> str:
    if not isinstance(value, str) or len(value) != size or not set(value) <= _HEX:
        raise ValueError(f"{name} must be {size} lowercase hex characters")
    return value


def _optional_hex(value: object, name: str, size: int = 64) -> str | None:
    return None if value is None else hex_digest(value, name, size=size)


def _simhash(tokens: list[str]) -> str | None:
    if len(tokens) < 5:
        return None
    shingles = {" ".join(tokens[i : i + 5]) for i in range(len(tokens) - 4)}
    digests = b"".join(
        hashlib.blake2b(shingle.encode(), digest_size=8).digest() for shingle in shingles
    )
    bytes_by_shingle = np.frombuffer(digests, dtype=np.uint8).reshape(-1, 8)
    ones = np.unpackbits(bytes_by_shingle, axis=1).sum(axis=0)
    packed = np.packbits(ones > len(shingles) // 2)
    value = int.from_bytes(packed.tobytes(), "big")
    return f"{value:016x}"


@dataclass(frozen=True)
class Fingerprint:
    content_sha256: str
    tokens_sha256: str | None
    normalized_sha256: str
    ast_sha256: str | None
    simhash64: str | None

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Fingerprint:
        if set(row) != FINGERPRINT_KEYS:
            raise ValueError("fingerprint fields do not match the policy")
        return cls(
            hex_digest(row["content_sha256"], "full content hash"),
            _optional_hex(row["tokens_sha256"], "full token hash"),
            hex_digest(row["normalized_sha256"], "normalized hash"),
            _optional_hex(row["ast_sha256"], "Python AST hash"),
            _optional_hex(row["simhash64"], "SimHash", 16),
        )

    def exact_keys(self) -> Iterator[tuple[str, str]]:
        yield "content", self.content_sha256
        if self.tokens_sha256 is not None:
            yield "tokens", self.tokens_sha256
        yield "normalized", self.normalized_sha256
        if self.ast_sha256 is not None:
            yield "ast", self.ast_sha256


def fingerprint(text: str, *, domain: str, tokens_sha256: str | None) -> Fingerprint:
    """Use full, uncut source text. The caller supplies the full encoded token digest."""
    if domain not in ("web", "python"):
        raise ValueError("unknown fingerprint domain")
    normalized = normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
    folded = " ".join(normalized.casefold().split())
    parsed = None
    if domain == "python":
        try:
            parsed = content_hash(ast.dump(ast.parse(text), include_attributes=False))
        except SyntaxError:
            pass  # Exact, normalized and near-duplicate checks still cover unparsable text.
    return Fingerprint(
        content_hash(text),
        _optional_hex(tokens_sha256, "full token hash"),
        content_hash(folded),
        parsed,
        _simhash(words(normalized)),
    )


class FingerprintIndex:
    """On-disk exact and near indexes. Scope names are returned without identifying matches."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection
        self._db.executescript(
            """
            CREATE TABLE exact(kind TEXT NOT NULL, digest TEXT NOT NULL, scope TEXT NOT NULL,
              PRIMARY KEY(kind, digest, scope)) WITHOUT ROWID;
            CREATE TABLE near(band INTEGER NOT NULL, part INTEGER NOT NULL, digest TEXT NOT NULL,
              scope TEXT NOT NULL, PRIMARY KEY(band, part, digest, scope)) WITHOUT ROWID;
            CREATE TABLE source_rows(container BLOB NOT NULL, row_number TEXT NOT NULL,
              PRIMARY KEY(container, row_number)) WITHOUT ROWID;
            """
        )

    @classmethod
    @contextmanager
    def open(cls, path: Path) -> Iterator[FingerprintIndex]:
        with closing(sqlite3.connect(path)) as connection:
            yield cls(connection)

    def add(self, value: Fingerprint, scope: str) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO exact VALUES (?, ?, ?)",
            ((kind, digest, scope) for kind, digest in value.exact_keys()),
        )
        if value.simhash64 is not None:
            numeric = int(value.simhash64, 16)
            self._db.executemany(
                "INSERT OR IGNORE INTO near VALUES (?, ?, ?, ?)",
                ((band, (numeric >> band) & 0xFFFF, value.simhash64, scope) for band in _BANDS),
            )

    def add_source_row(self, container_sha256: str, row_number: int) -> None:
        result = self._db.execute(
            "INSERT OR IGNORE INTO source_rows VALUES (?, ?)",
            (bytes.fromhex(container_sha256), str(row_number)),
        )
        if result.rowcount != 1:
            raise ValueError("candidate repeats a source container row")

    def overlaps(self, value: Fingerprint) -> set[str]:
        result = {
            f"{scope}:{kind}"
            for kind, digest in value.exact_keys()
            for (scope,) in self._db.execute(
                "SELECT scope FROM exact WHERE kind=? AND digest=?", (kind, digest)
            )
        }
        if value.simhash64 is not None:
            numeric = int(value.simhash64, 16)
            for band in _BANDS:
                neighbors = self._db.execute(
                    "SELECT digest, scope FROM near WHERE band=? AND part=?",
                    (band, (numeric >> band) & 0xFFFF),
                )
                result.update(
                    f"{scope}:near"
                    for digest, scope in neighbors
                    if (numeric ^ int(digest, 16)).bit_count() <= _NEAR_DISTANCE
                )
        return result
