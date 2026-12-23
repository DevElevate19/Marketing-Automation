"""Tenant-isolated hybrid retrieval, plus in-memory and pgvector ChunkStore implementations."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Final, Protocol, cast

from content_gen.schemas import (
    Chunk, ChunkStore, ContentGenError, Embedder, HeuristicTokenCounter, Platform,
    RetrievalQuery, RetrievedContext, ScoredChunk, SourceType, TenantIsolationError,
    TokenBudgetError, TokenCounter,
)

_WORD = re.compile(r"\w+")
CHUNK_OVERHEAD_TOKENS: Final = 40  # id, type and JSON punctuation in the prompt


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.casefold()))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ContentGenError("embedding dimension mismatch")
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class InMemoryChunkStore:
    """Reference store for tests and local development. Data is partitioned by tenant."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, tuple[Chunk, ...]]] = {}

    async def replace_source(self, tenant_id: str, source_id: str, chunks: Sequence[Chunk]) -> None:
        if any(c.tenant_id != tenant_id or c.source_id != source_id for c in chunks):
            raise TenantIsolationError("chunk does not belong to the target tenant/source")
        self._data.setdefault(tenant_id, {})[source_id] = tuple(chunks)

    def _visible(self, tenant_id: str, platform: Platform) -> list[Chunk]:
        return [
            c for group in self._data.get(tenant_id, {}).values() for c in group
            if c.platform in (None, platform)
        ]

    async def search(
        self, tenant_id: str, embedding: Sequence[float], query_text: str,
        platform: Platform, category: str | None, top_k: int,
    ) -> Sequence[ScoredChunk]:
        terms = _words(query_text)
        scored = [
            ScoredChunk(
                chunk=c,
                vector_score=_cosine(embedding, c.embedding),
                keyword_score=len(terms & _words(c.text)) / len(terms) if terms else 0.0,
            )
            for c in self._visible(tenant_id, platform)
            if c.source_type is not SourceType.BANNED_CLAIM
            and (category is None or c.category in (None, category))
        ]
        by_vector = sorted(scored, key=lambda s: s.vector_score, reverse=True)[:top_k]
        by_keyword = sorted(
            (s for s in scored if s.keyword_score > 0), key=lambda s: s.keyword_score, reverse=True
        )[:top_k]
        return list({s.chunk.chunk_id: s for s in (*by_vector, *by_keyword)}.values())

    async def banned_claims(self, tenant_id: str, platform: Platform) -> Sequence[Chunk]:
        return sorted(
            (c for c in self._visible(tenant_id, platform) if c.source_type is SourceType.BANNED_CLAIM),
            key=lambda c: c.chunk_id,
        )


class PgConnection(Protocol):
    """Structural subset of asyncpg.Connection."""

    async def execute(self, query: str, *args: object) -> object: ...
    async def fetch(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...
    def transaction(self) -> AbstractAsyncContextManager[object]: ...


class PgPool(Protocol):
    def acquire(self) -> AbstractAsyncContextManager[PgConnection]: ...


PG_SCHEMA_SQL: Final = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS brand_chunks (
  tenant_id text NOT NULL, chunk_id text NOT NULL, source_id text NOT NULL,
  source_type text NOT NULL, platform text, category text,
  engagement_score double precision, updated_at timestamptz NOT NULL,
  body text NOT NULL, embedding vector NOT NULL,
  PRIMARY KEY (tenant_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS brand_chunks_source ON brand_chunks (tenant_id, source_id);
CREATE INDEX IF NOT EXISTS brand_chunks_fts ON brand_chunks USING gin (to_tsvector('simple', body));
ALTER TABLE brand_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE brand_chunks FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON brand_chunks;
CREATE POLICY tenant_isolation ON brand_chunks
  USING (tenant_id = current_setting('app.tenant_id', true))
  WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
"""

_COLUMNS: Final = (
    "tenant_id, chunk_id, source_id, source_type, platform, category, "
    "engagement_score, updated_at, body, embedding::text AS embedding"
)
_SEARCH_SQL: Final = f"""
WITH scoped AS (
  SELECT *, 1 - (embedding <=> $2::vector) AS vscore,
         ts_rank(to_tsvector('simple', body), q, 32) AS kscore
  FROM brand_chunks,
       to_tsquery('simple', $3) AS q
  WHERE tenant_id = $1 AND (platform IS NULL OR platform = $4)
    AND source_type <> 'banned_claim'
    AND ($5::text IS NULL OR category IS NULL OR category = $5)
)
SELECT {_COLUMNS}, vscore, kscore FROM (
  (SELECT * FROM scoped ORDER BY vscore DESC LIMIT $6)
  UNION
  (SELECT * FROM scoped WHERE kscore > 0 ORDER BY kscore DESC LIMIT $6)
) AS hits
"""


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vector) + "]"


def _row_to_chunk(row: Mapping[str, object]) -> Chunk:
    platform = row["platform"]
    return Chunk(
        tenant_id=str(row["tenant_id"]),
        chunk_id=str(row["chunk_id"]),
        source_id=str(row["source_id"]),
        source_type=SourceType(str(row["source_type"])),
        platform=None if platform is None else Platform(str(platform)),
        category=cast("str | None", row["category"]),
        engagement_score=cast("float | None", row["engagement_score"]),
        updated_at=cast(datetime, row["updated_at"]),
        text=str(row["body"]),
        embedding=tuple(float(v) for v in str(row["embedding"]).strip("[]").split(",")),
    )


class PgVectorChunkStore:
    """pgvector store. Filters by tenant in SQL AND sets app.tenant_id for RLS.

    Connect as a role without SUPERUSER/BYPASSRLS. Search is an exact scan within the
    tenant; add a fixed-dimension HNSW index once you have chosen an embedding model.
    """

    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    @staticmethod
    async def _scope(conn: PgConnection, tenant_id: str) -> None:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)

    async def replace_source(self, tenant_id: str, source_id: str, chunks: Sequence[Chunk]) -> None:
        if any(c.tenant_id != tenant_id or c.source_id != source_id for c in chunks):
            raise TenantIsolationError("chunk does not belong to the target tenant/source")
        async with self._pool.acquire() as conn, conn.transaction():
            await self._scope(conn, tenant_id)
            await conn.execute(
                "DELETE FROM brand_chunks WHERE tenant_id = $1 AND source_id = $2", tenant_id, source_id
            )
            for c in chunks:
                await conn.execute(
                    "INSERT INTO brand_chunks (tenant_id, chunk_id, source_id, source_type, platform,"
                    " category, engagement_score, updated_at, body, embedding)"
                    " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::vector)",
                    c.tenant_id, c.chunk_id, c.source_id, c.source_type.value,
                    c.platform.value if c.platform else None, c.category, c.engagement_score,
                    c.updated_at, c.text, _vector_literal(c.embedding),
                )

    async def search(
        self, tenant_id: str, embedding: Sequence[float], query_text: str,
        platform: Platform, category: str | None, top_k: int,
    ) -> Sequence[ScoredChunk]:
        tsquery = " | ".join(sorted(_words(query_text)))  # \w+ tokens only, so safe syntax
        async with self._pool.acquire() as conn, conn.transaction():
            await self._scope(conn, tenant_id)
            rows = await conn.fetch(
                _SEARCH_SQL, tenant_id, _vector_literal(embedding), tsquery,
                platform.value, category, top_k,
            )
        return [
            ScoredChunk(
                chunk=_row_to_chunk(r),
                vector_score=float(cast(float, r["vscore"])),
                keyword_score=float(cast(float, r["kscore"])),
            )
            for r in rows
        ]

    async def banned_claims(self, tenant_id: str, platform: Platform) -> Sequence[Chunk]:
        async with self._pool.acquire() as conn, conn.transaction():
            await self._scope(conn, tenant_id)
            rows = await conn.fetch(
                f"SELECT {_COLUMNS} FROM brand_chunks WHERE tenant_id = $1"
                " AND source_type = 'banned_claim' AND (platform IS NULL OR platform = $2)"
                " ORDER BY chunk_id",
                tenant_id, platform.value,
            )
        return [_row_to_chunk(r) for r in rows]


class Retriever:
    def __init__(
        self, store: ChunkStore, embedder: Embedder, counter: TokenCounter | None = None,
        vector_weight: float = 0.7, near_duplicate_threshold: float = 0.9,
    ) -> None:
        if not 0.0 <= vector_weight <= 1.0:
            raise ValueError("vector_weight must be in [0, 1]")
        self._store = store
        self._embedder = embedder
        self._counter = counter or HeuristicTokenCounter()
        self._weight = vector_weight
        self._threshold = near_duplicate_threshold

    def _cost(self, chunk: Chunk) -> int:
        return self._counter.count(chunk.text) + CHUNK_OVERHEAD_TOKENS

    def _is_duplicate(self, words: frozenset[str], seen: list[frozenset[str]]) -> bool:
        return any(
            words == other or (words | other and len(words & other) / len(words | other) >= self._threshold)
            for other in seen
        )

    async def retrieve(self, query: RetrievalQuery) -> RetrievedContext:
        vectors = await self._embedder.embed([query.query])
        if len(vectors) != 1:
            raise ContentGenError("embedder must return exactly one query vector")
        claims = await self._store.banned_claims(query.tenant_id, query.platform)
        hits = await self._store.search(
            query.tenant_id, vectors[0], query.query, query.platform, query.category, query.top_k
        )
        # Defence in depth: never trust a store implementation with isolation.
        if any(c.tenant_id != query.tenant_id for c in (*claims, *(h.chunk for h in hits))):
            raise TenantIsolationError("store returned a chunk from another tenant")

        selected: list[ScoredChunk] = []
        seen: list[frozenset[str]] = []
        used = 0
        # Banned claims are mandatory: never ranked out, deduplicated only on exact text.
        exact: set[str] = set()
        for claim in claims:
            key = " ".join(claim.text.casefold().split())
            if key in exact:
                continue
            exact.add(key)
            used += self._cost(claim)
            selected.append(ScoredChunk(chunk=claim, vector_score=0.0, keyword_score=0.0, score=1.0))
        if used > query.token_budget:
            raise TokenBudgetError(f"banned claims need {used} tokens; budget is {query.token_budget}")

        ranked = sorted(
            (
                h.model_copy(update={"score": (
                    self._weight * h.vector_score
                    + (1 - self._weight) * h.keyword_score
                    + 0.05 * (h.chunk.engagement_score or 0.0)
                )})
                for h in hits
                if h.chunk.platform in (None, query.platform)
                and h.chunk.source_type is not SourceType.BANNED_CLAIM
            ),
            key=lambda h: (h.score, h.chunk.updated_at, h.chunk.chunk_id),
            reverse=True,
        )
        for hit in ranked:
            words = _words(hit.chunk.text)
            cost = self._cost(hit.chunk)
            if used + cost > query.token_budget or self._is_duplicate(words, seen):
                continue
            seen.append(words)
            selected.append(hit)
            used += cost
        return RetrievedContext(
            tenant_id=query.tenant_id, platform=query.platform,
            chunks=tuple(selected), token_count=used,
        )
