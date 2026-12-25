"""Chunk, embed and atomically replace tenant knowledge sources."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator

from content_gen.schemas import (
    Chunk, ChunkStore, Embedder, HeuristicTokenCounter, IngestDocument, IngestError,
    SourceType, TokenCounter,
)

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


class Chunker:
    def __init__(self, max_tokens: int = 300, counter: TokenCounter | None = None) -> None:
        if max_tokens < 20:
            raise ValueError("max_tokens must be at least 20")
        self._max = max_tokens
        self._counter = counter or HeuristicTokenCounter()

    def split(self, text: str, source_type: SourceType) -> list[str]:
        if source_type is SourceType.BANNED_CLAIM:
            # One claim per non-empty line; claims are atomic and never split.
            claims = [_BULLET.sub("", line).strip() for line in text.splitlines()]
            return [c for c in claims if c]
        if source_type is SourceType.TOP_POST and self._counter.count(text) <= self._max:
            return [text.strip()]
        return list(self._pack(self._units(text)))

    def _units(self, text: str) -> Iterator[str]:
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if self._counter.count(paragraph) <= self._max:
                yield paragraph
                continue
            for sentence in _SENTENCE_END.split(paragraph):
                if self._counter.count(sentence) <= self._max:
                    yield sentence
                else:
                    yield from self._pack(iter(self._hard_split(sentence)), " ")

    def _hard_split(self, sentence: str) -> Iterator[str]:
        for word in sentence.split():
            if self._counter.count(word) <= self._max:
                yield word
            else:  # unbroken token run (e.g. unspaced script)
                step = max(1, self._max // 2)
                yield from (word[i:i + step] for i in range(0, len(word), step))

    def _pack(self, units: Iterator[str], separator: str = "\n\n") -> Iterator[str]:
        current = ""
        for unit in units:
            candidate = f"{current}{separator}{unit}" if current else unit
            if current and self._counter.count(candidate) > self._max:
                yield current
                current = unit
            else:
                current = candidate
        if current:
            yield current


class Ingestor:
    def __init__(
        self, store: ChunkStore, embedder: Embedder,
        chunker: Chunker | None = None, batch_size: int = 64,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._store = store
        self._embedder = embedder
        self._chunker = chunker or Chunker()
        self._batch = batch_size

    async def ingest(self, document: IngestDocument) -> list[Chunk]:
        """Idempotent per (tenant_id, source_id): old chunks of the source are replaced."""
        texts = self._chunker.split(document.text, document.source_type)
        if not texts:
            raise IngestError(f"source {document.source_id!r} produced no chunks")

        vectors: list[tuple[float, ...]] = []
        for start in range(0, len(texts), self._batch):
            batch = texts[start:start + self._batch]
            result = await self._embedder.embed(batch)
            if len(result) != len(batch):
                raise IngestError("embedder returned the wrong number of vectors")
            vectors.extend(tuple(float(v) for v in row) for row in result)
        dimension = len(vectors[0])
        if any(len(v) != dimension or not all(map(math.isfinite, v)) for v in vectors):
            raise IngestError("embedder returned inconsistent or non-finite vectors")

        chunks = [
            Chunk(
                chunk_id=hashlib.sha256(
                    "\x1f".join((document.tenant_id, document.source_id, str(i), text)).encode()
                ).hexdigest()[:32],
                tenant_id=document.tenant_id,
                source_id=document.source_id,
                source_type=document.source_type,
                text=text,
                platform=document.platform,
                updated_at=document.updated_at,
                category=document.category,
                engagement_score=document.engagement_score,
                embedding=vector,
            )
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ]
        await self._store.replace_source(document.tenant_id, document.source_id, chunks)
        return chunks
