"""Shared Pydantic contracts, Protocols and errors. Imports nothing from sibling modules."""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Final, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, StringConstraints

TenantId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ContentGenError(Exception):
    """Base class for all expected content_gen failures."""


class TenantIsolationError(ContentGenError):
    """A record from another tenant surfaced. Always fatal; never swallow."""


class TokenBudgetError(ContentGenError):
    """Mandatory context does not fit the token budget."""


class IngestError(ContentGenError):
    pass


class LLMError(ContentGenError):
    """LLMClient adapters must wrap provider/transport failures in this."""


class GenerationError(ContentGenError):
    pass


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Platform(StrEnum):
    X = "x"
    INSTAGRAM = "instagram"
    FACEBOOK = "facebook"
    YOUTUBE = "youtube"


class SourceType(StrEnum):
    BRAND_VOICE = "brand_voice"
    PRODUCT_FACT = "product_fact"
    BANNED_CLAIM = "banned_claim"
    TOP_POST = "top_post"


class PlatformSpec(StrictModel):
    max_chars: int = Field(gt=0)
    max_hashtags: int = Field(ge=0)
    max_title_chars: int | None = None


# Late-2026 organic limits. X is the non-Premium limit. YouTube max_chars is the description.
PLATFORM_SPECS: Final[Mapping[Platform, PlatformSpec]] = MappingProxyType({
    Platform.X: PlatformSpec(max_chars=280, max_hashtags=2),  # 2 is a house style cap
    Platform.INSTAGRAM: PlatformSpec(max_chars=2200, max_hashtags=5),
    Platform.FACEBOOK: PlatformSpec(max_chars=63206, max_hashtags=30),  # house cap
    Platform.YOUTUBE: PlatformSpec(max_chars=5000, max_hashtags=60, max_title_chars=100),
})

URL_PATTERN: Final = re.compile(
    r"(?<![@\w.])(?:https?://[^\s<>\"']+|www\.[^\s<>\"']+|"
    r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"(?:com|net|org|io|co|ai|app|dev|ly|me|gg|in|uk|de|shop|store|info|biz|be|gl)"
    r"(?![\w@-])(?:/[^\s<>\"']*)?)",
    re.IGNORECASE,
)
HASHTAG_PATTERN: Final = re.compile(r"(?<![\w&])#(?=\w*[^\W\d_])\w+")


def x_weighted_length(text: str) -> int:
    """Approximate X counting: URLs weigh 23; wide characters and emoji code points weigh 2.

    Multi-code-point emoji are over-counted, which errs on the safe side.
    """
    normalized = unicodedata.normalize("NFC", text)
    urls = URL_PATTERN.findall(normalized)
    total = 23 * len(urls)
    for char in URL_PATTERN.sub("", normalized):
        cp = ord(char)
        light = cp <= 0x10FF or 0x2000 <= cp <= 0x200D or 0x2010 <= cp <= 0x201F or 0x2032 <= cp <= 0x2037
        total += 1 if light else 2
    return total


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """Conservative estimate (UTF-8 bytes / 3). Inject a real tokenizer for exact budgets."""

    def count(self, text: str) -> int:
        return math.ceil(len(text.encode("utf-8")) / 3)


class IngestDocument(StrictModel):
    tenant_id: TenantId
    source_id: NonEmptyStr
    source_type: SourceType
    text: NonEmptyStr
    platform: Platform | None = None
    updated_at: AwareDatetime
    category: str | None = None
    engagement_score: float | None = Field(default=None, ge=0.0, le=1.0)


class Chunk(StrictModel):
    chunk_id: NonEmptyStr
    tenant_id: TenantId
    source_id: NonEmptyStr
    source_type: SourceType
    text: NonEmptyStr
    platform: Platform | None
    updated_at: datetime
    category: str | None = None
    engagement_score: float | None = None
    embedding: tuple[float, ...] = Field(min_length=1)


class ScoredChunk(StrictModel):
    chunk: Chunk
    vector_score: float
    keyword_score: float
    score: float = 0.0


class RetrievalQuery(StrictModel):
    tenant_id: TenantId
    query: NonEmptyStr
    platform: Platform
    category: str | None = None
    token_budget: int = Field(default=2000, ge=100)
    top_k: int = Field(default=24, ge=1, le=200)


class RetrievedContext(StrictModel):
    tenant_id: TenantId
    platform: Platform
    chunks: tuple[ScoredChunk, ...]
    token_count: int


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class ChunkStore(Protocol):
    """Every operation is tenant-scoped by construction."""

    async def replace_source(self, tenant_id: str, source_id: str, chunks: Sequence[Chunk]) -> None: ...

    async def search(
        self, tenant_id: str, embedding: Sequence[float], query_text: str,
        platform: Platform, category: str | None, top_k: int,
    ) -> Sequence[ScoredChunk]: ...

    async def banned_claims(self, tenant_id: str, platform: Platform) -> Sequence[Chunk]:
        """Return every applicable banned claim, without ranking or truncation."""
        ...


class LLMRequest(StrictModel):
    """Adapters MUST send static_system first (cacheable prefix), then dynamic_context, then user_message."""

    static_system: str
    dynamic_context: str
    user_message: str
    schema_name: str
    json_schema: dict[str, JsonValue]
    max_output_tokens: int = Field(default=2000, gt=0)


class LLMClient(Protocol):
    async def complete_json(self, request: LLMRequest) -> str:
        """Return raw JSON text using native structured output (no assistant prefill). Raise LLMError."""
        ...


class ContentBrief(StrictModel):
    tenant_id: TenantId
    brief: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    platforms: tuple[Platform, ...] = Field(min_length=1)
    category: str | None = None
    audience: str | None = Field(default=None, max_length=500)
    link_url: str | None = Field(default=None, max_length=2000)
    active_eval_notes: str | None = None


class DraftContent(StrictModel):
    """Model output. All fields are required so strict structured-output modes accept the schema."""

    platform: Platform
    hook: NonEmptyStr
    body: NonEmptyStr
    title: str | None
    hashtags: list[str]
    used_chunk_ids: list[str]

    def rendered_text(self) -> str:
        """Exact publishable text: body (which opens with the hook) plus hashtags."""
        tags = " ".join(self.hashtags)
        return f"{self.body}\n\n{tags}" if tags else self.body


class Draft(StrictModel):
    draft_id: str
    tenant_id: TenantId
    content: DraftContent
    created_at: AwareDatetime
    context_chunk_ids: tuple[str, ...]


class ReviewResult(StrictModel):
    passed: bool
    violated_rule_ids: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()


class DraftReviewer(Protocol):
    """Implemented by the Stage 2 evaluation layers."""

    async def review(self, draft: Draft, context: RetrievedContext) -> ReviewResult: ...


class PlatformResult(StrictModel):
    platform: Platform
    draft: Draft | None = None
    reviews: tuple[ReviewResult, ...] = ()
    error: str | None = None

    @property
    def publishable(self) -> bool:
        """True only if at least one reviewer ran and all passed."""
        return self.draft is not None and bool(self.reviews) and all(r.passed for r in self.reviews)


class PipelineResult(StrictModel):
    tenant_id: TenantId
    results: tuple[PlatformResult, ...]
