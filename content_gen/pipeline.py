"""Retrieve -> generate -> review, isolated per platform. Never publishes."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from content_gen.rag.generator import Generator
from content_gen.rag.retriever import Retriever
from content_gen.schemas import (
    ContentBrief, ContentGenError, DraftReviewer, PipelineResult, Platform, PlatformResult,
    RetrievalQuery, ReviewResult, TenantIsolationError,
)

logger = logging.getLogger(__name__)


class ContentPipeline:
    def __init__(
        self, retriever: Retriever, generator: Generator, reviewers: Sequence[DraftReviewer] = (),
        max_concurrency: int = 4, timeout_seconds: float = 90.0, token_budget: int = 2000,
    ) -> None:
        if max_concurrency < 1 or timeout_seconds <= 0:
            raise ValueError("max_concurrency and timeout_seconds must be positive")
        self._retriever = retriever
        self._generator = generator
        self._reviewers = tuple(reviewers)
        self._limit = asyncio.Semaphore(max_concurrency)
        self._timeout = timeout_seconds
        self._budget = token_budget

    async def _run_platform(self, brief: ContentBrief, platform: Platform) -> PlatformResult:
        try:
            async with self._limit, asyncio.timeout(self._timeout):
                context = await self._retriever.retrieve(RetrievalQuery(
                    tenant_id=brief.tenant_id, query=brief.brief, platform=platform,
                    category=brief.category, token_budget=self._budget,
                ))
                draft = await self._generator.generate(brief, context)
                reviews: list[ReviewResult] = []
                for reviewer in self._reviewers:  # ordered: cheap rules first
                    review = await reviewer.review(draft, context)
                    reviews.append(review)
                    if not review.passed:
                        break
            return PlatformResult(platform=platform, draft=draft, reviews=tuple(reviews))
        except TenantIsolationError:
            logger.critical("tenant isolation breach, tenant=%s", brief.tenant_id)
            raise
        except (ContentGenError, TimeoutError) as exc:
            logger.warning("generation failed tenant=%s platform=%s: %r", brief.tenant_id, platform, exc)
            return PlatformResult(platform=platform, error=f"{type(exc).__name__}: {exc}")

    async def run(self, brief: ContentBrief) -> PipelineResult:
        """Unexpected errors and isolation breaches propagate and cancel sibling tasks."""
        platforms = tuple(dict.fromkeys(brief.platforms))
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(self._run_platform(brief, p)) for p in platforms]
        except* TenantIsolationError as errors:
            raise TenantIsolationError("tenant isolation breach during pipeline run") from errors
        return PipelineResult(tenant_id=brief.tenant_id, results=tuple(t.result() for t in tasks))
