"""Composition root: wires settings, database, gateway and services together."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property

from sqlalchemy.engine import Engine

from .analytics.goals import GoalService
from .categorization.llm import LLMCategorizer
from .categorization.pipeline import CategorizationPipeline, CategorizationReport
from .config import Settings
from .copilot.agent import Copilot
from .db import init_db, make_engine
from .gateway import LLMGateway, build_gateway
from .ingestion.sync import SyncResult, build_source, sync_transactions


@dataclass
class FinanceApp:
    settings: Settings
    engine: Engine
    today: date | None = None

    @classmethod
    def create(cls, settings: Settings | None = None, today: date | None = None) -> FinanceApp:
        settings = settings or Settings.from_env()
        engine = make_engine(settings.database_url)
        init_db(engine)
        return cls(settings, engine, today)

    @cached_property
    def gateway(self) -> LLMGateway:
        return build_gateway(self.engine, self.settings)

    @cached_property
    def copilot(self) -> Copilot:
        return Copilot(self.engine, self.gateway, today=self.today)

    @property
    def goals(self) -> GoalService:
        return GoalService(self.engine, today=self.today)

    def sync(
        self, source: str | None = None, categorize: bool = True
    ) -> tuple[SyncResult, CategorizationReport | None]:
        src = build_source(self.settings, self.engine, prefer=source, today=self.today)
        result = sync_transactions(self.engine, src)
        report = self.categorize() if categorize else None
        return result, report

    def categorize(self, recategorize_all: bool = False) -> CategorizationReport:
        pipeline = CategorizationPipeline(
            self.engine,
            LLMCategorizer(self.gateway, batch_size=self.settings.llm_batch_size),
            confidence_threshold=self.settings.llm_confidence_threshold,
        )
        return pipeline.run(recategorize_all=recategorize_all)
