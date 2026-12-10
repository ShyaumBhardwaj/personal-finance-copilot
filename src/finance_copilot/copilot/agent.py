"""The copilot: a function-calling loop over the spend-data tools, with persistent sessions.

Each turn: load the session history from the database, append the user's message, then alternate
model calls and tool executions until the model answers in text (or a step limit is hit). Every
message, including tool calls and results, is persisted, so a session can be resumed later and goals
created in one session are visible in the next.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Engine

from ..analytics.goals import GoalService
from ..db import accounts, chat_messages, chat_sessions, utcnow
from ..gateway import LLMGateway, LLMRequest, Message
from .tools import ToolContext, execute_tool, tool_specs

SYSTEM_PROMPT = """You are a personal finance copilot. You answer questions about the user's own \
bank and card transactions using the tools provided; the tools read a database of their real data.

Today is {today}. Linked accounts: {accounts}.

How to work:
- Always get numbers from tools. Never estimate or invent amounts, dates or merchants.
- Resolve relative dates ("this month", "last 3 months") into explicit start/end dates yourself.
- Prefer the specific tools; use run_sql only for questions they can't answer.
- Spending excludes income and transfers between the user's own accounts.
- When the user states a goal or a budget, save it with create_goal so it persists across sessions.
- If a tool returns an error, fix the arguments and try again, or explain what is missing.

Style: lead with the direct answer and the key figure, then brief supporting detail. Use plain \
dollar amounts. Point out anything that looks actionable (a duplicate charge, a price increase, a \
goal falling behind). You are not a licensed financial advisor; don't give investment advice.

{goals}"""

MAX_STEPS = 8


@dataclass
class TurnResult:
    session_id: str
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    steps: int = 0


class Copilot:
    def __init__(self, engine: Engine, gateway: LLMGateway, today: date | None = None):
        self.engine = engine
        self.gateway = gateway
        self._today = today

    @property
    def today(self) -> date:
        return self._today or date.today()

    # -- sessions -----------------------------------------------------------------------------
    def new_session(self, title: str | None = None) -> str:
        session_id = uuid.uuid4().hex[:12]
        with self.engine.begin() as conn:
            conn.execute(insert(chat_sessions).values(id=session_id, title=title))
        return session_id

    def history(self, session_id: str) -> list[Message]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(chat_messages.c.payload)
                .where(chat_messages.c.session_id == session_id)
                .order_by(chat_messages.c.id)
            ).fetchall()
        return [Message.from_dict(r.payload) for r in rows]

    def _ensure_session(self, session_id: str | None, first_message: str) -> str:
        if session_id:
            with self.engine.connect() as conn:
                exists = conn.execute(
                    select(chat_sessions.c.id).where(chat_sessions.c.id == session_id)
                ).first()
            if exists:
                return session_id
            with self.engine.begin() as conn:
                conn.execute(insert(chat_sessions).values(id=session_id, title=first_message[:80]))
            return session_id
        return self.new_session(first_message[:80])

    def _persist(self, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        with self.engine.begin() as conn:
            conn.execute(
                insert(chat_messages),
                [
                    {"session_id": session_id, "role": m.role, "payload": m.to_dict(), "created_at": utcnow()}
                    for m in messages
                ],
            )
            conn.execute(
                update(chat_sessions).where(chat_sessions.c.id == session_id).values(updated_at=utcnow())
            )

    # -- prompt -------------------------------------------------------------------------------
    def _system_prompt(self) -> str:
        with self.engine.connect() as conn:
            accts = conn.execute(select(accounts.c.name, accounts.c.subtype, accounts.c.mask)).fetchall()
        acct_text = ", ".join(f"{a.name} ({a.subtype}, ...{a.mask})" for a in accts) or "none yet"
        goals = GoalService(self.engine, today=self.today).list()
        if goals:
            lines = "\n".join(
                f"- #{g['id']} {g['name']} ({g['kind']}): {g['progress_summary']}" for g in goals
            )
            goal_text = f"The user's active goals (saved from earlier sessions):\n{lines}"
        else:
            goal_text = "The user has no saved goals yet."
        return SYSTEM_PROMPT.format(today=self.today.isoformat(), accounts=acct_text, goals=goal_text)

    # -- the loop -----------------------------------------------------------------------------
    def ask(self, question: str, session_id: str | None = None) -> TurnResult:
        session_id = self._ensure_session(session_id, question)
        history = self.history(session_id)
        user_msg = Message(role="user", content=question)
        new_messages: list[Message] = [user_msg]
        ctx = ToolContext(self.engine, self.today)
        specs = tool_specs()
        result = TurnResult(session_id=session_id, answer="")

        try:
            for step in range(1, MAX_STEPS + 1):
                request = LLMRequest(
                    messages=[Message(role="system", content=self._system_prompt()), *history, *new_messages],
                    tools=specs,
                    purpose="chat",
                    max_tokens=8192,
                )
                response = self.gateway.complete(request)
                result.steps = step
                result.providers.append(f"{response.provider}:{response.model}")
                result.cost_usd += response.cost_usd
                result.input_tokens += response.usage.input_tokens
                result.output_tokens += response.usage.output_tokens
                assistant = response.to_message()
                new_messages.append(assistant)

                if not response.tool_calls:
                    result.answer = response.text.strip()
                    break

                for call in response.tool_calls:
                    output, is_error = execute_tool(ctx, call.name, call.arguments)
                    result.tool_calls.append(
                        {"name": call.name, "arguments": call.arguments, "is_error": is_error}
                    )
                    new_messages.append(
                        Message(role="tool", content=output, tool_call_id=call.id, is_error=is_error)
                    )
            else:
                result.answer = (
                    "I couldn't finish that within the step limit. Try asking a narrower question."
                )
                new_messages.append(Message(role="assistant", content=result.answer))
        finally:
            self._persist(session_id, new_messages)
        result.cost_usd = round(result.cost_usd, 6)
        return result
