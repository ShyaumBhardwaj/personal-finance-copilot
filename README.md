# Personal Finance Copilot

[![CI](https://github.com/ShyaumBhardwaj/personal-finance-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/ShyaumBhardwaj/personal-finance-copilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A budget assistant that answers questions about your own bank and card transactions. It pulls data from the
**Plaid Sandbox API**, stores it in **SQL** (SQLite or Postgres), categorizes it with a **hybrid rules + LLM
pipeline**, and answers questions with **LLM function calling** over the structured data. It detects
**anomalies** and **recurring subscriptions**, and keeps **goals that persist across chat sessions**. Every model call
goes through an **LLM gateway** with caching, retries, provider fallback, circuit breaking and cost tracking.

It runs fully offline with no API keys: fixture data stands in for Plaid and a deterministic mock model stands in
for the LLM, so `pip install` and `copilot demo` work out of the box. Add keys to switch to the real services.

```text
$ copilot ask "Anything unusual in my recent charges?"
I found 6 charges worth a look:
 • 2026-12-10 Shopping (category) $1,459.72: Shopping spend is $1,459.72 in the last 30 days vs $257.65 usual
 • 2026-12-10 Dining (category) $886.06: Dining spend is $886.06 in the last 30 days vs $189.27 usual
 • 2026-12-05 Nopa Restaurant San Francisco $386.40: 13.0x your typical Dining charge of $29.74
 • 2026-12-05 Nopa Restaurant San Francisco $386.40: charged twice on the same day for $386.40; possible duplicate
 • 2026-12-01 Best Buy San Francisco $1,249.99: 25.3x your typical Shopping charge of $49.47
 • 2026-11-26 United Airlines $612.80: first charge from this merchant and above 95% of your purchases ($122.20)
session 185477967bdd · tools: find_anomalies · 2 model calls via mock:mock-copilot-1 · 1158 tokens · $0.0000
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        P[Plaid Sandbox API<br/>/transactions/sync] --> S
        F[Fixture source<br/>offline, labelled] --> S
        S[Cursor-based sync<br/>idempotent upserts] --> N[Merchant<br/>normalization]
    end

    N --> DB[(SQLite / Postgres)]

    subgraph Categorization
        DB --> M{manual or<br/>learned memory?}
        M -- no --> R{regex rules /<br/>Plaid hint confident?}
        R -- no --> L[LLM batch<br/>de-duplicated by merchant]
        L --> MEM[(merchant memory)]
    end

    subgraph Analytics
        DB --> A1[Spending SQL<br/>aggregations]
        DB --> A2[Anomalies<br/>robust z-score, duplicates,<br/>new merchants, spikes]
        DB --> A3[Recurring charges<br/>cadence + price changes]
        DB --> A4[Goals<br/>savings + spending limits]
    end

    subgraph Copilot
        U[CLI / FastAPI] --> C[Agent loop<br/>function calling]
        C <--> T[13 typed tools<br/>+ guarded read-only SQL]
        T --> A1 & A2 & A3 & A4
        C --> H[(sessions + messages)]
    end

    subgraph Gateway[LLM gateway]
        G[cache → budget → circuit breaker → retry w/ backoff → fallback] --> AN[Anthropic]
        G --> OA[OpenAI]
        G --> MK[Mock offline]
        G --> LED[(cost ledger)]
    end

    C --> G
    L --> G
```

### What each piece does

| Area | Implementation |
| --- | --- |
| **Plaid ingestion** | `ingestion/sources.py` talks to the Plaid REST API with `httpx`. In Sandbox it creates a test item, exchanges the public token, and pages through `/transactions/sync`. It retries while the item is `PRODUCT_NOT_READY` and handles `added`, `modified` and `removed`. The cursor only advances after a page is committed, so a crashed sync resumes cleanly. |
| **SQL storage** | SQLAlchemy Core schema (`db.py`) with dialect-aware `INSERT … ON CONFLICT` upserts. The same code and test suite run on SQLite and Postgres, and CI runs both. |
| **Hybrid categorization** | `categorization/pipeline.py` tries, in order: user correction, learned merchant memory, high-precision regex rules, Plaid's category hint, then a batched LLM call for whatever is still below the confidence threshold. LLM work is de-duplicated per merchant, validated against the taxonomy, and written back to merchant memory, so the next sync costs nothing. |
| **LLM function calling** | `copilot/agent.py` runs a tool-calling loop over 13 tools (`copilot/tools.py`): spending summaries, top merchants, period comparison, transaction search, cash flow, subscriptions, anomalies, goal CRUD, merchant recategorization, and a read-only SQL escape hatch. Arguments are validated against each tool's JSON Schema, and errors go back to the model so it can correct itself. |
| **Anomaly detection** | `analytics/anomalies.py` uses a robust z-score (median/MAD) per category, skipping charges that are normal for that merchant. It also finds duplicate charges within 48h, large first-time merchants (above your 95th percentile), and category spend spikes against a trailing baseline. |
| **Subscription detection** | `analytics/subscriptions.py` matches gaps between charges to weekly, biweekly, monthly, quarterly or annual cadences with tolerance and a regularity score. It separates fixed subscriptions from variable bills, projects the next charge, flags price increases, and marks overdue ones as possibly cancelled. |
| **Persistent goals** | `analytics/goals.py`: savings goals (contributions, required monthly pace, on-track) and category spending limits (live from transactions, with a month-end projection). Active goals are loaded into the system prompt of every new session, so the copilot remembers them. |
| **LLM gateway** | `gateway/gateway.py` routes each purpose (`chat`, `categorize`) to an ordered provider chain. It has a SQL-backed response cache with an in-memory LRU in front, exponential backoff with full jitter that honours `retry-after`, failover on non-retryable errors or refusals, a per-provider circuit breaker with half-open recovery, a daily budget guard, and a per-attempt cost ledger (tokens, cached tokens, $ and latency). |

---

## Quickstart (no keys needed)

```bash
git clone https://github.com/ShyaumBhardwaj/personal-finance-copilot
cd personal-finance-copilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,llm]"

copilot demo          # sync fixture data, categorize, run a short conversation, print LLM costs
copilot chat          # interactive; resume later with --session <id>
```

Other commands:

```bash
copilot sync                      # Plaid Sandbox if PLAID_* is set, else fixtures
copilot summary --days 30         # spend by category
copilot subscriptions             # recurring charges, price changes, cancellations
copilot anomalies --days 30
copilot goals add "Emergency fund" 6000 --by 2027-06-30
copilot goals contribute 1 500
copilot ask "Compare this month vs last month" --trace
copilot costs                     # gateway ledger: calls, cache hit rate, tokens, $ by provider/model/purpose
copilot eval                      # categorization accuracy: rules only vs hybrid
copilot serve                     # FastAPI on :8000 (docs at /docs)
```

### Using real services

Copy `.env.example` to `.env` and fill in what you have. Anything missing falls back automatically.

| Variable | Effect |
| --- | --- |
| `PLAID_CLIENT_ID`, `PLAID_SECRET` | Sync from Plaid Sandbox ([free keys](https://dashboard.plaid.com/signup)) instead of fixtures |
| `ANTHROPIC_API_KEY` | Primary provider: `claude-opus-5-5` for chat, `claude-haiku-5-5` for categorization |
| `OPENAI_API_KEY` | Fallback provider: `gpt-4o` / `gpt-4o-mini` (model names are configurable) |
| `LLM_PROVIDERS` | Fallback order, default `anthropic,openai,mock` |
| `LLM_DAILY_BUDGET_USD` | Hard daily spend cap enforced by the gateway |
| `DATABASE_URL` | e.g. `postgresql+psycopg://…`; `docker compose up` starts Postgres + the API |

---

## HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/sync?source=plaid\|fixtures` | Sync and categorize |
| `POST` | `/chat` `{message, session_id?}` | Ask the copilot; returns answer, tool trace, tokens and cost |
| `GET` | `/sessions/{id}/messages` | Full persisted conversation, including tool calls |
| `GET` | `/spending?days=30&category=` | Spend summary |
| `GET` | `/subscriptions` | Recurring charges |
| `GET` | `/anomalies?days=30` | Unusual activity |
| `GET/POST` | `/goals`, `/goals/{id}/contributions` | Goal tracking |
| `GET` | `/costs` | LLM gateway cost report |

---

## Evaluation

`copilot eval` scores categorization against the labelled fixture set: 400 transactions, 30+ merchants, about half
with no merchant name or category hint from the provider. It runs three configurations on the same data:

| Config | Accuracy | How transactions were labelled | LLM calls |
| --- | --- | --- | --- |
| Rules only | 84.8% | 317 rule, 6 Plaid hint, 77 fallback | 0 |
| Hybrid (offline mock model) | 96.0% | 317 rule, 6 Plaid hint, 77 LLM (8 distinct merchants) | 1 batch |
| Hybrid, second run | 96.0% | 61 served from merchant memory | 1 batch, served from cache |

The table above uses the offline keyword-based mock model, so it measures the pipeline rather than model quality. Its
one remaining error (Chipotle → Other) is the kind of long-tail merchant a real model gets right. Run `copilot eval`
with `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` set to measure a real model, its cost per merchant, and the cache savings.

---

## Design notes

* **Plaid sign convention throughout.** Positive amounts are outflows. "Spending" excludes `Income` and
  `Transfers`, so card payments and moves to savings aren't double counted.
* **Normalize once, at ingestion.** `merchants.py` turns `SQ *BLUE BOTTLE COFFEE #0423 OAKLAND CA` into a stable key.
  Rules, merchant memory, the cache, and recurring-charge detection all depend on it.
* **Spend LLM tokens only where rules can't decide.** Rules are high-precision, and the LLM only sees
  low-confidence merchants, one example each, in batches, with a structured `submit_categories` tool. Its answers are
  cached by content hash and remembered per merchant.
* **The model never does arithmetic on data it can't see.** Every figure comes from a SQL-backed tool. The
  system prompt tells the model to resolve relative dates itself and never to invent numbers.
* **Safe ad-hoc SQL.** `run_sql` allows a single `SELECT`/`WITH` over `transactions` and `accounts` only, blocks
  write and DDL keywords, wraps the query with a row limit, and executes under `PRAGMA query_only` or a
  `READ ONLY` transaction.
* **Provider-neutral messages.** The gateway's `Message`/`ToolCall` types convert to Anthropic and OpenAI formats.
  Anthropic responses also keep their native content blocks, so they replay to that provider unchanged.
  Conversations can fail over between providers mid-session.
* **The gateway owns reliability.** SDK-level retries are disabled, so retry, backoff and failover decisions sit in
  one place, and every attempt, including failed ones, appears in the cost ledger.

## Project layout

```
src/finance_copilot/
├── ingestion/        Plaid Sandbox client, fixture generator, cursor-based sync
├── categorization/   rules, LLM categorizer, hybrid pipeline
├── analytics/        spending SQL, anomalies, recurring charges, goals
├── gateway/          LLM gateway, pricing, providers (anthropic, openai, mock)
├── copilot/          tools + function-calling agent with persistent sessions
├── db.py             schema (SQLAlchemy Core)
├── merchants.py      merchant normalization
├── evaluation.py     categorization eval
├── api.py            FastAPI app
└── cli.py            Typer CLI
tests/                61 tests; run against SQLite by default, Postgres via TEST_DATABASE_URL
```

## Development

```bash
pytest --cov=finance_copilot                       # ~89% coverage, no network needed
TEST_DATABASE_URL=postgresql+psycopg://... pytest  # same suite against Postgres
ruff check src tests && ruff format --check src tests
```

## License

MIT
