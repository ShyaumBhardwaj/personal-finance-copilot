"""Command-line interface: ``copilot --help``."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .analytics.anomalies import find_anomalies
from .analytics.goals import GoalError
from .analytics.spending import spending_summary
from .analytics.subscriptions import subscription_summary
from .app import FinanceApp
from .config import Settings

app = typer.Typer(help="Personal Finance Copilot: ask questions about your spending.", no_args_is_help=True)
goals_app = typer.Typer(help="Manage persistent goals.", no_args_is_help=True)
app.add_typer(goals_app, name="goals")
console = Console()


def _app() -> FinanceApp:
    return FinanceApp.create()


def _money(v: float) -> str:
    return f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )


@app.command()
def sync(
    source: str = typer.Option(None, help="plaid | fixtures (default: auto)"), no_categorize: bool = False
) -> None:
    """Pull transactions (Plaid Sandbox or offline fixtures) and categorize them."""
    fa = _app()
    with console.status("Syncing transactions..."):
        result, report = fa.sync(source, categorize=not no_categorize)
    console.print(
        f"[green]Synced[/] from [bold]{result.source}[/]: {result.added} added, {result.modified} modified, "
        f"{result.removed} removed across {result.accounts} accounts ({result.pages} pages)."
    )
    if report:
        _print_categorization(report.as_dict())


def _print_categorization(report: dict) -> None:
    table = Table(title="Categorization", show_lines=False)
    table.add_column("Source")
    table.add_column("Transactions", justify="right")
    for src, n in sorted(report["by_source"].items(), key=lambda kv: -kv[1]):
        table.add_row(src, str(n))
    console.print(table)
    if report.get("llm_merchants"):
        console.print(f"LLM labelled {report['llm_merchants']} distinct merchants.")
    if report.get("llm_error"):
        console.print(f"[yellow]LLM unavailable, used fallbacks:[/] {report['llm_error']}")


@app.command()
def categorize(all: bool = typer.Option(False, "--all", help="Re-categorize every transaction")) -> None:
    """Run the hybrid rules + LLM categorization pipeline."""
    report = _app().categorize(recategorize_all=all)
    _print_categorization(report.as_dict())


@app.command()
def ask(
    question: str,
    session: str = typer.Option(None, "--session", "-s", help="Resume a session id"),
    trace: bool = False,
) -> None:
    """Ask one question."""
    result = _app().copilot.ask(question, session)
    console.print(Markdown(result.answer or "_(no answer)_"))
    _print_trace(result, trace)


def _print_trace(result, verbose: bool) -> None:
    tools = ", ".join(c["name"] for c in result.tool_calls) or "none"
    console.print(
        f"[dim]session {result.session_id} · tools: {tools} · {result.steps} model calls via "
        f"{', '.join(dict.fromkeys(result.providers))} · {result.input_tokens + result.output_tokens} tokens · "
        f"${result.cost_usd:.4f}[/]"
    )
    if verbose:
        for c in result.tool_calls:
            console.print(
                f"[dim]  → {c['name']}({json.dumps(c['arguments'])}){' [error]' if c['is_error'] else ''}[/]"
            )


@app.command()
def chat(session: str = typer.Option(None, "--session", "-s", help="Resume a session id")) -> None:
    """Interactive chat. Sessions are saved; resume one with --session."""
    fa = _app()
    console.print(
        Panel(
            "Ask about your spending, subscriptions, unusual charges or goals. Ctrl-D to exit.",
            title="Finance Copilot",
        )
    )
    session_id = session
    while True:
        try:
            question = console.input("[bold cyan]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not question:
            continue
        with console.status("thinking..."):
            result = fa.copilot.ask(question, session_id)
        session_id = result.session_id
        console.print(Markdown(result.answer))
        _print_trace(result, False)
    if session_id:
        console.print(f"[dim]Resume later with: copilot chat --session {session_id}[/]")


@app.command()
def summary(days: int = 30) -> None:
    """Spending by category for the last N days."""
    fa = _app()
    today = fa.today or date.today()
    data = spending_summary(fa.engine, today - timedelta(days=days - 1), today)
    table = Table(
        title=f"Spending {data['start_date']} → {data['end_date']}  (total {_money(data['total_spend'])})"
    )
    for col, just in (("Category", "left"), ("Total", "right"), ("Txns", "right"), ("Share", "right")):
        table.add_column(col, justify=just)
    for r in data["by_category"]:
        table.add_row(r["category"], _money(r["total"]), str(r["count"]), f"{r['share']:.0%}")
    console.print(table)


@app.command()
def subscriptions() -> None:
    """Detected recurring charges."""
    data = subscription_summary(_app().engine)
    table = Table(
        title=f"Recurring charges · {_money(data['total_monthly'])}/mo · {_money(data['total_annual'])}/yr"
    )
    for col in ("Merchant", "Kind", "Cadence", "Last", "Next", "Monthly", "Status / alert"):
        table.add_column(col)
    for s in data["subscriptions"]:
        table.add_row(
            s["merchant"],
            s["kind"],
            s["cadence"],
            _money(s["last_amount"]),
            s["next_expected_date"],
            _money(s["monthly_cost"]),
            f"[yellow]{s['alert']}[/]" if s["alert"] else s["status"],
        )
    console.print(table)


@app.command()
def anomalies(days: int = 30) -> None:
    """Unusual charges in the last N days."""
    items = find_anomalies(_app().engine, days=days)
    table = Table(title=f"Anomalies (last {days} days)")
    for col in ("Date", "Kind", "Merchant", "Amount", "Why"):
        table.add_column(col)
    for a in items:
        table.add_row(a.date, a.kind, a.merchant, _money(a.amount), a.reason)
    console.print(table if items else "Nothing unusual.")


@goals_app.command("list")
def goals_list(all: bool = typer.Option(False, "--all")) -> None:
    for g in _app().goals.list(include_inactive=all):
        console.print(
            f"#{g['id']} [bold]{g['name']}[/] ({g['kind']}, {g['status']}): {g['progress_summary']}"
        )


@goals_app.command("add")
def goals_add(
    name: str,
    target: float,
    kind: str = typer.Option("savings", help="savings | spending_limit"),
    category: str = typer.Option(None),
    by: str = typer.Option(None, help="Target date YYYY-MM-DD"),
) -> None:
    try:
        g = _app().goals.create(name, kind, target, category, by)
    except GoalError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Created goal #{g['id']}: {g['progress_summary']}")


@goals_app.command("contribute")
def goals_contribute(goal_id: int, amount: float, note: str = typer.Option(None)) -> None:
    try:
        g = _app().goals.add_contribution(goal_id, amount, note)
    except GoalError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"#{g['id']} {g['name']}: {g['progress_summary']}")


@app.command()
def costs() -> None:
    """LLM usage and cost by provider, model and purpose."""
    report = _app().gateway.cost_report()
    table = Table(
        title=f"LLM usage · total ${report['total_cost_usd']:.4f} · cache hit rate {report['cache_hit_rate']:.0%}"
    )
    for col in (
        "Provider",
        "Model",
        "Purpose",
        "Calls",
        "OK",
        "Cache hits",
        "In tok",
        "Out tok",
        "Cost",
        "Avg ms",
    ):
        table.add_column(col)
    for r in report["rows"]:
        table.add_row(
            r["provider"],
            r["model"],
            r["purpose"],
            str(r["calls"]),
            str(r["successes"]),
            str(r["cache_hits"]),
            str(r["input_tokens"]),
            str(r["output_tokens"]),
            f"${r['cost_usd']:.4f}",
            f"{r['avg_latency_ms']:.0f}",
        )
    console.print(table)


@app.command("eval")
def eval_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
    """Measure categorization accuracy: rules only vs hybrid, on the labelled fixture set."""
    from .evaluation import run_categorization_eval

    with console.status("Running categorization eval..."):
        results = run_categorization_eval(Settings.from_env())
    if as_json:
        console.print_json(json.dumps(results))
        return
    table = Table(title="Categorization eval (labelled fixtures)")
    for col in ("Config", "Accuracy", "Sources", "LLM merchants", "LLM cost"):
        table.add_column(col)
    r, h, h2 = results["rules_only"], results["hybrid"], results["hybrid_rerun"]
    table.add_row("rules only", f"{r['accuracy']:.1%}", json.dumps(r["by_source"]), "0", "$0")
    table.add_row(
        f"hybrid ({', '.join(h['models'])})",
        f"{h['accuracy']:.1%}",
        json.dumps(h["by_source"]),
        str(h["llm_merchants"]),
        f"${h['llm_cost_usd']:.4f}",
    )
    table.add_row(
        "hybrid re-run",
        f"{h['accuracy']:.1%}",
        json.dumps(h2["by_source"]),
        str(h2["llm_merchants"]),
        f"${h2['incremental_cost_usd']:.4f}",
    )
    console.print(table)
    if h["top_errors"]:
        console.print(
            "Top remaining errors: "
            + "; ".join(f"{e['merchant']} → {e['predicted']} (want {e['expected']})" for e in h["top_errors"])
        )


@app.command()
def demo() -> None:
    """Run an end-to-end demo on fixture data: sync, categorize, then a short conversation."""
    fa = _app()
    result, report = fa.sync("fixtures")
    console.print(f"[green]Synced {result.added} fixture transactions.[/]")
    if report:
        _print_categorization(report.as_dict())
    questions = [
        "How much did I spend on dining this month?",
        "What subscriptions am I paying for?",
        "Anything unusual in my recent charges?",
        "I want to save $5000 for a vacation by " + (date.today() + timedelta(days=240)).isoformat(),
        "How are my goals doing?",
    ]
    session = None
    for q in questions:
        console.rule(f"[bold cyan]{q}")
        r = fa.copilot.ask(q, session)
        session = r.session_id
        console.print(Markdown(r.answer))
        _print_trace(r, False)
    console.rule()
    costs()


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the HTTP API."""
    import uvicorn

    uvicorn.run("finance_copilot.api:api", host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    app()
