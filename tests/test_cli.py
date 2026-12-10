from typer.testing import CliRunner

from finance_copilot.cli import app

runner = CliRunner()


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("LLM_PROVIDERS", "mock")
    monkeypatch.setenv("DATA_SOURCE", "fixtures")

    def run(*args):
        result = runner.invoke(app, list(args), env={"COLUMNS": "200"})
        assert result.exit_code == 0, result.output
        return result.output

    assert "Synced" in run("sync")
    assert "Spotify" in run("subscriptions")
    assert "Best Buy" in run("anomalies")
    assert "Spending" in run("summary", "--days", "60")
    assert "Created goal" in run("goals", "add", "Emergency fund", "3000")
    assert "Emergency fund" in run("goals", "list")
    assert "$500.00 of $3,000.00" in run("goals", "contribute", "1", "500")
    out = run("ask", "What subscriptions do I have?", "--trace")
    assert "list_subscriptions" in out
    assert "mock-copilot-1" in run("costs")


def test_cli_eval(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "mock")
    result = runner.invoke(app, ["eval", "--json"])
    assert result.exit_code == 0, result.output
    assert '"rules_only"' in result.output and '"hybrid"' in result.output
