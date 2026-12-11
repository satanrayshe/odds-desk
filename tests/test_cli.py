import os

from oddsdesk.__main__ import load_dotenv


def test_load_dotenv_sets_missing_values_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nODDS_TEST_A="from file"\nODDS_TEST_B=file\nODDS_TEST_EMPTY=\n', encoding="utf-8")
    monkeypatch.delenv("ODDS_TEST_A", raising=False)
    monkeypatch.delenv("ODDS_TEST_EMPTY", raising=False)
    monkeypatch.setenv("ODDS_TEST_B", "real")
    load_dotenv(str(env))
    assert os.environ["ODDS_TEST_A"] == "from file"
    assert os.environ["ODDS_TEST_B"] == "real"
    assert "ODDS_TEST_EMPTY" not in os.environ
    monkeypatch.delenv("ODDS_TEST_A")
