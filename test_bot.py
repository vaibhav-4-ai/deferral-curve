"""Tests for bot.py and server.py. None of them calls Groq: a fake stands in for it."""
from fastapi.testclient import TestClient

import bot
import server

SURE = {"weights": [4, 0, 0, 0, 0], "intercept": 0.0, "threshold": 0.9}  # trusts the checker's "yes"
UNSURE = {"weights": [0, 0, 0, 0, 0], "intercept": 0.0, "threshold": 0.9}  # always 50%: below the threshold


def fake_groq(system, user, model, live=False):
    # Stands in for Groq: the checker always says yes, the answer is always the same.
    if system == bot.CHECK_PROMPT:
        return "SUPPORTED"
    return "Refunds take 5 to 7 business days."


def main_model_down(system, user, model, live=False):
    if model == bot.MAIN_MODEL:
        raise RuntimeError("main model out of quota")
    return fake_groq(system, user, model, live)


def groq_down(system, user, model, live=False):
    raise RuntimeError("Groq is down")


# ---------- bot.py ----------

def test_data_loads():
    pages = bot.load_pages()
    questions = bot.load_questions()
    assert len(pages) == 60
    assert len(questions) == 600
    ids = set()
    for q in questions:
        ids.add(q["id"])
        for page in q["supporting_doc_ids"]:
            assert page in pages  # every page a question points to really exists
    assert len(ids) == 600  # no repeated ids


def test_search_puts_the_matching_page_first():
    pages = bot.load_pages()
    retriever = bot.Retriever(pages)
    hits = retriever.search(pages["refund-timeline"], k=3)
    assert hits[0][0] == "refund-timeline"
    assert hits[0][1] >= hits[1][1] >= hits[2][1]  # best first


def test_order_tool():
    assert bot.order_tool("mera order #4821 kahan hai?") == (
        "order_status", "Order 4821 is shipped. Expected delivery in 2 days.")
    assert bot.order_tool("order #7104 kahan hai?") == ("order_status", "Order 7104 is delivered.")
    assert bot.order_tool("please cancel order 5530")[1].startswith("Done: order 5530")
    assert bot.order_tool("order #4821 cancel kar do please")[1] == (
        "Order 4821 is shipped and can no longer be cancelled.")
    assert bot.order_tool("order #9999 track karna hai")[1] == "Order 9999 was not found."
    assert bot.order_tool("refund kab aayega") is None  # no order number, so no tool
    assert bot.order_tool("order 8842 ka kya hua?") is None  # no word the rules recognise


def test_grading():
    question = {"expected_outcome": "auto_resolve", "requires_tool": False, "expected_tool": None,
                "key_facts": [["5 to 7 business days", "5-7 business days"]]}
    right = {"answer": "Refund 5‑7 business days mein aata hai.", "tool": None}  # a look-alike dash
    wrong = {"answer": "I don't know.", "tool": None}
    assert bot.is_correct(question, right)
    assert not bot.is_correct(question, wrong)
    question["expected_outcome"] = "escalate"
    assert not bot.is_correct(question, right)  # should have gone to a human


def test_confidence_is_logistic_regression():
    assert bot.confidence([1, 0, 0, 0.5, 0.1], UNSURE) == 0.5
    assert bot.confidence([1, 0, 0, 0.5, 0.1], SURE) > 0.98  # the checker saying yes raises the chance


# ---------- server.py ----------

def ask(question="refund kab tak aayega?"):
    return TestClient(server.app).post("/ask", json={"query": question})


def test_health_and_home_page():
    client = TestClient(server.app)
    assert client.get("/health").json()["status"] == "ok"
    assert "QuickKart" in client.get("/").text


def test_confident_answer_is_shown(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", fake_groq)
    monkeypatch.setattr(server, "POLICY", {bot.MAIN_MODEL: SURE, bot.BACKUP_MODEL: SURE})
    body = ask().json()
    assert body["outcome"] == "answered"
    assert body["answer"] == "Refunds take 5 to 7 business days."
    assert body["model"] == bot.MAIN_MODEL
    assert len(body["pages"]) == 3


def test_unsure_answer_goes_to_a_human(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", fake_groq)
    monkeypatch.setattr(server, "POLICY", {bot.MAIN_MODEL: UNSURE, bot.BACKUP_MODEL: UNSURE})
    body = ask().json()
    assert body["outcome"] == "handed_off"
    assert body["answer"] == server.HANDOFF
    assert body["bot_draft"] == "Refunds take 5 to 7 business days."


def test_backup_model_takes_over(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", main_model_down)
    monkeypatch.setattr(server, "POLICY", {bot.MAIN_MODEL: UNSURE, bot.BACKUP_MODEL: SURE})
    body = ask().json()
    assert body["model"] == bot.BACKUP_MODEL
    assert body["outcome"] == "answered"  # decided by the backup model's own rule


def test_groq_down_goes_to_a_human(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", groq_down)
    body = ask().json()
    assert body["outcome"] == "handed_off"
    assert body["model"] is None


def test_no_fitted_rule_goes_to_a_human(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", fake_groq)
    monkeypatch.setattr(server, "POLICY", None)
    assert ask().json()["outcome"] == "handed_off"


def test_limits(monkeypatch):
    monkeypatch.setattr(bot, "ask_groq", fake_groq)
    monkeypatch.setattr(server, "QUESTIONS_PER_VISITOR", 0)
    assert ask().status_code == 429
    monkeypatch.setattr(server, "QUESTIONS_PER_VISITOR", 30)
    monkeypatch.setattr(server, "QUESTIONS_PER_DAY", 0)
    assert ask().status_code == 429
    assert ask("x" * 301).status_code == 422  # too long
