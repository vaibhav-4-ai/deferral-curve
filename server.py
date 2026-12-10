"""The live demo: a web page and one /ask address. It uses the same bot.py as the notebook."""
from datetime import date
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import bot

PAGE = Path(__file__).parent / "index.html"
QUESTIONS_PER_VISITOR = 30  # per visitor per day, so one person can't use up the free Groq quota
QUESTIONS_PER_DAY = 400  # for everyone together
HANDOFF = "I'm not confident enough to answer this one, so I'm passing it to a human teammate."

retriever = bot.Retriever(bot.load_pages())
POLICY = bot.load_policy()  # {model: weights and threshold}, fitted by the notebook
usage = {"day": date.today(), "counts": {}}  # today's questions, per visitor and for "everyone"

app = FastAPI(title="deferral-curve")


class Question(BaseModel):
    # FastAPI rejects an empty or overlong question before our code runs.
    query: str = Field(min_length=1, max_length=300)


def visitor_of(request):
    # Render's proxy adds the visitor's real address last; earlier entries could be faked by the visitor.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def check_limits(visitor):
    if usage["day"] != date.today():  # a new day: start counting from zero
        usage["day"] = date.today()
        usage["counts"] = {}
    counts = usage["counts"]
    if counts.get("everyone", 0) >= QUESTIONS_PER_DAY:
        raise HTTPException(429, "The demo has used up today's free quota. Please try again tomorrow.")
    if counts.get(visitor, 0) >= QUESTIONS_PER_VISITOR:
        raise HTTPException(429, f"Demo limit: {QUESTIONS_PER_VISITOR} questions per day.")
    counts[visitor] = counts.get(visitor, 0) + 1
    counts["everyone"] = counts.get("everyone", 0) + 1


def decide(result, model):
    """Returns (chance the answer is right, outcome), using that model's own fitted rule."""
    policy = POLICY.get(model) if POLICY else None
    if policy is None or policy["threshold"] is None:
        return None, "handed_off"  # no fitted rule, or no threshold was safe enough: a human answers
    chance = bot.confidence(bot.signals(result), policy)
    return chance, "answered" if chance >= policy["threshold"] else "handed_off"


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "policy_loaded": POLICY is not None}


@app.post("/ask")
def ask(question: Question, request: Request):
    check_limits(visitor_of(request))

    result = None
    used_model = None
    for model in bot.MODELS:  # the main model first; the backup only if the main one is busy or out of quota
        try:
            result = bot.answer(question.query, retriever, model, live=True)
            used_model = model
            break
        except (RuntimeError, requests.RequestException):
            continue
    if result is None:
        # Groq is down or out of quota for both models. Never guess: hand the customer to a human.
        return {"outcome": "handed_off", "answer": HANDOFF, "bot_draft": "", "confidence": None,
                "pages": [], "tool": None, "model": None}

    chance, outcome = decide(result, used_model)
    return {
        "outcome": outcome,
        "answer": result["answer"] if outcome == "answered" else HANDOFF,
        "bot_draft": result["answer"],  # the page shows what the bot wrote but held back
        "confidence": chance,
        "pages": result["pages"],
        "tool": result["tool"],
        "model": used_model,
    }
