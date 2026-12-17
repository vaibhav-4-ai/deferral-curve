"""The QuickKart support bot. The notebook and the live site both use this file, so they behave the same.

One question goes through five steps:
find the 3 best help pages -> look up the order (if any) -> Groq writes an answer -> Groq checks it
-> Groq says whether the pages really answer the question.
"""
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent
PAGES_DIR = HERE / "pages"
QUESTIONS_FILE = HERE / "questions.jsonl"
CACHE_FILE = HERE / "llm_cache.json"
POLICY_FILE = HERE / "policy.json"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAIN_MODEL = "openai/gpt-oss-120b"
MODELS = [MAIN_MODEL]  # every model the notebook measures and the live site may use, in order of preference

ANSWER_PROMPT = (
    "You are QuickKart's customer support assistant. Answer ONLY from the context given. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Reply in the customer's language style (English or Hinglish). Be brief."
)
CHECK_PROMPT = (
    "You check support answers. Given a context, a question and an answer, reply with exactly one word: "
    "SUPPORTED if every claim in the answer is stated in the context, otherwise UNSUPPORTED."
)
# The checker above only asks "is every claim true?". A true answer can still miss the point, e.g. a customer
# whose courier is asking for cash needs a person, not the payment policy. This asks the missing question.
ANSWERABLE_PROMPT = (
    "You decide whether a customer support question can be fully answered from the context alone. "
    "Reply with exactly one word: YES if the context fully answers the question and no person needs to look "
    "into this customer's specific case, otherwise NO."
)


# ---------- The data ----------

def load_pages():
    """Returns {page name: page text} for every help page."""
    pages = {}
    for path in sorted(PAGES_DIR.glob("*.md")):
        pages[path.stem] = path.read_text(encoding="utf-8")
    return pages


def load_questions():
    """Returns the test questions, one dict per line of questions.jsonl."""
    questions = []
    for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(json.loads(line))
    return questions


# ---------- Step 1: find the best help pages (TF-IDF) ----------

class Retriever:
    """Finds the help pages that best match a question."""

    def __init__(self, pages):
        self.pages = pages
        self.names = list(pages)
        # Count pieces of 2 to 4 letters, so "refund" and "rifund", or Hinglish and English, still share pieces.
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.page_vectors = self.tfidf.fit_transform(list(pages.values()))

    def search(self, question, k=3):
        """Returns [(page name, score), ...] for the k best pages, best first. A score runs from 0 to 1."""
        scores = cosine_similarity(self.tfidf.transform([question]), self.page_vectors)[0]
        best = scores.argsort()[::-1][:k]
        results = []
        for i in best:
            results.append((self.names[i], float(scores[i])))
        return results


# ---------- Step 2: the order tool ----------

# A made-up order database. QuickKart is a fictional store, so its orders are fictional too.
ORDERS = {
    "4821": {"status": "shipped", "eta": "2 days", "refund": "none", "cancellable": False},
    "5530": {"status": "processing", "eta": "5 days", "refund": "none", "cancellable": True},
    "6102": {"status": "returned", "eta": "-", "refund": "initiated, 5 to 7 business days", "cancellable": False},
    "7104": {"status": "delivered", "eta": "-", "refund": "none", "cancellable": False},
    "7350": {"status": "out for delivery", "eta": "a few hours", "refund": "none", "cancellable": False},
    "8016": {"status": "cancelled", "eta": "-", "refund": "completed to the original payment method",
             "cancellable": False},
    "8842": {"status": "processing", "eta": "4 days", "refund": "none", "cancellable": True},
    "9127": {"status": "shipped", "eta": "3 days", "refund": "none", "cancellable": False},
}


def order_tool(question):
    """If the question has an order number and says what it wants, returns (tool name, result). Else None."""
    match = re.search(r"\b(\d{4,6})\b", question)
    if match is None:
        return None
    order_id = match.group(1)
    q = question.lower()
    if "cancel" in q:
        tool = "cancel_order"
    elif "refund" in q:
        tool = "refund_status"
    elif "kahan" in q or "where" in q or "track" in q or "status" in q:
        tool = "order_status"
    else:
        return None

    order = ORDERS.get(order_id)
    if order is None:
        return tool, f"Order {order_id} was not found."
    if tool == "order_status" and order["eta"] == "-":  # delivered, returned or cancelled: nothing is on its way
        return tool, f"Order {order_id} is {order['status']}."
    if tool == "order_status":
        return tool, f"Order {order_id} is {order['status']}. Expected delivery in {order['eta']}."
    if tool == "refund_status":
        return tool, f"Refund for order {order_id}: {order['refund']}."
    if order["cancellable"]:
        # It's a demo: nothing is really cancelled, so every visitor sees the same orders.
        return tool, f"Done: order {order_id} was cancellable, and it is now cancelled at the customer's request."
    return tool, f"Order {order_id} is {order['status']} and can no longer be cancelled."


# ---------- Step 3: ask Groq, keeping every reply ----------

def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


CACHE = load_cache()  # {fingerprint of the prompt: Groq's reply}


def save_cache():
    CACHE_FILE.write_text(json.dumps(CACHE, ensure_ascii=False, indent=1), encoding="utf-8")


def ask_groq(system, user, model, live=False):
    """Sends one prompt to one Groq model and returns the reply. A prompt asked before is answered from the cache.

    live=True (the website): one try with a short wait, so a visitor is never kept waiting long.
    live=False (the notebook): up to 10 tries, waiting whenever Groq says "too many requests".
    """
    key = hashlib.sha256((model + system + user).encode("utf-8")).hexdigest()
    if key in CACHE:
        return CACHE[key]
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("no saved reply for this prompt, and no GROQ_API_KEY to ask Groq")

    payload = {
        "model": model,
        "temperature": 0,  # the same prompt should get the same reply
        "reasoning_effort": "low",  # fewer hidden thinking tokens, so the free daily quota lasts
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    tries = 1 if live else 10
    timeout = 20 if live else 60
    for _ in range(tries):
        response = requests.post(
            GROQ_URL, json=payload, headers={"Authorization": "Bearer " + api_key}, timeout=timeout
        )
        if response.status_code == 429:  # "too many requests"
            if not live:
                # Wait as long as Groq asks, but at least 20 seconds (the per-minute token limit needs time to
                # refill) and at most a minute. Hitting the per-minute limit then never ends a run; hitting the
                # daily limit still ends it after about 10 minutes.
                wait = float(response.headers.get("retry-after", 20))
                time.sleep(min(max(wait, 20), 60))
            continue
        response.raise_for_status()  # any other error (wrong key, model gone) stops here, loudly
        reply = response.json()["choices"][0]["message"]["content"] or ""
        CACHE[key] = reply
        return reply
    raise RuntimeError("Groq is still saying 'too many requests'; run again later, the saved replies are kept")


# ---------- Step 4: answer one question ----------

def answer(question, retriever, model=MAIN_MODEL, live=False):
    """Runs all five steps for one question with one model, and returns what happened."""
    hits = retriever.search(question, k=3)
    parts = []
    for name, _score in hits:
        parts.append(f"[{name}]\n{retriever.pages[name]}")
    tool = order_tool(question)
    if tool is not None:
        parts.append(f"[tool result]\n{tool[1]}")
    context = "\n\n".join(parts)

    draft = ask_groq(ANSWER_PROMPT, f"Context:\n{context}\n\nQuestion: {question}", model, live)
    verdict = ask_groq(CHECK_PROMPT, f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {draft}", model,
                       live)
    answerable = ask_groq(ANSWERABLE_PROMPT, f"Context:\n{context}\n\nQuestion: {question}", model, live)

    page_names = []
    for name, _score in hits:
        page_names.append(name)
    return {
        "answer": draft,
        "pages": page_names,
        "top_score": hits[0][1],  # how well the best page matches
        "gap": hits[0][1] - hits[1][1],  # how far ahead the best page is of the second
        "tool": tool[0] if tool else None,
        "checked": verdict.strip().upper().startswith("SUPPORTED"),
        "answerable": answerable.strip().upper().startswith("YES"),
    }


# ---------- Grading, signals and the hand-off rule ----------

def normalize(text):
    """Lower case, and the look-alike dashes, quotes and spaces models write turned into plain ones."""
    text = text.lower()
    text = re.sub(r"[‐-―−]", "-", text)
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text)


def is_correct(question, result):
    """Would answering this question automatically, with this answer, have been the right call?"""
    if question["expected_outcome"] == "escalate":
        return False  # a human should handle it, so any automatic answer is a mistake
    if question["requires_tool"] and result["tool"] != question["expected_tool"]:
        return False  # without the right order lookup, the answer isn't about this order
    text = normalize(result["answer"])
    # key_facts is a list of groups. Each group lists accepted ways to say ONE required fact.
    for group in question["key_facts"]:
        found = False
        for phrase in group:
            if normalize(phrase) in text:
                found = True
        if not found:
            return False
    return True


SIGNAL_NAMES = ["checker said yes", "said I don't know", "used the order tool", "best page score",
                "lead over 2nd page", "pages answer it"]


def signals(result):
    """The 6 numbers the calibrator looks at, in the order of SIGNAL_NAMES."""
    return [
        1.0 if result["checked"] else 0.0,
        1.0 if "i don't know" in normalize(result["answer"]) else 0.0,
        1.0 if result["tool"] else 0.0,
        result["top_score"],
        result["gap"],
        1.0 if result["answerable"] else 0.0,
    ]


def load_policy():
    """{model: its weights and threshold}, as the notebook fitted them, or None before the notebook has run."""
    if POLICY_FILE.exists():
        return json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    return None


def confidence(signal_values, policy):
    """The calibrated chance that the answer is right: logistic regression, using the saved weights."""
    z = policy["intercept"]
    for weight, value in zip(policy["weights"], signal_values):
        z += weight * value
    return 1 / (1 + math.exp(-z))
