"""
The full ClaimCheck pipeline used by the app: the same V3.1 system we evaluated, plus claim splitting.

For a piece of text:
  1. SPLIT    - the LLM breaks it into single, checkable claims (from the V4 plan); opinions are skipped
For each claim:
  2. RETRIEVE - hybrid Wikipedia search + embeddings -> top 5 evidence sentences (V2.1)
  3. JUDGE    - the LLM's verdict (V2.1) and our fine-tuned checker's verdict (V3)
  4. COMBINE  - the rule chosen on the dev set (V3.1): use the checker if it is at least 95% sure, else the LLM
  5. EXTRA    - existing professional fact-checks from Google's Fact Check Tools API, if a key is set
               (shown to the user, but NOT used in the verdict, so the verdict is the evaluated system)
"""

import json
import os
import re
from pathlib import Path

import requests

from checker import Checker, evidence_text
from combine import combine
from llm import ask, parse_label
from rag_llm import SYSTEM_PROMPT, build_message
from retriever import Retriever, save_cache

ROOT = Path(__file__).resolve().parent.parent
RULE_FILE = ROOT / "results" / "combine_rule.json"
MAX_CLAIMS = 5

SPLIT_PROMPT = """Break the user's text into separate, self-contained factual claims that can be checked
against an encyclopedia such as Wikipedia.

Rules:
- One fact per claim. Replace pronouns ("he", "it") with the names they refer to.
- Keep each claim short and close to the user's wording.
- Skip anything that is not a checkable statement of fact:
  questions ("Will it rain tomorrow?"), opinions and personal views ("I think...", "X is the best...",
  "X is easier than Y"), predictions, wishes, commands and greetings.
- At most 5 claims.

Return ONLY a JSON list of strings, for example ["Claim one.", "Claim two."].
Return [] if the text contains nothing checkable."""


def parse_claims(reply, original):
    """Read the JSON list from the LLM's reply; fall back to the original text if it can't be read."""
    match = re.search(r"\[.*\]", reply, re.S)
    if match:
        try:
            claims = [c.strip() for c in json.loads(match.group(0)) if isinstance(c, str) and c.strip()]
            return claims[:MAX_CLAIMS]
        except json.JSONDecodeError:
            pass
    return [original.strip()]


def wiki_url(title):
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


def fact_checks(claim, api_key, n=3):
    """Existing fact-checks from Google's Fact Check Tools API (free key). Returns [] without a key or on error."""
    if not api_key:
        return []
    try:
        r = requests.get("https://factchecktools.googleapis.com/v1alpha1/claims:search",
                         params={"query": claim, "languageCode": "en", "pageSize": n, "key": api_key}, timeout=15)
        r.raise_for_status()
    except Exception:
        return []
    results = []
    for item in r.json().get("claims", [])[:n]:
        for review in item.get("claimReview", [])[:1]:
            results.append({"claim": item.get("text", ""),
                            "publisher": review.get("publisher", {}).get("name", ""),
                            "rating": review.get("textualRating", ""),
                            "url": review.get("url", "")})
    return results


class ClaimCheckPipeline:
    def __init__(self):
        self.retriever = Retriever(hybrid=True)                       # V2.1 search, no reranker
        # V3; online the half-size bfloat16 version can be used to fit the free host's memory (CHECKER_BF16=1)
        self.checker = Checker(os.environ["CHECKER_MODEL"], bf16=os.environ.get("CHECKER_BF16") == "1")
        self.rule = {"rule": "A", "threshold": 0.95}                  # V3.1 default
        if RULE_FILE.exists():
            self.rule = json.loads(RULE_FILE.read_text())
        self.factcheck_key = os.environ.get("FACTCHECK_API_KEY", "")

    def split(self, text):
        # Every input goes through the LLM, even a single short sentence: this step is also what
        # filters out opinions and questions, which can't be fact-checked.
        return parse_claims(ask(SPLIT_PROMPT, text.strip()), text.strip())

    def check(self, claim):
        evidence = self.retriever.get_evidence(claim)
        save_cache()
        llm_label = parse_label(ask(SYSTEM_PROMPT, build_message(claim, evidence)))
        checker_label, probs = self.checker.predict([claim], [evidence_text(evidence)])[0]
        confidence = max(probs.values())
        final = combine(llm_label, checker_label, confidence, self.rule["rule"], self.rule["threshold"])
        if llm_label == checker_label:
            decided_by = "both judges (they agreed)"
        elif final == checker_label:
            decided_by = "checker (very confident, so it overrode the LLM)"
        else:
            decided_by = "LLM (the checker was not confident enough to override it)"
        return {
            "claim": claim,
            "verdict": final,
            "decided_by": decided_by,
            "llm": llm_label,
            "checker": checker_label,
            "checker_conf": confidence,
            "evidence": [{**ev, "url": wiki_url(ev["title"])} for ev in evidence],
            "fact_checks": fact_checks(claim, self.factcheck_key),
        }
