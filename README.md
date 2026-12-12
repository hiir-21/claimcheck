# ClaimCheck

**An evidence-based fact-checking system: it retrieves evidence from Wikipedia and lets two judges — a large language model and a fine-tuned DeBERTa model — weigh it. Every verdict comes with its sources.**

**Live demo: [claimcheck-factcheck.streamlit.app](https://claimcheck-factcheck.streamlit.app)** · Trained checker: [hiir21/claimcheck-deberta-v3-fever](https://huggingface.co/hiir21/claimcheck-deberta-v3-fever)

Evaluated on 300 claims from the [FEVER](https://fever.ai) benchmark, the final system reaches **macro-F1 0.731**, up from 0.585 for a strong LLM answering alone.

---

## What it does

Paste a claim or a short paragraph. ClaimCheck:

1. **Splits** the text into single, checkable facts and skips opinions and questions ("Pizza is the best food" is not checked).
2. **Searches** Wikipedia for each fact, by the names in it and by the full sentence.
3. **Selects** the 5 most relevant sentences with sentence embeddings.
4. **Judges** the evidence twice: a large language model (gpt-oss-120b) and a DeBERTa-v3 model fine-tuned on FEVER.
5. **Combines** the two verdicts with a rule chosen on a separate development set, and returns
   **Supported**, **Refuted** or **Not enough evidence**, with the sentences it used.

## Results

All versions were evaluated on the same 300 FEVER claims (100 per label), with the same grader.
Macro-F1 is the main metric, because it counts each label equally. Ranges are 95% bootstrap confidence intervals.

| Version | What changes | Accuracy | Macro-F1 (95% CI) |
| --- | --- | --- | --- |
| V1 | LLM alone, no evidence | 0.630 | 0.585 (0.530–0.638) |
| V2 | + Wikipedia retrieval (RAG) | 0.627 | 0.624 (0.572–0.678) |
| V2.1 | + search by the names in the claim | 0.697 | 0.702 (0.652–0.749) |
| V2.1 + reranker | + cross-encoder reranker | 0.687 | 0.691 (0.637–0.739) — dropped |
| V3 | fine-tuned DeBERTa checker instead of the LLM | 0.697 | 0.680 (0.626–0.732) |
| **V3.1** | **LLM and checker combined** | **0.727** | **0.731 (0.684–0.779)** |

The final system's interval does not overlap V1's, so the improvement is clear rather than chance.

## What I learned from each step

- **Without evidence, the LLM confuses "unknown" with "false".** V1 caught only 19 of 100 claims that Wikipedia cannot settle, and labelled most of them false.
- **Retrieval was the bottleneck, so I measured it.** In V2 the system was right 85% of the time when it found the correct Wikipedia page, but only 19% when it didn't — and it found the page for only 52% of claims. Searching by the names in a claim (V2.1) raised page recall to **80%** while reading the same number of pages (3.1 vs 3.0), and macro-F1 to 0.702.
- **A popular technique did not help here.** A cross-encoder reranker (trained on web search, not fact verification) did not get the right page into the top 5 any more often (157 vs 158 claims) and slightly lowered the score, so it was dropped.
- **Two judges with opposite strengths.** The LLM is cautious (it catches uncheckable claims but misses false ones: REFUTES recall 0.58); the fine-tuned checker is decisive (REFUTES recall 0.83, but it rarely admits uncertainty). Same score, opposite errors.
- **Combining them beat both** — the checker overrides the LLM only when it is at least 95% sure. The rule was chosen on a separate 150-claim development set and applied once to the test set, so the test score is not tuned to the test claims.
- **Compression must be tested before shipping.** 8-bit quantisation broke the checker (it predicted SUPPORTS for every claim) and was rejected; bfloat16 halved its memory with 100% identical predictions, so the online app uses it.

## Limitations

- **Implicit contradictions.** "The Amazon River flows through Australia" returns *Not enough evidence*: Wikipedia says where the Amazon is, but never says it is not in Australia, and the LLM does not make that inference. This is the system's main remaining error (false claims labelled *Not enough evidence*).
- **Time.** The system does not reason about dates. Checking recent news against an older Wikipedia article can produce a confident but outdated *Refuted* (for example, a claim about a 2026 title change checked against the 2024 championship article).
- **Benchmark vs reality.** FEVER claims are short, single facts written from Wikipedia in 2018; today's Wikipedia differs in places, and real-world claims are messier.
- **English only**, and Wikipedia only for the verdict.

## How it is built

```
claimcheck/
├── app.py                    Streamlit web app
├── src/
│   ├── prepare_data.py       builds the 300-claim test set and 150-claim dev set from FEVER
│   ├── evaluate.py           grader: accuracy, macro-F1, bootstrap confidence intervals
│   ├── baseline_llm.py       V1: LLM alone
│   ├── retriever.py          Wikipedia search (+ name-based hybrid search), embeddings, optional reranker
│   ├── rag_llm.py            V2 / V2.1: LLM judges the retrieved evidence
│   ├── checker.py            V3: fine-tuned DeBERTa checker
│   ├── combine.py            V3.1: chooses the combination rule on the dev set, applies it once to the test set
│   ├── pipeline.py           the full system used by the app (claim splitting + V3.1)
│   ├── analyze_retrieval.py  diagnoses errors: was the right Wikipedia page found?
│   ├── check_search.py       compares search methods without the LLM
│   └── llm.py, clean_failed.py, compare_predictions.py   helpers
├── notebooks/train_checker.ipynb   fine-tuning on Google Colab (free T4 GPU, about 8 minutes)
├── data/                     test and dev sets, Wikipedia cache
└── results/                  every prediction file and scores.csv
```

**Stack:** Python, Groq API (gpt-oss-120b), Wikipedia API, sentence-transformers (all-MiniLM-L6-v2), Hugging Face Transformers and PEFT (LoRA), DeBERTa-v3-base, scikit-learn, Streamlit.

**The checker:** DeBERTa-v3-base fine-tuned with LoRA on 28,000 balanced claim–evidence pairs from FEVER-NLI (training split only; every test-set claim was removed beforehand to prevent leakage). Validation macro-F1 0.819 on held-out FEVER pairs.

## Run it yourself

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add a free Groq API key and CHECKER_MODEL=hiir21/claimcheck-deberta-v3-fever

streamlit run app.py        # the app

# reproduce the evaluation
python src/prepare_data.py
python src/baseline_llm.py && python src/evaluate.py results/v1_predictions.jsonl --name V1
python src/rag_llm.py --hybrid && python src/evaluate.py results/v2_hybrid_predictions.jsonl --name V2.1
python src/checker.py && python src/evaluate.py results/v3_predictions.jsonl --name V3
python src/combine.py apply && python src/evaluate.py results/v31_predictions.jsonl --name V3.1
```

The free Groq tier allows about one full 300-claim run per day.

## Acknowledgements

FEVER (Thorne et al., 2018) and FEVER-NLI (Nie et al., 2019) for the data; Wikipedia for the evidence; Groq for free LLM access.
Built with the help of an AI assistant (Claude), which wrote much of the code; I ran every experiment, checked the results and chose which ideas to keep.
