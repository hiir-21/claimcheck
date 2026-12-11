---
title: ClaimCheck
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Check factual claims against Wikipedia, with sources
---

# ClaimCheck

Paste a claim or a short paragraph. ClaimCheck splits it into single facts, searches Wikipedia for each one,
and lets two judges weigh the evidence: a large language model and a DeBERTa-v3 model fine-tuned on FEVER.

Evaluated on 300 FEVER claims: macro-F1 0.731.

- Code and evaluation: https://github.com/hiir-21/claimcheck
- Trained checker: https://huggingface.co/hiir21/claimcheck-deberta-v3-fever

ClaimCheck is a student research project and can be wrong: always read the sources.
