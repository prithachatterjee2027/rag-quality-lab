# RAG Quality Lab

A small demo of how I test AI systems, built with free open-source tools.

## What it tests
- Retrieval quality: Hit rate@k and MRR on a labeled test set
- Answer relevance: embedding similarity between question and answer
- Hallucination check: flags answer sentences unsupported by the context
- Robustness: typo perturbation test
- Responsible AI: PII detection with regex

## Tech
Python, Gradio, sentence-transformers (all-MiniLM-L6-v2)

## Known limitations
- Similarity is not truth: wrong numbers can still score as supported
- Thresholds are starting values, not calibrated
- Test set is small (6 questions)
- Regex PII detection misses names and addresses

## Live demo
