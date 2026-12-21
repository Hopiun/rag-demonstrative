# Lab 3 — Compact RAG Pipeline Demonstration

> **Educational Project Notice:** This repository is a university laboratory work created strictly for educational and demonstration purposes. It is not intended as a production-ready system or a full-scale pet project. In particular, it does **not** include automated evaluation frameworks or metrics such as **Ragas**, **faithfulness score**, **LLM-as-a-judge**, or other automated eval pipelines — answer quality is inspected manually via a compact test set.

## Overview

A lightweight Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **Chroma**, **HuggingFace Embeddings** (`BAAI/bge-small-en-v1.5`), and **Google Gemini** (`gemini-3.5-flash-lite` / `gemini-embedding-2`).

The knowledge base (`data/`) is a compact, demonstrative collection of board game rules (*Chess*, *Monopoly*, *Super Farmer*, *UNO*), paired with 8 test questions (`questions.csv`) covering table lookups, multi-condition rules, multi-chunk retrieval, cross-document aggregation, and an unanswerable question.

## Project Structure

- `main.py` — `RAGPipeline`, `ContextResult`, `LLMResponse`, and experiment helpers (`load_questions`, `run_questions`, `append_markdown_cells`).
- `data/` — Markdown rulebooks and referenced images.
- `questions.csv` — 8 test questions with expected answers and question types.
- `experiments/` — Experiment template and notebooks (`exp_1` through `exp_6`):
  - **exp_1:** `RecursiveCharacterTextSplitter` (`1000 / 500`, `top_k=1`) → **4 / 8**
  - **exp_2:** `RecursiveCharacterTextSplitter` (`500 / 100`, `top_k=2`) → **6 / 8**
  - **exp_3:** `RecursiveCharacterTextSplitter` (`400 / 100`, `top_k=6`) → **7 / 8**
  - **exp_4:** `SemanticChunker` (`percentile`, `top_k=5`) → **8 / 8**
  - **exp_5:** `ExperimentalMarkdownSyntaxTextSplitter` (`top_k=6`) → **8 / 8**
  - **exp_6:** `ExperimentalMarkdownSyntaxTextSplitter` + `gemini-embedding-2` (`top_k=5`) → **8 / 8**
- `.env.example` — Environment variable template (`API_KEY`).

## Setup

1. Install dependencies (LangChain, Chroma, HuggingFace/Sentence-Transformers, `langchain-experimental`, `nbformat`, `python-dotenv`).
2. Copy `.env.example` to `.env` and set your `API_KEY` (or `GOOGLE_API_KEY`).
3. Run any notebook in `experiments/exp_*/` (vector stores are generated locally and excluded via `.gitignore`).
