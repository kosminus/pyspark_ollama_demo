# Fraud Detection with PySpark + Local LLM (Ollama)

A small PySpark pipeline that generates realistic sample banking transactions and analyzes them for potential fraud using a local LLM via LangChain + Ollama. Results are summarized to the console and written as partitioned Parquet files.

## Overview
- Generates synthetic transactions with a mix of normal and suspicious patterns.
- Uses a per-partition LLM call to score fraud risk for each transaction.
- Persists results to `fraud_analysis_results/` (partitioned by `fraud_risk`).
- Runs even without an LLM (falls back to safe JSON with error/unknown), so you can test the Spark pipeline independently.

## Project Layout
- `test.py`: Main script that generates data, runs the LLM-assisted analysis, prints summaries, and writes Parquet outputs.
- `banking_transactions_input/`: Sample input dataset written by the script.
- `fraud_analysis_results/`: Analysis output written by the script.
- `artifacts/`: Optional local folder for any extra artifacts (ignored by Git).

## Prerequisites
- Python 3.9+
- Java 8+ (required by PySpark). Ensure `JAVA_HOME` is set if Java is not auto-detected.
- Optional: [Ollama](https://ollama.com) running locally with a compatible model pulled (e.g., `llama3.1`).

## Installation
1. Create and activate a virtual environment (recommended):
   - `python -m venv .venv`
   - `source .venv/bin/activate` (Linux/macOS) or `.venv\\Scripts\\activate` (Windows)
2. Install dependencies:
   - `pip install -r requirements.txt`

## LLM Setup (Optional but recommended)
- Install and start Ollama (see Ollama docs for your OS).
- Pull a model, for example:
  - `ollama pull llama3.1`
- Configure environment variables (defaults shown):
  - `export OLLAMA_URL="http://127.0.0.1:11434"`
  - `export OLLAMA_MODEL="llama3.1:latest"`

If `langchain_ollama`/`langchain_classic` or a running Ollama instance are unavailable, the script will still run; analysis fields are filled with a safe JSON indicating an error/unknown status.

## Running
- `python spark_ollama.py`

What it does:
- Builds a `SparkSession` (default memory set in the script).
- Generates ~100 synthetic transactions.
- Runs LLM-based per-partition analysis.
- Prints distribution summaries and top risky transactions.
- Writes results to `fraud_analysis_results/` partitioned by `fraud_risk`.

Outputs created/overwritten:
- `banking_transactions_input/`
- `fraud_analysis_results/`

## Configuration
- Spark memory defaults are set in `spark_ollama.py`:
  - `spark.driver.memory = 4g`
  - `spark.executor.memory =2g`
  Adjust these for your machine if needed.
- Partitions for the analysis step are set in `spark_ollama.py` (example uses `num_partitions=4`). Lower this if you have fewer cores or limited memory.
- LLM connection is controlled via environment variables `OLLAMA_URL` and `OLLAMA_MODEL`.

## Troubleshooting
- Java not found: Install Java 8+ and set `JAVA_HOME`.
- Memory errors: Reduce Spark memory settings and/or `num_partitions` in `spark_ollama.py`.
- LLM errors or timeouts: Ensure Ollama is running, the model is pulled, and `OLLAMA_URL`/`OLLAMA_MODEL` are set correctly. The pipeline will still complete with fallback JSON if the LLM is unavailable.
- Parquet outputs not visible: Check that the working directory matches where you ran `python spark_ollama.py`.

## Notes
- This repo writes Parquet directories (not single files). Git ignores these output folders by default via `.gitignore`.
- The analytic prompts and normalization logic live in `_process_partition` within `spark_ollama.py`.

