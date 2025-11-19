# AmbedkarGPT

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)]

AmbedkarGPT is a local, retrieval-augmented generation (RAG) QA system built for analyzing and answering questions about Dr. B.R. Ambedkar's speech texts. The system uses a local Ollama LLM (Mistral 7B), a ChromaDB local vector store, and HuggingFace sentence-transformer embeddings (all-MiniLM-L6-v2) to provide context-grounded answers without external APIs or costs.

**Status**: Ready for local use — evaluation and interactive modes are available.

**Contents**

- Project overview
- Requirements
- Quick start (Windows / PowerShell)
- Configuration
- Usage
- Evaluation and reports
- Troubleshooting
- Contributing
- License

**Project overview**

- Retrieval: ChromaDB local collection stores embeddings for `speech.txt` split into chunks.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` via `langchain_community.embeddings.HuggingFaceEmbeddings`.
- LLM: Ollama (local) running the Mistral 7B model for generation (no external API keys required).
- CLI: `main.py` provides interactive, one-shot, and evaluation modes.

## Quick Start (Windows / PowerShell)

From project root:

```powershell
# create and activate venv
python -m venv ./venv
./venv/Scripts/Activate

# install dependencies
pip install -r requirements.txt
```

Start interactive CLI:

```powershell
./venv/Scripts/Activate
python main.py --mode interactive
```

One-shot query:

```powershell
./venv/Scripts/Activate
python main.py --mode single --question "What is the real remedy?"
```

Run evaluation (produces `evaluation_report.md` and charts):

```powershell
./venv/Scripts/Activate
python main.py --mode eval
```

Rebuild the Chroma vector store (fresh start):

```powershell
# remove existing Chroma data and recreate on next run
Remove-Item -Recurse -Force ./chroma_db
./venv/Scripts/Activate
python main.py --mode interactive
```

**Requirements**

- Python 3.8+ (tested with Python 3.11)
- Windows PowerShell (examples below use PowerShell)
- Local Ollama runtime with Mistral 7B installed and running (see "Ollama" section)
- Virtual environment recommended

Install dependencies (from project root):

```powershell
# create venv (Windows PowerShell)
python -m venv ./venv
# activate
./venv/Scripts/Activate
# install
pip install -r requirements.txt
```

**Ollama (quick note)**

- Ollama must be installed and the Mistral 7B model available locally. Example steps (subject to Ollama docs):

```powershell
# Install Ollama (follow official installer for Windows)
# Verify ollama is running (terminal/command as per Ollama docs)
# Pull or use Mistral model locally via ollama CLI
ollama pull mistral
ollama run --model mistral  # or the command per your Ollama install
```

`initialize_llm()` in `embeddings_handler.py` performs a simple test invoke to confirm Ollama connectivity.

**Configuration**

- Main runtime settings live in `config.py`. Key variables:
  - `TEXT_FILE_PATH`: path to `speech.txt`
  - `CHUNK_SIZE`, `CHUNK_OVERLAP`: chunking parameters
  - `TOP_K_RESULTS`: number of chunks to retrieve
  - `VECTOR_STORE_PATH`: path where Chroma stores persist data
  - `LLM_MODEL`, `LLM_TEMPERATURE`

Update `config.py` before running if you need different settings.

**Usage**
From project root in an activated `venv`:

Interactive mode (menu-driven):

```powershell
./venv/Scripts/Activate
python main.py --mode interactive
```

One-shot (single question):

```powershell
./venv/Scripts/Activate
python main.py --mode single --question "What is the real remedy?"
```

Run evaluation suite (generates `evaluation_report.md` and charts):

```powershell
./venv/Scripts/Activate
python main.py --mode eval
```

Rebuild the Chroma vector store (delete existing DB directory then rebuild):

```powershell
# remove existing local chroma folder
Remove-Item -Recurse -Force ./chroma_db
# then re-run interactive or eval to recreate
./venv/Scripts/Activate; python main.py --mode interactive
```

**Evaluation & reports**

- Evaluation dataset: `evaluation_dataset.json` (each entry should include `id`, `question`, `ground_truth`, `expected_keywords`, etc.).
- Report: `evaluation_report.md` and charts (`semantic_similarity_scores.png`, `keyword_overlap_pie.png`, `response_time_hist.png`).
- The evaluation calculates:
  - Semantic similarity (cosine of normalized embeddings mapped to [0,1])
  - Keyword overlap (%)
  - Retrieval precision (fraction of returned chunks containing ground-truth text)

**Troubleshooting**

- "Error calculating semantic similarity: 'HuggingFaceEmbeddings' object has no attribute 'encode'":
  - Solution: ensure code uses `embed_documents` or `embed_query` provided by the LangChain wrapper (this has been fixed in the repo).
- Ollama connection failures:
  - Confirm Ollama daemon is running and the model is present. The LLM init function does a test invoke and will raise on failure.
- Chroma issues:
  - If the collection already exists and you want a fresh start, remove the `chroma_db` directory and rebuild.
- If plots fail to render in headless environments, confirm `matplotlib` backend is compatible or run with `show_plot=False` where available.

**Developer notes**

- Core files:
  - `main.py` — CLI, orchestration, grid-search helper
  - `embeddings_handler.py` — embeddings, evaluation, report generation
  - `retriever.py` — vector store creation and retriever setup
  - `config.py` — runtime configuration constants
- Tests: consider adding unit tests for `calculate_semantic_similarity` (mock embedding object) and `keyword_overlap_score`.

**Contributing**

- Fork and open a pull request. Keep changes focused (one logical change per PR), include tests for new behavior, and document config changes in the README.

**License & Contact**

- Include your preferred license here (not included by default). For questions, contact the project owner.

---

This README can be expanded with a quick architecture diagram, sample `evaluation_dataset.json` example entries, or CI instructions if you want to publish the project to GitHub and run tests automatically.

# AmbedkarGPT - Q&A System ![Python](https://img.shields.io/badge/python-3.8%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## Description

AmbedkarGPT is a Retrieval-Augmented Generation (RAG) based Q&A system built to answer questions from Dr. B.R. Ambedkar's historic speech "Annihilation of Caste." It leverages modern NLP tools like LangChain, ChromaDB, and Ollama for semantic search, local LLM inference, and robust evaluation—all running locally, no API keys required.

## About the Speech

Dr. B.R. Ambedkar's "Annihilation of Caste" is a landmark text in Indian social reform, critiquing the caste system and the authority of religious scriptures. The `speech.txt` excerpt focuses on the roots of caste, the role of the shastras, and the need for radical reform. This project uses a key passage to demonstrate retrieval-augmented Q&A.

## Features

- ✅ Semantic search using embeddings
- ✅ Local LLM (no API keys needed)
- ✅ Source citation for answers
- ✅ Built-in evaluation metrics
- ✅ Interactive CLI for exploration

## Prerequisites

- Python 3.8+
- Ollama with Mistral 7B model

## Installation

```bash
git clone https://github.com/yourusername/AmbedkarGPT-Intern-Task
cd AmbedkarGPT-Intern-Task
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull mistral
```

## Quick Start

```bash
python main.py --mode interactive
```

Sample questions to try:

- What is the real remedy?
- What must be done to the shastras?
- How is social reform like gardening?
- What is the real enemy?
- Why can't people get rid of caste?

## Project Structure

```
AmbedkarGPT-Intern-Task/
├── speech.txt              # Dr. Ambedkar's speech
├── main.py                 # Main application
├── config.py               # Configuration
├── embeddings_handler.py   # Embedding logic
├── retriever.py            # Vector search
├── evaluator.py            # Metrics
├── evaluation_dataset.json # Test questions
├── requirements.txt        # Dependencies
└── README.md               # Documentation
```

## How It Works

The system follows a RAG pipeline:

```
speech.txt → Chunks → Embeddings → ChromaDB → Retrieval → LLM → Answer
```

- **speech.txt**: Source text
- **Chunks**: Text split into overlapping segments
- **Embeddings**: Vector representations using sentence-transformers
- **ChromaDB**: Vector store for semantic search
- **Retrieval**: Top-k relevant chunks fetched
- **LLM**: Ollama Mistral 7B generates answer using context

## Sample Questions

- What is the real remedy?
- What must be done to the shastras?
- How is social reform like gardening?
- What authority must be overthrown?
- What metaphor is used for social reform?
- What will NOT solve the caste problem?

## Evaluation Results

| Metric                   | Value (Example) |
| ------------------------ | --------------- |
| Avg. Semantic Similarity | 0.89            |
| Avg. Keyword Overlap (%) | 85.0            |
| Avg. Retrieval Precision | 0.92            |
| Avg. Response Time (s)   | 1.23            |
| Total Questions          | 12              |

![semantic_similarity](semantic_similarity_scores.png)
![keyword_overlap](keyword_overlap_pie.png)
![response_time](response_time_hist.png)

## Configuration Options

See `config.py` for all parameters:

- `CHUNK_SIZE`: Number of characters per chunk (default: 300)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 50)
- `EMBEDDING_MODEL`: Embedding model name
- `LLM_MODEL`: LLM model name (default: "mistral")
- `LLM_TEMPERATURE`: LLM temperature (default: 0.7)
- `VECTOR_STORE_PATH`: Path for ChromaDB
- `TOP_K_RESULTS`: Number of chunks retrieved
- `MAX_RESPONSE_TOKENS`: Max tokens in LLM response

**When to adjust:**

- Increase `CHUNK_SIZE` for more context per chunk
- Adjust `TOP_K_RESULTS` for broader/narrower retrieval
- Tune `LLM_TEMPERATURE` for more/less creative answers

## Design Decisions

- **Chunk size = 300**: Balances context and retrieval granularity
- **all-MiniLM-L6-v2 embeddings**: Fast, accurate, open-source
- **Mistral 7B**: Efficient, high-quality local LLM

## Troubleshooting

- **Ollama not running?**
  - Start with `ollama serve` or reinstall
- **speech.txt not found?**
  - Ensure the file is in the project root
- **ChromaDB errors?**
  - Check vector store path and permissions
- **Other issues?**
  - See `ambedkar_gpt.log` for details

## Future Improvements

- Add more speeches and sources
- Web interface for broader access
- Conversation history and context retention

## About the Data (speech.txt)

**Excerpt used:**

> The real remedy is to destroy the belief in the sanctity of the shastras. ... The real enemy is the belief in the shastras.

**Citation:**

- B.R. Ambedkar, "Annihilation of Caste" (1936)

## License

MIT

## Author

Pallab Sar
