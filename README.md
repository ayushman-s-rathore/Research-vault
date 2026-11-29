# ResearchVault

ResearchVault is a command-line assistant for asking questions about a local collection of research PDFs. It retrieves relevant passages and uses Ollama to generate an answer. The prompt asks the model to cite its evidence with references like `[1]`; the CLI lists the retrieved passages’ PDF filenames, page numbers, and reranker scores.

## Quick start

You’ll need Python 3, Docker (or an existing Qdrant server), and Ollama. Run the commands below from the repository root.

### 1. Install dependencies

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt rank-bm25
```

`rank-bm25` is required by the keyword retriever but is not listed in `requirements.txt`.

### 2. Start Qdrant and Ollama

If Qdrant is not already running on `localhost:6333`, start it with Docker. The named volume keeps the index between container restarts.

```sh
docker run -d --name researchvault-qdrant -p 127.0.0.1:6333:6333 \
  -v researchvault-qdrant:/qdrant/storage qdrant/qdrant
```

Start Ollama (run `ollama serve` in a separate terminal if it isn’t already running), then download the default generation model:

```sh
ollama pull qwen3.5:4b
```

### 3. Configure the models

Create or update `.env` in the repository root:

```dotenv
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_BASE_URL=http://localhost:11434
```

`EMBEDDING_MODEL` is required; the other two values shown are defaults. Use the same embedding model for indexing and searching. If you change it, build a fresh index before querying. The Hugging Face embedding and reranking models may download on first use.

### 4. Index PDFs and ask a question

Put your research PDFs directly in `papers/`, creating the folder if needed. The folder is ignored by Git, so a fresh clone won’t contain your PDFs. Keep the files there after indexing: keyword search still reads them from disk.

```sh
python -m app.ingestion
python -m app.main
```

At the prompt, try `What limitations do the papers report?` or type `exit` to quit. Run ingestion before your first query so the `research_papers` collection exists in Qdrant. Ingestion processes the whole folder and adds points to the existing collection, so rerunning it against the same PDFs can create duplicates.

## How it works

1. `app/ingestion.py` extracts PDF text page by page, splits it into overlapping chunks, and stores embeddings in Qdrant.
2. `app/retrieval.py` finds semantically similar chunks, while `app/bm25.py` looks for keyword matches.
3. `app/generation.py` merges the two rankings using reciprocal rank fusion. `app/rerank.py` then scores each candidate against the question and keeps the strongest matches.
4. Ollama generates an answer from the selected passages. `app/main.py` prints the answer and the retrieved sources so you can check the citations against the original PDFs.
