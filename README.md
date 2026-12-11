# TradeGrub AI — Documentation RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that crawls the Single Page Application (SPA) documentation at `doc.tradegrub.com`, builds a local semantic FAISS vector index, and answers user questions with source URL citations and multi-turn conversational memory.

---

## Architecture & Pipeline

1. **Headless SPA Crawling (Playwright + BeautifulSoup):** Renders JavaScript-heavy documentation pages using Chromium, extracts navigation links before stripping UI boilerplate (`nav`, `header`, `footer`, `script`, `style`), and traverses internal links via Breadth-First Search (BFS).
2. **Semantic Chunking (Markdownify + LangChain Splitters):** Converts cleaned HTML to ATX Markdown—preserving inline links—then splits content structurally by headers (`#`, `##`, `###`) with a recursive character fallback for long sections.
3. **Local Vector Caching (HuggingFace Embeddings + FAISS):** Embeds chunks locally using `sentence-transformers/all-MiniLM-L6-v2` and saves the index to `faiss_index/`. Subsequent runs load the cached index immediately without re-crawling.
4. **History-Aware MMR Retrieval:** Reformulates follow-up questions into standalone queries using recent chat history, then retrieves diverse, non-redundant chunks via Maximal Marginal Relevance (MMR).
5. **Grounded QA Generation:** Injects each chunk's `source` URL into the prompt context and queries an OpenAI-compatible LLM endpoint (configured for Groq) with low temperature (`0.1`) to minimize hallucination.

---

## Key Highlights & Performance Tuning Parameters

Tuning these parameters lets you balance crawl coverage, retrieval accuracy, latency, and token usage:

### 1. Crawl Depth & Range (`MAX_DEPTH`, `MAX_PAGES`)
* **`MAX_DEPTH = 3`:** Controls how many link-hops away from `START_URL` the BFS crawler explores.
  * *Lower (`1–2`):* Faster indexing; covers top-level guides and landing pages.
  * *Higher (`3–4`):* Captures deeply nested API references and edge-case docs.
* **`MAX_PAGES = 100`:** Acts as a hard safety ceiling to prevent runaway crawls on large sites or cyclic URL structures.
* **Domain Trapping & Normalization:** `normalize_url()` strips fragments (`#section`) and trailing slashes, while `is_valid_doc_url()` restricts crawling strictly to `BASE_DOMAIN` and skips binary/static assets (`.png`, `.pdf`, `.js`, `.css`, etc.).

### 2. Chunking Range (`chunk_size`, `chunk_overlap`)
* **Two-Stage Semantic Splitting:**
  * `MarkdownHeaderTextSplitter` keeps conceptually related paragraphs together under their `Header 1 / 2 / 3` hierarchy.
  * `RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)` acts as a safety net for oversized sections.
* **Why it matters:** `chunk_size=1500` provides enough surrounding context for technical docs without bloating the LLM prompt, while `chunk_overlap=200` prevents sentences or code explanations from losing meaning across chunk boundaries.

### 3. Retrieval Diversity (`search_type="mmr"`, `k`, `fetch_k`)
Instead of standard similarity search (which often returns 5 nearly identical chunks from the same paragraph), the retriever uses **Maximal Marginal Relevance (MMR)**:
* **`fetch_k = 20`:** First fetches the top 20 most semantically similar candidate chunks from FAISS.
* **`k = 5`:** Selects the final 5 chunks from those 20 that maximize both **relevance to the query** and **diversity from each other**.
* **Optional `lambda_mult`:** You can add `"lambda_mult": 0.5` inside `search_kwargs` (range `0.0` = maximum diversity, `1.0` = pure similarity) to fine-tune how aggressively duplicate context is penalized.

### 4. Conversational Memory Window (`chat_history[-10:]`)
* Passes only the last **10 messages (5 user + 5 AI turns)** into the history-aware retriever and QA chain.
* Keeps token usage predictable, prevents context-window overflow, and avoids degrading retrieval quality with stale topics from earlier in the session.

### 5. Source Attribution (`document_prompt`)
* Uses `PromptTemplate.from_template("Source URL: {source}\n{page_content}")` so every retrieved chunk carries its exact page URL into the LLM context, enabling accurate inline link citations.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **SPA Crawler** | Playwright (Chromium) + BeautifulSoup4 + Markdownify |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (Local) |
| **Vector Store** | FAISS (`langchain-community`) |
| **Orchestration** | LangChain (`create_history_aware_retriever`, `create_retrieval_chain`) |
| **LLM Interface** | `langchain-openai` (`ChatOpenAI` pointing to Groq's OpenAI-compatible API) |

---

## Setup & Installation

### 1. Clone & Create Virtual Environment
```bash
git clone <your-repo-url>
cd tradegrubAi
python -m venv .venv
```

Activate the environment:
* **Windows:** `.venv\Scripts\activate`
* **macOS/Linux:** `source .venv/bin/activate`

### 2. Install Dependencies & Playwright Browsers
```bash
pip install -r requirements.txt
playwright install
```

### 3. Configure API Key
Create a `config.py` file in the project root (make sure `config.py` is listed in `.gitignore`):
```python
API_TOKEN = "your_groq_api_key_here"
```

### 4. Run the Chatbot
```bash
python app.py
```
* **First run:** Crawls `doc.tradegrub.com`, builds the FAISS index, and saves it to `faiss_index/`.
* **Subsequent runs:** Loads `faiss_index/` directly and starts the interactive CLI immediately.
* **Type `exit` or `quit`** to end the session.

---

## Rebuilding the Knowledge Base

If the TradeGrub documentation is updated and you want to re-index the site, delete the local `faiss_index/` directory and re-run `python app.py`:

```bash
# Windows (PowerShell)
Remove-Item -Recurse -Force faiss_index

# macOS / Linux
rm -rf faiss_index
```

---

## Project Structure

```text
tradegrubAi/
├── app.py               # Main crawler, FAISS indexer, RAG chain, and CLI loop
├── config.py            # Local API key configuration (gitignored)
├── requirements.txt     # Python dependencies
├── faiss_index/         # Cached local FAISS vector store (auto-generated)
└── README.md            # Project documentation
```
