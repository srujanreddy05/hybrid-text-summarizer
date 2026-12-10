# Hybrid AI Text Summarizer & Document RAG

**Live App:** [hybrid-text-summarizer.onrender.com](https://hybrid-text-summarizer.onrender.com)  
**Interactive API Docs:** [hybrid-text-summarizer.onrender.com/docs](https://hybrid-text-summarizer.onrender.com/docs)

An Applied AI web application and FastAPI service that pairs **async Map-Reduce abstractive summarization**, **graph-based extractive summarization (TextRank)**, and **in-memory Vector RAG question answering** across raw text, scraped web articles, and multi-page PDFs—engineered to run inside a **512 MB RAM** cloud container.

---

## System Architecture

1. **Multi-Source Ingestion:**
   - **Raw Text:** Direct text input with real-time word-compression telemetry.
   - **Web Article Scraper:** Extracts clean paragraph text via `BeautifulSoup4` with custom `User-Agent` headers to bypass bot blocks.
   - **PDF Parser:** Extracts multi-page text streams in memory using `PyMuPDF` (`fitz`).
2. **Dual-Mode Summarization Engine:**
   - **Smart Abstractive (Async Map-Reduce + Gemini 3.5 Flash-Lite):** Uses `single-pass` inference for short documents and automatically switches to a concurrent `asyncio` + `httpx` **Map-Reduce** pipeline (overlapping 2,500-word chunks) for 15,000+ word articles and multi-page PDFs, complete with exponential backoff retries (`429`/`503`) and concurrency throttling.
   - **Fast Extractive (TextRank):** Local graph-based sentence ranking (`sumy` + `nltk`) delivering sub-0.1s latency with zero external API calls.
3. **In-Memory Vector RAG Q&A (`/ask`):**
   - Splits documents into overlapping 240-word passages and generates dense embeddings via `gemini-embedding-001` (`batchEmbedContents`), falling back automatically to an in-memory **TF-IDF cosine-similarity** ranker if embedding quotas are unavailable.
   - Retrieves top-k passages via cosine similarity and generates grounded answers with inline `[Excerpt N]` citations.

---

## Benchmark Results (25 CNN/DailyMail Test Articles)

| Mode | Engine | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Extractive | TextRank (`sumy`) | 0.228 | 0.089 | 0.152 | 0.09s |
| Abstractive | DistilBART (`sshleifer/distilbart-cnn-12-6`) | **0.353** | **0.161** | **0.267** | 4.82s |

*(Abstractive inference is routed through the Gemini 3.5 Flash-Lite API in production to preserve quality while keeping container RAM usage under 100 MB on Render.)*

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-page web interface |
| `POST` | `/summarize/text` | Summarizes raw text (`extractive` or `abstractive`) and builds a RAG index |
| `POST` | `/summarize/url` | Scrapes a webpage URL, runs Map-Reduce/TextRank, and indexes passages |
| `POST` | `/summarize/pdf` | Parses an uploaded PDF (`multipart/form-data`), summarizes, and indexes passages |
| `POST` | `/ask` | Answers grounded questions over an indexed document (`doc_id`) with similarity scores |

---

## Local Setup

```bash
git clone [https://github.com/srujanreddy05/hybrid-text-summarizer.git](https://github.com/srujanreddy05/hybrid-text-summarizer.git)
cd hybrid-text-summarizer
python -m venv venv
# Windows: venv\Scripts\activate | macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"   # PowerShell: $env:GEMINI_API_KEY="your_api_key_here"
uvicorn main:app --reload
```
