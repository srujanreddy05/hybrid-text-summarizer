import asyncio
import base64
import math
import os
import random
import re
from collections import Counter
import fitz
import httpx
import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

nltk.download("punkt_tab", quiet=True)

GEMINI_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-3.5-flash-lite:generateContent"
)
GEMINI_EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:embedContent"
)
GEMINI_BATCH_EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:batchEmbedContents"
)
RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


def extractive_summarize(text: str, sentence_count: int = 3) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    summary_sentences = summarizer(parser.document, sentence_count)
    result = " ".join(str(sentence) for sentence in summary_sentences)
    return result if result.strip() else text[:500]


def _split_chunks(text: str, chunk_words: int = 2500, overlap: int = 150, max_chunks: int = 12) -> list[str]:
    words = text.split()
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_words])
        if chunk.strip():
            chunks.append(chunk)
        if len(chunks) >= max_chunks:
            break
    return chunks


async def _call_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    prompt: str,
    semaphore: asyncio.Semaphore,
    max_retries: int = 4,
) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 8192,
        },
    }

    last_error = "Gemini API request failed."
    for attempt in range(max_retries):
        try:
            async with semaphore:
                resp = await client.post(
                    f"{GEMINI_GENERATE_URL}?key={api_key}",
                    headers={"Content-Type": "application/json"},
                    json=payload,
                )
        except httpx.RequestError as exc:
            last_error = f"Network error ({type(exc).__name__}): {exc}"
            if attempt < max_retries - 1:
                await asyncio.sleep((1.5 * (2 ** attempt)) + random.uniform(0, 0.5))
                continue
            raise RuntimeError(last_error)

        if resp.status_code in RETRYABLE_STATUS_CODES:
            last_error = f"Gemini API error ({resp.status_code}): {resp.text[:200]}"
            if attempt < max_retries - 1:
                await asyncio.sleep((1.5 * (2 ** attempt)) + random.uniform(0, 0.6))
                continue
            raise RuntimeError(last_error)

        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:200]}")

        data = resp.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text_parts = [pt["text"] for pt in parts if "text" in pt and not pt.get("thought")]
            if text_parts:
                return "".join(text_parts).strip()
            finish_reason = candidates[0].get("finishReason", "UNKNOWN")
            raise RuntimeError(f"Gemini returned no text (finishReason: {finish_reason}).")
        raise RuntimeError("No candidates returned from Gemini API.")

    raise RuntimeError(last_error)


async def ocr_pdf_with_gemini(pdf_bytes: bytes, max_pages: int = 20) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set on the server.")

    def _render_pages() -> list[str]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        encoded = []
        for idx in range(min(len(doc), max_pages)):
            pix = doc[idx].get_pixmap(dpi=115)
            encoded.append(base64.b64encode(pix.tobytes("jpeg")).decode("ascii"))
        return encoded

    b64_pages = await asyncio.to_thread(_render_pages)
    if not b64_pages:
        return ""

    semaphore = asyncio.Semaphore(2)
    batch_size = 10
    batches = [b64_pages[i : i + batch_size] for i in range(0, len(b64_pages), batch_size)]

    async def _transcribe_batch(client: httpx.AsyncClient, images: list[str]) -> str:
        parts: list[dict] = [
            {
                "text": (
                    "Transcribe all readable text, headings, bullet points, algorithms, and notes "
                    "from these scanned PDF pages accurately in reading order. Return only the extracted text."
                )
            }
        ]
        for img_b64 in images:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": img_b64}})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 8192,
            },
        }
        last_error = "Vision OCR failed."
        for attempt in range(4):
            try:
                async with semaphore:
                    resp = await client.post(
                        f"{GEMINI_GENERATE_URL}?key={api_key}",
                        headers={"Content-Type": "application/json"},
                        json=payload,
                    )
            except httpx.RequestError as exc:
                last_error = f"OCR network error ({type(exc).__name__}): {exc}"
                if attempt < 3:
                    await asyncio.sleep((1.5 * (2 ** attempt)) + random.uniform(0, 0.5))
                    continue
                raise RuntimeError(last_error)

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"Gemini OCR error ({resp.status_code}): {resp.text[:200]}"
                if attempt < 3:
                    await asyncio.sleep((1.5 * (2 ** attempt)) + random.uniform(0, 0.6))
                    continue
                raise RuntimeError(last_error)

            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini OCR error ({resp.status_code}): {resp.text[:200]}")

            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                resp_parts = candidates[0].get("content", {}).get("parts", [])
                text_parts = [pt["text"] for pt in resp_parts if "text" in pt and not pt.get("thought")]
                if text_parts:
                    return "".join(text_parts).strip()
            return ""
        raise RuntimeError(last_error)

    async with httpx.AsyncClient(timeout=75.0) as client:
        results = await asyncio.gather(*[_transcribe_batch(client, batch) for batch in batches])
    return "\n\n".join(r for r in results if r.strip())


async def abstractive_summarize(text: str, max_length: int = 130, min_length: int = 30) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set on the server.")

    chunks = _split_chunks(text, chunk_words=2500, overlap=150, max_chunks=12)
    semaphore = asyncio.Semaphore(2)

    async with httpx.AsyncClient(timeout=60.0) as client:
        if len(chunks) == 1:
            prompt = (
                f"Write a clear, factual abstractive summary of the following text in approximately "
                f"{max_length} words. Return only the summary paragraph without headings or bullet points:\n\n"
                f"{chunks[0]}"
            )
            summary = await _call_gemini(client, api_key, prompt, semaphore)
            return {
                "summary": summary,
                "strategy": "single-pass",
                "chunks_processed": 1,
            }

        map_tasks = [
            _call_gemini(
                client,
                api_key,
                f"Extract and summarize the core facts and key arguments from Section {idx + 1} "
                f"in ~120 words:\n\n{chunk}",
                semaphore,
            )
            for idx, chunk in enumerate(chunks)
        ]
        section_summaries = await asyncio.gather(*map_tasks)

        combined_notes = "\n\n".join(
            f"[Section {i + 1}]: {s}" for i, s in enumerate(section_summaries)
        )
        reduce_prompt = (
            f"Synthesize the following section summaries from a long document into a single, "
            f"cohesive, non-repetitive abstractive summary of approximately {max_length} words. "
            f"Return only the final summary paragraph without headings or bullet points:\n\n"
            f"{combined_notes}"
        )
        final_summary = await _call_gemini(client, api_key, reduce_prompt, semaphore)
        return {
            "summary": final_summary,
            "strategy": "map-reduce",
            "chunks_processed": len(chunks),
        }


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tfidf_rank(chunks: list[str], query: str, top_k: int = 3) -> list[tuple[int, float]]:
    tokenized_docs = [re.findall(r"[a-z0-9]{2,}", c.lower()) for c in chunks]
    q_tokens = re.findall(r"[a-z0-9]{2,}", query.lower())
    if not q_tokens:
        return [(i, 0.0) for i in range(min(top_k, len(chunks)))]

    num_docs = len(tokenized_docs)
    df = Counter()
    for tokens in tokenized_docs:
        df.update(set(tokens))

    idf = {term: math.log((num_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}
    q_counts = Counter(q_tokens)
    q_vec = {t: (c / len(q_tokens)) * idf.get(t, 1.0) for t, c in q_counts.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored = []
    for idx, tokens in enumerate(tokenized_docs):
        if not tokens:
            scored.append((idx, 0.0))
            continue
        d_counts = Counter(tokens)
        d_vec = {t: (c / len(tokens)) * idf.get(t, 1.0) for t, c in d_counts.items()}
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        scored.append((idx, dot / (q_norm * d_norm)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


async def build_rag_index(text: str) -> dict:
    passages = _split_chunks(text, chunk_words=240, overlap=40, max_chunks=40)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if api_key and passages:
        try:
            requests_payload = [
                {
                    "model": "models/gemini-embedding-001",
                    "content": {"parts": [{"text": p}]},
                }
                for p in passages
            ]
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    f"{GEMINI_BATCH_EMBED_URL}?key={api_key}",
                    headers={"Content-Type": "application/json"},
                    json={"requests": requests_payload},
                )
            if resp.status_code == 200:
                embeddings = [e.get("values", []) for e in resp.json().get("embeddings", [])]
                if len(embeddings) == len(passages) and embeddings[0]:
                    return {
                        "method": "gemini-embedding-001",
                        "passages": passages,
                        "vectors": embeddings,
                    }
        except Exception:
            pass

    return {
        "method": "tfidf-cosine",
        "passages": passages,
        "vectors": None,
    }


async def answer_question(rag_index: dict, question: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set on the server.")

    passages = rag_index.get("passages", [])
    if not passages:
        raise RuntimeError("No indexed passages available for this document.")

    method = rag_index.get("method", "tfidf-cosine")
    top_ranked: list[tuple[int, float]] = []

    if method == "gemini-embedding-001" and rag_index.get("vectors"):
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{GEMINI_EMBED_URL}?key={api_key}",
                    headers={"Content-Type": "application/json"},
                    json={
                        "model": "models/gemini-embedding-001",
                        "content": {"parts": [{"text": question}]},
                    },
                )
            if resp.status_code == 200:
                q_vec = resp.json().get("embedding", {}).get("values", [])
                if q_vec:
                    scored = [
                        (idx, _cosine_similarity(q_vec, doc_vec))
                        for idx, doc_vec in enumerate(rag_index["vectors"])
                    ]
                    scored.sort(key=lambda item: item[1], reverse=True)
                    top_ranked = scored[:3]
        except Exception:
            top_ranked = []

    if not top_ranked:
        method = "tfidf-cosine"
        top_ranked = _tfidf_rank(passages, question, top_k=3)

    context_blocks = []
    sources = []
    for rank, (idx, score) in enumerate(top_ranked, start=1):
        passage = passages[idx]
        context_blocks.append(f"[Excerpt {rank}]: {passage}")
        sources.append(
            {
                "excerpt": rank,
                "similarity": round(score, 3),
                "preview": passage[:240] + ("..." if len(passage) > 240 else ""),
            }
        )

    qa_prompt = (
        "Answer the user's question concisely in 3-5 sentences using ONLY the document excerpts below. "
        "Cite excerpt numbers like [Excerpt 1] when supporting facts.\n\n"
        f"Document Excerpts:\n{chr(10).join(context_blocks)}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    semaphore = asyncio.Semaphore(1)
    async with httpx.AsyncClient(timeout=60.0) as client:
        answer = await _call_gemini(client, api_key, qa_prompt, semaphore)

    return {
        "answer": answer,
        "retrieval_method": method,
        "passages_indexed": len(passages),
        "sources": sources,
    }
