import asyncio
import os
import httpx
import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

nltk.download("punkt_tab", quiet=True)

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-3.5-flash-lite:generateContent"
)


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


async def _call_gemini(client: httpx.AsyncClient, api_key: str, prompt: str, semaphore: asyncio.Semaphore) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 2048,
        },
    }
    async with semaphore:
        resp = await client.post(
            f"{GEMINI_API_URL}?key={api_key}",
            headers={"Content-Type": "application/json"},
            json=payload,
        )
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:200]}")

    data = resp.json()
    candidates = data.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts and "text" in parts[0]:
            return parts[0]["text"].strip()
    raise RuntimeError("No summary returned from Gemini API.")


async def abstractive_summarize(text: str, max_length: int = 130, min_length: int = 30) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set on the server.")

    chunks = _split_chunks(text, chunk_words=2500, overlap=150, max_chunks=12)
    semaphore = asyncio.Semaphore(4)

    async with httpx.AsyncClient(timeout=45.0) as client:
        # Fast single-pass path for short/medium articles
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

        # Map phase: summarize all document sections concurrently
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

        # Reduce phase: synthesize section summaries into one cohesive final output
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
