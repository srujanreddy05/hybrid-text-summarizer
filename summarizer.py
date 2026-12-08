import os
import time
import nltk
import requests
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

nltk.download("punkt_tab", quiet=True)

HF_API_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"


def extractive_summarize(text: str, sentence_count: int = 3) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    summary_sentences = summarizer(parser.document, sentence_count)
    result = " ".join(str(sentence) for sentence in summary_sentences)
    return result if result.strip() else text[:500]


def _chunk_text(text: str, max_words: int = 550, max_chunks: int = 4) -> list[str]:
    words = text.split()[: max_words * max_chunks]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def abstractive_summarize(text: str, max_length: int = 130, min_length: int = 30) -> str:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is not set on the server.")

    headers = {"Authorization": f"Bearer {hf_token}"}
    chunks = _chunk_text(text, max_words=550, max_chunks=4)
    summaries = []

    for chunk in chunks:
        if len(chunk.split()) < 25:
            summaries.append(chunk)
            continue

        payload = {
            "inputs": chunk,
            "parameters": {
                "max_length": max_length,
                "min_length": min(min_length, max(10, max_length // 2)),
            },
        }

        for attempt in range(2):
            resp = requests.post(HF_API_URL, headers=headers, json=payload, timeout=45)
            if resp.status_code == 503 and attempt == 0:
                time.sleep(10)
                continue
            if not resp.ok:
                raise RuntimeError(f"Hugging Face API error ({resp.status_code}): {resp.text[:200]}")
            data = resp.json()
            if isinstance(data, list) and data and "summary_text" in data[0]:
                summaries.append(data[0]["summary_text"].strip())
            break

    return " ".join(summaries)
