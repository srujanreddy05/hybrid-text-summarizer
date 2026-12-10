import asyncio
from collections import OrderedDict
import time
import uuid
import fitz
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from summarizer import (
    extractive_summarize,
    abstractive_summarize,
    ocr_pdf_with_gemini,
    build_rag_index,
    answer_question,
)

app = FastAPI(title="Hybrid AI Text Summarizer & Document RAG")
app.mount("/static", StaticFiles(directory="static"), name="static")

RAG_STORE: OrderedDict[str, dict] = OrderedDict()
MAX_RAG_SESSIONS = 10


async def _store_rag_document(text: str, doc_id: str | None = None) -> str:
    doc_id = doc_id or uuid.uuid4().hex[:12]
    rag_index = await build_rag_index(text)
    RAG_STORE[doc_id] = rag_index
    while len(RAG_STORE) > MAX_RAG_SESSIONS:
        RAG_STORE.popitem(last=False)
    return doc_id


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    message = str(exc).strip() or f"{type(exc).__name__} occurred while processing the request."
    return JSONResponse(status_code=500, content={"detail": message})


class TextRequest(BaseModel):
    text: str
    mode: str = "abstractive"
    sentences: int = 3
    max_length: int = 130


class UrlRequest(BaseModel):
    url: str
    mode: str = "abstractive"
    sentences: int = 3
    max_length: int = 130


class AskRequest(BaseModel):
    doc_id: str
    question: str
    fallback_text: str | None = None


def extract_article_from_url(url: str) -> tuple[str, str]:
    clean_url = url.strip()
    if not clean_url:
        raise HTTPException(status_code=400, detail="URL cannot be empty.")
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    headers = {
        "User-Agent": "HybridTextSummarizer/1.0 (https://github.com/srujanreddy05/hybrid-text-summarizer)"
    }
    try:
        resp = requests.get(clean_url, headers=headers, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}")

    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else clean_url
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in soup.find_all("p")
        if len(p.get_text(strip=True).split()) >= 5
    ]
    article_text = "\n\n".join(paragraphs)

    if len(article_text.split()) < 30:
        raise HTTPException(
            status_code=400,
            detail="Could not extract enough article text (page may require JavaScript or block scrapers)."
        )
    return title, article_text


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/summarize/text")
async def summarize_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    start = time.perf_counter()
    rag_task = asyncio.create_task(_store_rag_document(req.text))

    if req.mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, req.text, req.sentences)
        strategy, chunks = "textrank", 1
    elif req.mode == "abstractive":
        res = await abstractive_summarize(req.text, max_length=req.max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")

    doc_id = await rag_task
    latency = round(time.perf_counter() - start, 3)

    return {
        "doc_id": doc_id,
        "source_text": req.text[:60000],
        "mode": req.mode,
        "strategy": strategy,
        "chunks_processed": chunks,
        "latency_seconds": latency,
        "original_words": len(req.text.split()),
        "summary_words": len(summary.split()),
        "summary": summary,
    }


@app.post("/summarize/url")
async def summarize_url(req: UrlRequest):
    title, article_text = await asyncio.to_thread(extract_article_from_url, req.url)

    start = time.perf_counter()
    rag_task = asyncio.create_task(_store_rag_document(article_text))

    if req.mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, article_text, req.sentences)
        strategy, chunks = "textrank", 1
    elif req.mode == "abstractive":
        res = await abstractive_summarize(article_text, max_length=req.max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")

    doc_id = await rag_task
    latency = round(time.perf_counter() - start, 3)

    return {
        "doc_id": doc_id,
        "source_text": article_text[:60000],
        "title": title,
        "url": req.url,
        "mode": req.mode,
        "strategy": strategy,
        "chunks_processed": chunks,
        "latency_seconds": latency,
        "original_words": len(article_text.split()),
        "summary_words": len(summary.split()),
        "summary": summary,
    }


@app.post("/summarize/pdf")
async def summarize_pdf(
    file: UploadFile = File(...),
    mode: str = Form("abstractive"),
    sentences: int = Form(3),
    max_length: int = Form(130),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = "\n".join(page.get_text() for page in doc)
    ocr_used = False

    if not full_text.strip():
        full_text = await ocr_pdf_with_gemini(pdf_bytes, max_pages=20)
        ocr_used = True

    if not full_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Could not extract text from PDF (even after Vision OCR)."
        )

    start = time.perf_counter()
    rag_task = asyncio.create_task(_store_rag_document(full_text))

    if mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, full_text, sentences)
        strategy, chunks = "textrank", 1
    else:
        res = await abstractive_summarize(full_text, max_length=max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]

    if ocr_used:
        strategy = f"{strategy} + vision-ocr"

    doc_id = await rag_task
    latency = round(time.perf_counter() - start, 3)

    return {
        "doc_id": doc_id,
        "source_text": full_text[:60000],
        "filename": file.filename,
        "pages": len(doc),
        "mode": mode,
        "strategy": strategy,
        "chunks_processed": chunks,
        "latency_seconds": latency,
        "original_words": len(full_text.split()),
        "summary_words": len(summary.split()),
        "summary": summary,
    }


@app.post("/ask")
async def ask_document(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    rag_index = RAG_STORE.get(req.doc_id)
    if not rag_index:
        if req.fallback_text and req.fallback_text.strip():
            await _store_rag_document(req.fallback_text, doc_id=req.doc_id)
            rag_index = RAG_STORE.get(req.doc_id)
        else:
            raise HTTPException(
                status_code=404,
                detail="Document session expired or not found. Please summarize the document again."
            )

    start = time.perf_counter()
    result = await answer_question(rag_index, req.question.strip())
    result["latency_seconds"] = round(time.perf_counter() - start, 3)
    return result
