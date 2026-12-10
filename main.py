import asyncio
import time
import fitz
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from summarizer import extractive_summarize, abstractive_summarize

app = FastAPI(title="Hybrid AI Text Summarizer")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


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
    if req.mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, req.text, req.sentences)
        strategy, chunks = "textrank", 1
    elif req.mode == "abstractive":
        res = await abstractive_summarize(req.text, max_length=req.max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")
    latency = round(time.perf_counter() - start, 3)

    return {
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
    if req.mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, article_text, req.sentences)
        strategy, chunks = "textrank", 1
    elif req.mode == "abstractive":
        res = await abstractive_summarize(article_text, max_length=req.max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")
    latency = round(time.perf_counter() - start, 3)

    return {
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

    if not full_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    start = time.perf_counter()
    if mode == "extractive":
        summary = await asyncio.to_thread(extractive_summarize, full_text, sentences)
        strategy, chunks = "textrank", 1
    else:
        res = await abstractive_summarize(full_text, max_length=max_length)
        summary, strategy, chunks = res["summary"], res["strategy"], res["chunks_processed"]
    latency = round(time.perf_counter() - start, 3)

    return {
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
