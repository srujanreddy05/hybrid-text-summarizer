import time
import fitz
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from summarizer import extractive_summarize, abstractive_summarize

app = FastAPI(title="Hybrid AI Text Summarizer API")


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


def scrape_article(url: str) -> tuple[str, str]:
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    try:
        response = requests.get(clean_url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}")

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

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
def summarize_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    start = time.perf_counter()
    if req.mode == "extractive":
        summary = extractive_summarize(req.text, sentence_count=req.sentences)
    elif req.mode == "abstractive":
        summary = abstractive_summarize(req.text, max_length=req.max_length)
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")

    latency = round(time.perf_counter() - start, 3)
    return {
        "mode": req.mode,
        "latency_seconds": latency,
        "original_words": len(req.text.split()),
        "summary_words": len(summary.split()),
        "summary": summary
    }


@app.post("/summarize/url")
def summarize_url(req: UrlRequest):
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="URL cannot be empty.")

    title, article_text = scrape_article(req.url)
    start = time.perf_counter()

    if req.mode == "extractive":
        summary = extractive_summarize(article_text, sentence_count=req.sentences)
    elif req.mode == "abstractive":
        summary = abstractive_summarize(article_text, max_length=req.max_length)
    else:
        raise HTTPException(status_code=400, detail="Mode must be 'extractive' or 'abstractive'.")

    latency = round(time.perf_counter() - start, 3)
    return {
        "title": title,
        "mode": req.mode,
        "latency_seconds": latency,
        "original_words": len(article_text.split()),
        "summary_words": len(summary.split()),
        "summary": summary
    }


@app.post("/summarize/pdf")
async def summarize_pdf(
    file: UploadFile = File(...),
    mode: str = Form("abstractive"),
    max_length: int = Form(130)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = "\n".join(page.get_text() for page in doc)

    if not full_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    start = time.perf_counter()
    summary = (
        extractive_summarize(full_text)
        if mode == "extractive"
        else abstractive_summarize(full_text, max_length=max_length)
    )
    latency = round(time.perf_counter() - start, 3)

    return {
        "filename": file.filename,
        "pages": len(doc),
        "mode": mode,
        "latency_seconds": latency,
        "original_words": len(full_text.split()),
        "summary_words": len(summary.split()),
        "summary": summary
    }
