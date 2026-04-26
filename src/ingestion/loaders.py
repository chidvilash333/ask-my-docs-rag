"""
src/ingestion/loaders.py
------------------------
Unified document loader that handles PDF, Markdown, and web pages.
Returns a list of LangChain Document objects with rich metadata.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List
from urllib.parse import urlparse

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# PDF loader
# ─────────────────────────────────────────────

def load_pdf(path: str | Path) -> List[Document]:
    """
    Load a PDF file using pdfplumber (better table/layout handling
    than PyPDF2).  Falls back to PyPDF2 if pdfplumber is unavailable.
    Each page becomes its own Document so we keep page-level metadata.
    """
    path = Path(path)
    docs: List[Document] = []

    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(path),
                                "source_type": "pdf",
                                "page": page_num,
                                "total_pages": len(pdf.pages),
                                "file_name": path.name,
                            },
                        )
                    )

    except ImportError:
        logger.warning("pdfplumber not found — falling back to PyPDF2")
        from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path),
                            "source_type": "pdf",
                            "page": page_num,
                            "total_pages": len(reader.pages),
                            "file_name": path.name,
                        },
                    )
                )

    logger.info("Loaded %d pages from PDF: %s", len(docs), path.name)
    return docs


# ─────────────────────────────────────────────
# Markdown loader
# ─────────────────────────────────────────────

def load_markdown(path: str | Path) -> List[Document]:
    """
    Load a Markdown file.  Splits on top-level headings (# …) so
    each section becomes its own Document — this keeps logical
    sections together before chunking.
    """
    path = Path(path)
    raw = path.read_text(encoding="utf-8")

    # Split on H1/H2 headings while keeping the heading text
    sections = re.split(r"(?m)^(#{1,2} .+)$", raw)

    docs: List[Document] = []
    current_heading = ""
    buffer = ""

    for part in sections:
        if re.match(r"^#{1,2} ", part):
            # Flush previous section
            if buffer.strip():
                docs.append(
                    Document(
                        page_content=buffer.strip(),
                        metadata={
                            "source": str(path),
                            "source_type": "markdown",
                            "section": current_heading,
                            "file_name": path.name,
                        },
                    )
                )
            current_heading = part.lstrip("#").strip()
            buffer = part + "\n"
        else:
            buffer += part

    # Flush last section
    if buffer.strip():
        docs.append(
            Document(
                page_content=buffer.strip(),
                metadata={
                    "source": str(path),
                    "source_type": "markdown",
                    "section": current_heading,
                    "file_name": path.name,
                },
            )
        )

    # If no headings found, treat whole file as one document
    if not docs:
        docs.append(
            Document(
                page_content=raw.strip(),
                metadata={
                    "source": str(path),
                    "source_type": "markdown",
                    "section": "full_document",
                    "file_name": path.name,
                },
            )
        )

    logger.info("Loaded %d sections from Markdown: %s", len(docs), path.name)
    return docs


# ─────────────────────────────────────────────
# Web page loader
# ─────────────────────────────────────────────

def load_webpage(url: str) -> List[Document]:
    """
    Fetch a web page and extract clean text using BeautifulSoup.
    Strips nav, footer, scripts, and ads.
    """
    import requests
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; RAGBot/1.0; +https://github.com/you/rag)"
        )
    }

    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "ads", "noscript", "iframe"]):
        tag.decompose()

    # Try to find the main content area
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"content|main|article", re.I))
        or soup.find(class_=re.compile(r"content|main|article", re.I))
        or soup.body
    )

    text = (main or soup).get_text(separator="\n", strip=True)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    domain = urlparse(url).netloc
    doc = Document(
        page_content=text,
        metadata={
            "source": url,
            "source_type": "webpage",
            "domain": domain,
            "title": soup.title.string.strip() if soup.title else url,
        },
    )

    logger.info("Loaded web page: %s (%d chars)", url, len(text))
    return [doc]


# ─────────────────────────────────────────────
# Unified entry point
# ─────────────────────────────────────────────

def load_documents(sources: List[str]) -> List[Document]:
    """
    Accept a mixed list of file paths and URLs.
    Auto-detects type by extension or URL scheme.

    Args:
        sources: List of file paths (PDF / Markdown) or http(s) URLs.

    Returns:
        Flat list of Document objects with metadata.
    """
    all_docs: List[Document] = []

    for src in sources:
        src_str = str(src).strip()
        try:
            if src_str.startswith("http://") or src_str.startswith("https://"):
                all_docs.extend(load_webpage(src_str))

            elif src_str.lower().endswith(".pdf"):
                all_docs.extend(load_pdf(src_str))

            elif src_str.lower().endswith((".md", ".markdown")):
                all_docs.extend(load_markdown(src_str))

            else:
                logger.warning("Unknown source type, skipping: %s", src_str)

        except Exception as exc:
            logger.error("Failed to load '%s': %s", src_str, exc, exc_info=True)

    logger.info("Total documents loaded: %d", len(all_docs))
    return all_docs
