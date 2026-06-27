"""EPUB file parsing and text extraction service."""
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup
from ebooklib import epub

logger = logging.getLogger(__name__)


@dataclass
class EpubContent:
    """Extracted content from an EPUB file."""
    title: str = ""
    author: str = ""
    chapters: list[dict] = field(default_factory=list)  # [{title, text}]
    full_text: str = ""
    char_count: int = 0


def extract_epub(file_path: str | Path) -> EpubContent:
    """Extract all text content from an EPUB file.

    Args:
        file_path: Path to the EPUB file.

    Returns:
        EpubContent with title, author, chapters, and combined full_text.
    """
    result = EpubContent()
    file_path = Path(file_path)

    try:
        book = epub.read_epub(str(file_path))
    except Exception as e:
        logger.error("Failed to open EPUB: %s", e)
        raise ValueError(f"Cannot read EPUB file: {e}")

    # Extract metadata
    try:
        title_data = book.get_metadata("DC", "title")
        if title_data:
            result.title = str(title_data[0][0])
    except Exception:
        pass

    try:
        creator_data = book.get_metadata("DC", "creator")
        if creator_data:
            result.author = str(creator_data[0][0])
    except Exception:
        pass

    # Extract text from all HTML document items (type 9 = ITEM_DOCUMENT)
    html_items = [item for item in book.get_items()
                  if isinstance(item, epub.EpubHtml)]

    for item in html_items:
        try:
            content = item.get_content().decode("utf-8")
        except UnicodeDecodeError:
            try:
                content = item.get_content().decode("gbk")
            except Exception:
                logger.warning("Cannot decode chapter: %s", item.get_name())
                continue

        soup = BeautifulSoup(content, "html.parser")

        # Remove script and style
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()

        # Try to get chapter title from heading tags
        chapter_title = ""
        for heading in soup.find_all(["h1", "h2", "h3"]):
            heading_text = heading.get_text(strip=True)
            if heading_text and len(heading_text) > 1:
                chapter_title = heading_text
                break

        # Get body text
        body = soup.find("body")
        if body:
            text = body.get_text(separator="\n")
        else:
            text = soup.get_text(separator="\n")

        # Clean up whitespace
        text = _clean_text(text)

        if len(text.strip()) < 20:
            continue  # Skip very short sections (TOC, copyright, etc.)

        result.chapters.append({
            "title": chapter_title or f"Chapter {len(result.chapters) + 1}",
            "text": text,
            "char_count": len(text),
        })

        logger.debug("Extracted chapter: '%s' (%d chars)", chapter_title, len(text))

    if not result.chapters:
        raise ValueError("No readable text found in EPUB file")

    # Build combined text with chapter markers
    parts = []
    for i, ch in enumerate(result.chapters, 1):
        if ch["title"]:
            parts.append(f"\n\n=== 第{i}章 {ch['title']} ===\n\n")
        else:
            parts.append(f"\n\n=== 第{i}章 ===\n\n")
        parts.append(ch["text"])

    result.full_text = "".join(parts).strip()
    result.char_count = len(result.full_text)

    # Fallback title
    if not result.title:
        result.title = file_path.stem

    logger.info(
        "EPUB extracted: '%s' — %d chapters, %d total chars",
        result.title, len(result.chapters), result.char_count,
    )

    return result


def _clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove excessive newlines."""
    # Replace multiple newlines with double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace multiple spaces
    text = re.sub(r" {2,}", " ", text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return text.strip()
