"""Structure-preserving HTML parser and overlapping page chunker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import Any

from bs4 import BeautifulSoup, Tag

try:
    from .navigator import CrawledPage
except ImportError:
    from navigator import CrawledPage


@dataclass
class PageChunk:
    """Overlapping text window extracted from a crawled page."""

    url: str
    title: str
    chunk_index: int
    text: str


@dataclass
class ParsedPage:
    """Full parsed text and overlapping chunks for a single page."""

    url: str
    title: str
    text: str
    chunks: list[PageChunk]


def _clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _flatten_json_ld(data: Any, prefix: str = "") -> list[str]:
    """Recursively flatten JSON-LD objects into Key: Value lines."""
    lines: list[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key == "@context":
                continue
            label = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json_ld(value, label))
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            label = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            lines.extend(_flatten_json_ld(item, label))
    elif data is not None:
        val_str = _clean_inline(str(data))
        if val_str and prefix:
            lines.append(f"{prefix}: {val_str}")
    return lines


def _extract_row_cells(row: Tag) -> list[str]:
    cells: list[str] = []
    for cell in row.find_all(["th", "td"], recursive=False):
        text = _clean_inline(cell.get_text(" ", strip=True))
        colspan_raw = cell.get("colspan", 1)
        try:
            colspan = max(1, int(colspan_raw))
        except (TypeError, ValueError):
            colspan = 1
        cells.extend([text] * colspan)
    return cells


def _linearize_table(table: Tag) -> list[str]:
    """Linearize HTML table rows into `[Row | Column]: Value` lines."""
    rows = table.find_all("tr")
    if not rows:
        return []

    headers: list[str] = []
    body_rows: list[Tag] = []

    thead = table.find("thead")
    if thead:
        thead_rows = thead.find_all("tr")
        if thead_rows:
            headers = _extract_row_cells(thead_rows[-1])
        thead_row_set = set(thead_rows)
        body_rows = [r for r in rows if r not in thead_row_set]
    else:
        first_row = rows[0]
        if first_row.find_all("th", recursive=False) and not first_row.find_all("td", recursive=False):
            headers = _extract_row_cells(first_row)
            body_rows = rows[1:]
        else:
            body_rows = rows

    lines: list[str] = []
    for row in body_rows:
        cells = _extract_row_cells(row)
        if not any(cells):
            continue

        if headers and len(cells) >= 2:
            row_label = cells[0] or "Row"
            for idx in range(1, len(cells)):
                val = cells[idx]
                if not val:
                    continue
                col_name = headers[idx] if idx < len(headers) and headers[idx] else f"Column {idx + 1}"
                lines.append(f"[{row_label} | {col_name}]: {val}")
        elif headers and len(cells) == 1:
            col_name = headers[0] if headers[0] else "Value"
            lines.append(f"[{cells[0]} | {col_name}]: {cells[0]}")
        elif len(cells) == 2:
            key, val = cells[0], cells[1]
            if key and val:
                lines.append(f"[{key} | Value]: {val}")
            elif key or val:
                lines.append(key or val)
        else:
            row_label = cells[0] or "Row"
            for idx in range(1, len(cells)):
                val = cells[idx]
                if val:
                    lines.append(f"[{row_label} | Column {idx + 1}]: {val}")

    return lines


def _linearize_dl(dl_tag: Tag) -> list[str]:
    """Linearize <dl> description lists into `Term: Definition` lines."""
    lines: list[str] = []
    current_terms: list[str] = []
    for child in dl_tag.find_all(["dt", "dd"]):
        text = _clean_inline(child.get_text(" ", strip=True))
        if not text:
            continue
        if child.name == "dt":
            current_terms.append(text)
        elif child.name == "dd":
            term = " / ".join(current_terms) if current_terms else "Term"
            lines.append(f"{term}: {text}")
            current_terms = []
    return lines


def _extract_json_ld_lines(soup: BeautifulSoup) -> list[str]:
    lines: list[str] = []
    for script in soup.find_all("script"):
        stype = script.get("type")
        if isinstance(stype, list):
            stype = " ".join(stype)
        if not isinstance(stype, str) or "ld+json" not in stype.lower():
            continue
        raw = script.string or script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        lines.extend(_flatten_json_ld(parsed))
    return lines


def parse_html(html: str, url: str, content_type: str = "text/html") -> tuple[str, str]:
    """Parse HTML or plain text into (title, structured_text)."""
    del url  # Kept in signature for caller symmetry/future debugging
    ctype = content_type.split(";", 1)[0].strip().lower() if content_type else "text/html"
    if ctype and "html" not in ctype:
        if ctype == "application/json":
            try:
                parsed = json.loads(html)
                lines = _flatten_json_ld(parsed)
                if lines:
                    return "", "\n".join(lines)
            except json.JSONDecodeError:
                pass
        cleaned_lines = [_clean_inline(line) for line in html.splitlines()]
        return "", "\n".join(line for line in cleaned_lines if line)

    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title:
        title = _clean_inline(soup.title.get_text(" ", strip=True))

    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta_tag and meta_tag.get("content"):
        meta_desc = _clean_inline(str(meta_tag.get("content")))

    json_ld_lines = _extract_json_ld_lines(soup)

    for tag in soup.find_all(["script", "style", "noscript", "svg", "iframe", "template"]):
        tag.decompose()

    # Replace nested or top-level tables bottom-up so inner tables aren't lost
    for table in reversed(soup.find_all("table")):
        table_lines = _linearize_table(table)
        replacement = "\n" + "\n".join(table_lines) + "\n" if table_lines else "\n"
        table.replace_with(replacement)

    for dl in reversed(soup.find_all("dl")):
        dl_lines = _linearize_dl(dl)
        replacement = "\n" + "\n".join(dl_lines) + "\n" if dl_lines else "\n"
        dl.replace_with(replacement)

    for br in soup.find_all("br"):
        br.replace_with("\n")

    block_tags = (
        "p",
        "div",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "main",
        "aside",
        "blockquote",
        "pre",
        "hr",
        "figure",
        "figcaption",
    )
    for block in soup.find_all(block_tags):
        block.insert_before("\n")
        block.insert_after("\n")

    raw_text = soup.get_text()
    lines: list[str] = []
    if title:
        lines.append(f"Title: {title}")
    if meta_desc:
        lines.append(f"Meta Description: {meta_desc}")

    for raw_line in raw_text.splitlines():
        cleaned = _clean_inline(raw_line)
        if cleaned:
            lines.append(cleaned)

    if json_ld_lines:
        lines.append("Structured Data:")
        lines.extend(json_ld_lines)

    return title, "\n".join(lines)


def chunk_text(
    text: str,
    url: str,
    title: str = "",
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[PageChunk]:
    """Split text into overlapping ~chunk_size windows aligned on line breaks when possible."""
    if not text or not text.strip():
        return []

    if len(text) <= chunk_size:
        return [PageChunk(url=url, title=title, chunk_index=0, text=text)]

    chunks: list[PageChunk] = []
    start = 0
    length = len(text)
    step_overlap = max(0, min(overlap, chunk_size // 2))
    idx = 0

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            newline_pos = text.rfind("\n", start + chunk_size // 2, end)
            if newline_pos != -1:
                end = newline_pos + 1

        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(PageChunk(url=url, title=title, chunk_index=idx, text=chunk_str))
            idx += 1

        if end >= length:
            break

        next_start = max(start + 1, end - step_overlap)
        if next_start > 0 and next_start < length:
            prev_nl = text.rfind("\n", start, next_start)
            if prev_nl != -1 and prev_nl + 1 > start:
                next_start = prev_nl + 1
        start = next_start

    return chunks


def parse_pages(
    pages: Sequence[CrawledPage],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> tuple[list[PageChunk], dict[str, str]]:
    """Parse crawled pages into chunks and a URL->full_text mapping."""
    all_chunks: list[PageChunk] = []
    page_texts: dict[str, str] = {}

    for page in pages:
        title, full_text = parse_html(page.html, page.url, page.content_type)
        if not full_text:
            continue
        page_texts[page.url] = full_text
        all_chunks.extend(
            chunk_text(
                text=full_text,
                url=page.url,
                title=title,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    return all_chunks, page_texts
