"""CLI entrypoint for AMD AI League Match 4 Intelligent Web Information Retrieval."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

try:
    from .navigator import crawl_site
    from .parser import parse_pages
    from .retriever import retrieve_top_k
    from .verifier import extract_and_verify
except ImportError:
    from navigator import crawl_site
    from parser import parse_pages
    from retriever import retrieve_top_k
    from verifier import extract_and_verify

DEFAULT_OUTPUT_DIR = "/app/output"


def sanitize_result(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Enforce exact 2-key grading schema: {"answer": str, "source_urls": list[str]}."""
    if not isinstance(raw, dict):
        return {"answer": "", "source_urls": []}

    answer = str(raw.get("answer", "") or "").strip()
    raw_urls = raw.get("source_urls", [])
    if isinstance(raw_urls, str):
        source_urls = [raw_urls.strip()] if raw_urls.strip() else []
    elif isinstance(raw_urls, list):
        source_urls = [str(u).strip() for u in raw_urls if str(u).strip()]
    else:
        source_urls = []

    if not answer or not source_urls:
        return {"answer": "", "source_urls": []}

    return {"answer": answer, "source_urls": source_urls}


def run_pipeline(find_id: str, description: str, url: str) -> dict[str, Any]:
    """Execute crawl -> parse -> BM25 retrieve -> extract & verify."""
    del find_id
    pages = crawl_site(
        start_url=url,
        description=description,
        max_depth=3,
        max_pages=25,
        timeout=5.0,
    )
    if not pages:
        return {"answer": "", "source_urls": []}

    chunks, page_texts = parse_pages(pages, chunk_size=1200, overlap=200)
    if not chunks:
        return {"answer": "", "source_urls": []}

    top_chunks = retrieve_top_k(description, chunks, top_k=6)
    result = extract_and_verify(description, top_chunks, page_texts)
    return sanitize_result(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AMD AI League Match 4 - Intelligent Web Information Retrieval"
    )
    parser.add_argument("--find-id", required=True, help="Task identifier (e.g. find_03)")
    parser.add_argument("--description", required=True, help="Information retrieval question")
    parser.add_argument("--url", required=True, help="Target starting URL")
    args = parser.parse_args(argv)

    result: dict[str, Any] = {"answer": "", "source_urls": []}
    try:
        result = sanitize_result(run_pipeline(args.find_id, args.description, args.url))
    except Exception as exc:
        print(f"Pipeline error for {args.find_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        result = {"answer": "", "source_urls": []}
    finally:
        safe_result = sanitize_result(result)
        output_dir = Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{args.find_id}_output.json"
        serialized = json.dumps(safe_result, ensure_ascii=False, indent=2)
        output_path.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
