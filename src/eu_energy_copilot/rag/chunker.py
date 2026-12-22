"""Structured heading-aware Markdown and page-aware PDF chunker for regulatory documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

from eu_energy_copilot.llm.base import estimate_tokens

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_PDF_SECTION_RE = re.compile(r"^(?:\d+(?:\.\d+)?\.\s+.+|Article\s+\d+.+|Seccion\s+\d+.+)$", re.IGNORECASE)
_PAGE_FOOTER_RE = re.compile(r"^Page\s+\d+\s*$", re.IGNORECASE)


class CorpusDocumentMeta(BaseModel):
    """Metadata describing a public regulatory document in data/corpus/manifest.json."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    title: str
    source_org: str
    source_type: Literal["markdown", "pdf"]
    effective_date: str
    language: str
    source_url: str
    topics: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Atomic indexed text unit retaining full document, section, and page provenance."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    document_title: str
    source_org: str
    source_type: Literal["markdown", "pdf"]
    section: str
    page: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    text: str
    source_url: str
    token_count: int = Field(ge=1)

    def embedding_text(self) -> str:
        """Contextualized representation fed to dense/sparse encoders while preserving clean `text`."""
        page_part = f" | Page {self.page}" if self.page is not None else ""
        return f"{self.document_title} | {self.source_org} | {self.section}{page_part}\n{self.text}"


class StructuredChunker:
    """Structure-preserving chunker for Markdown hierarchies and multi-page regulatory PDFs."""

    def __init__(self, *, max_chars: int = 850, overlap_chars: int = 140) -> None:
        if overlap_chars >= max_chars:
            raise ValueError("overlap_chars must be strictly smaller than max_chars.")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def _split_paragraphs(self, paragraphs: list[str]) -> list[str]:
        """Group paragraphs into coherent chunks respecting max_chars with clean sentence overlap."""
        cleaned = [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]
        if not cleaned:
            return []

        chunks: list[str] = []
        current = ""
        for para in cleaned:
            if not current:
                current = para
            elif len(current) + 2 + len(para) <= self.max_chars:
                current = f"{current}\n\n{para}"
            else:
                chunks.append(current)
                overlap = current[-self.overlap_chars :].strip() if self.overlap_chars > 0 else ""
                # Trim overlap cleanly to word boundary
                if overlap and " " in overlap:
                    overlap = overlap[overlap.find(" ") + 1 :]
                current = f"{overlap}\n\n{para}".strip() if overlap else para

            # Handle single very long paragraph via sentence splitting
            while len(current) > self.max_chars * 1.25:
                split_at = current.rfind(". ", 0, self.max_chars)
                if split_at == -1:
                    split_at = current.rfind(" ", 0, self.max_chars)
                if split_at == -1:
                    split_at = self.max_chars
                else:
                    split_at += 1
                chunks.append(current[:split_at].strip())
                remainder = current[max(0, split_at - self.overlap_chars) :].strip()
                current = remainder

        if current.strip():
            chunks.append(current.strip())
        return chunks

    def chunk_markdown(self, meta: CorpusDocumentMeta, content: str) -> list[DocumentChunk]:
        """Split Markdown by heading hierarchy (# -> ## -> ###) preserving section breadcrumbs."""
        h1 = meta.title
        h2 = ""
        h3 = ""
        section_blocks: list[tuple[str, list[str]]] = []
        current_lines: list[str] = []

        def _flush() -> None:
            if not current_lines:
                return
            joined = "\n".join(current_lines).strip()
            if not joined:
                current_lines.clear()
                return
            breadcrumb_parts = [p for p in (h2, h3) if p]
            section_name = " > ".join(breadcrumb_parts) if breadcrumb_parts else h1
            paragraphs = [p.strip() for p in joined.split("\n\n") if p.strip()]
            section_blocks.append((section_name, paragraphs))
            current_lines.clear()

        for raw_line in content.splitlines():
            line = raw_line.strip()
            match = _MD_HEADING_RE.match(line)
            if match:
                _flush()
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                if level == 1:
                    h1 = heading_text
                    h2 = ""
                    h3 = ""
                elif level == 2:
                    h2 = heading_text
                    h3 = ""
                else:
                    h3 = heading_text
            else:
                current_lines.append(raw_line)
        _flush()

        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        for sec_idx, (section_name, paragraphs) in enumerate(section_blocks, start=1):
            for text_piece in self._split_paragraphs(paragraphs):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{meta.doc_id}::s{sec_idx}::c{chunk_idx}",
                        doc_id=meta.doc_id,
                        document_title=meta.title,
                        source_org=meta.source_org,
                        source_type="markdown",
                        section=section_name,
                        page=None,
                        chunk_index=chunk_idx,
                        text=text_piece,
                        source_url=meta.source_url,
                        token_count=max(1, estimate_tokens(text_piece)),
                    )
                )
                chunk_idx += 1
        return chunks

    def chunk_pdf(self, meta: CorpusDocumentMeta, pdf_path: Path) -> list[DocumentChunk]:
        """Extract and chunk a multi-page PDF preserving exact 1-indexed page numbers and sections."""
        reader = PdfReader(str(pdf_path))
        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        active_section = meta.title

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            # Drop repeated header line (first line if short) and footer "Page N"
            filtered: list[str] = []
            for idx, ln in enumerate(lines):
                if _PAGE_FOOTER_RE.match(ln):
                    continue
                if idx == 0 and len(ln) < 95 and ("-" in ln or "Regulation" in ln or "Guia" in ln):
                    continue
                filtered.append(ln)

            section_paragraphs: list[tuple[str, list[str]]] = []
            buf: list[str] = []

            def _flush_page_section(
                target: list[tuple[str, list[str]]],
                sec: str,
                lines_buf: list[str],
            ) -> None:
                if not lines_buf:
                    return
                merged = " ".join(lines_buf).strip()
                if merged:
                    target.append((sec, [merged]))
                lines_buf.clear()

            for ln in filtered:
                if _PDF_SECTION_RE.match(ln) and len(ln) <= 110:
                    _flush_page_section(section_paragraphs, active_section, buf)
                    active_section = ln
                else:
                    buf.append(ln)
            _flush_page_section(section_paragraphs, active_section, buf)

            for sec_name, paragraphs in section_paragraphs:
                for text_piece in self._split_paragraphs(paragraphs):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{meta.doc_id}::p{page_num}::c{chunk_idx}",
                            doc_id=meta.doc_id,
                            document_title=meta.title,
                            source_org=meta.source_org,
                            source_type="pdf",
                            section=sec_name,
                            page=page_num,
                            chunk_index=chunk_idx,
                            text=text_piece,
                            source_url=meta.source_url,
                            token_count=max(1, estimate_tokens(text_piece)),
                        )
                    )
                    chunk_idx += 1
        return chunks

    def load_and_chunk_corpus(
        self, corpus_dir: Path | str
    ) -> tuple[list[CorpusDocumentMeta], list[DocumentChunk]]:
        """Load manifest.json and chunk all Markdown and PDF documents deterministically."""
        base_dir = Path(corpus_dir)
        manifest_path = base_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Corpus manifest not found at '{manifest_path}'.")

        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        metas = [CorpusDocumentMeta.model_validate(item) for item in raw["documents"]]
        all_chunks: list[DocumentChunk] = []

        for meta in metas:
            doc_path = base_dir / meta.filename
            if not doc_path.exists():
                raise FileNotFoundError(f"Corpus document '{doc_path}' referenced in manifest is missing.")
            if meta.source_type == "markdown":
                content = doc_path.read_text(encoding="utf-8")
                all_chunks.extend(self.chunk_markdown(meta, content))
            else:
                all_chunks.extend(self.chunk_pdf(meta, doc_path))

        return metas, all_chunks
