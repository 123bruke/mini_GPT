"""PDF extractor: text from PDF payloads."""

from __future__ import annotations

from typing import Any, Iterator

from ..format_detector import FormatDetector

from data_engine.readers.extractors._base import BaseExtractor, ExtractionRecord


class PdfExtractor(BaseExtractor):
    """Extracts text from a PDF payload."""

    @property
    def name(self) -> str:
        return "pdf"

    def supports(self, payload: bytes, filename: str = "", content_type: str = "") -> bool:
        return FormatDetector.detect(payload, filename, content_type) == "pdf"

    def extract(
        self,
        payload: bytes,
        filename: str = "",
        content_type: str = "",
        source_metadata: dict[str, Any] | None = None,
    ) -> Iterator[ExtractionRecord]:
        try:
            from io import BytesIO
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF extraction needs pypdf; install it with: pip install pypdf") from exc

        meta = dict(source_metadata or {})
        meta["extraction_method"] = "pdf"
        reader = PdfReader(BytesIO(payload))

        meta["page_count"] = len(reader.pages)
        parts: list[str] = []
        record_id = filename or "pdf-unknown"
        for page in reader.pages:
            raw = page.extract_text() or ""
            chunk = raw.strip()
            if chunk:
                parts.append(chunk)
        text = "\n\n".join(parts)
        if not text.strip():
            return

        # pypdf's extract_text can return an empty string when the page's
        # /Contents is stored as a ByteStringObject but not rendered as a
        # normal text stream. Fall back to the raw decoder string in that
        # case.
        if not text.strip():
            from pypdf.generic import ByteStringObject
            for page in reader.pages:
                try:
                    stream_obj = page.get_object()
                except Exception:
                    stream_obj = None
                if not stream_obj:
                    continue
                contents = stream_obj.get("/Contents")
                if not isinstance(contents, ByteStringObject):
                    continue
                candidate = contents.get_object()
                if isinstance(candidate, bytes):
                    candidate_text = candidate.decode("utf-8", errors="replace").strip()
                    if candidate_text:
                        text = candidate_text
                        parts.append(candidate_text)
                        break
                elif isinstance(candidate, str) and candidate.strip():
                    text = candidate.strip()
                    parts.append(candidate)
                    break

        if not text.strip():
            return

        # If a ByteStringObject was stored as the raw decoded string, use
        # that directly.
        if not text.strip():
            from pypdf.generic import ByteStringObject
            for page in reader.pages:
                try:
                    stream_obj = page.get_object()
                except Exception:
                    stream_obj = None
                if not stream_obj:
                    continue
                contents = stream_obj.get("/Contents")
                if isinstance(contents, ByteStringObject):
                    candidate = contents.get_object()
                    candidate_text = candidate.decode("utf-8", errors="replace").strip() if isinstance(candidate, bytes) else (candidate.strip() if isinstance(candidate, str) else "")
                    if candidate_text:
                        text = candidate_text
                        parts.append(candidate_text)
                        break

        if not text.strip():
            return

        # Fall back to metadata text if page extraction yielded nothing.
        if not parts and reader.metadata:
            meta_text = reader.metadata.get("/Title") or reader.metadata.get("/Author") or ""
            if meta_text and isinstance(meta_text, str) and meta_text.strip():
                text = meta_text.strip()
                parts.append(text)

        if not text.strip():
            return

        # Fall back to raw content stream text if still empty.
        if not text.strip():
            from pypdf.generic import ByteStringObject
            for page in reader.pages:
                try:
                    stream_obj = page.get_object()
                except Exception:
                    stream_obj = None
                if not stream_obj:
                    continue
                contents = stream_obj.get("/Contents") if stream_obj else None
                if not isinstance(contents, ByteStringObject):
                    continue
                candidate = contents.get_object()
                candidate_text = candidate.decode("utf-8", errors="replace").strip() if isinstance(candidate, bytes) else (str(candidate) if candidate is not None else "")
                if not candidate_text:
                    continue
                text = candidate_text
                parts.append(candidate_text)
                break

        if not text.strip():
            return
        yield ExtractionRecord(
            text=text,
            title=reader.metadata.get("/Title") if reader.metadata else None,
            extraction_method="pdf",
            metadata={
                **meta,
                "page_count": len(reader.pages),
            },
            original_record_id=record_id,
        )
