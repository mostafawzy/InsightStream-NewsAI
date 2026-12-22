from functools import lru_cache
import hashlib
import os
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer

from services.config import get_config
from services.retrieval import ChunkRecord, save_chunks
from services.validation import validate_urls


class IngestionError(RuntimeError):
    """Raised when articles cannot be loaded or indexed."""


@lru_cache(maxsize=2)
def _get_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)


def _chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source}:{index}:{text[:120]}".encode("utf-8")).hexdigest()
    return digest[:12]


def build_vectorstore(
    urls: list[str],
    embeddings,
    save_path: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> dict:
    """
    Validate URLs, load articles, split into token-safe chunks, and save a FAISS index.

    Returns basic ingestion statistics (article count, chunk count, sources).
    """
    cfg = get_config()
    valid_urls = validate_urls(urls, max_urls=cfg.max_urls)
    resolved_chunk_size = chunk_size if chunk_size is not None else cfg.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap

    try:
        loader = UnstructuredURLLoader(urls=valid_urls)
        documents = loader.load()
    except Exception as exc:
        raise IngestionError(f"Failed to fetch article content: {exc}") from exc

    non_empty_docs = [
        doc for doc in documents if getattr(doc, "page_content", "").strip()
    ]
    if not non_empty_docs:
        raise IngestionError(
            "No readable text was extracted from the provided URLs. "
            "The site may be paywalled, JS-rendered, or blocking automated requests."
        )

    tokenizer = _get_tokenizer(cfg.embedding_model)
    splitter = RecursiveCharacterTextSplitter.from_hf_tokenizer(
        tokenizer=tokenizer,
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", ". ", ", ", " "],
    )

    chunks = splitter.split_documents(non_empty_docs)
    if not chunks:
        raise IngestionError("Articles loaded, but produced zero indexable chunks.")

    for idx, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        chunk.metadata["source"] = source
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = _chunk_id(source, idx, chunk.page_content)
        chunk.metadata["word_count"] = len(chunk.page_content.split())

    os.makedirs(save_path, exist_ok=True)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(save_path)

    chunk_records = [
        ChunkRecord(
            chunk_id=str(c.metadata["chunk_id"]),
            text=c.page_content,
            source=str(c.metadata["source"]),
            chunk_index=int(c.metadata["chunk_index"]),
            word_count=int(c.metadata["word_count"]),
        )
        for c in chunks
    ]
    save_chunks(chunk_records, save_path)

    unique_sources = sorted({str(c.metadata.get("source", "")) for c in chunks if c.metadata.get("source")})
    return {
        "article_count": len(unique_sources),
        "chunk_count": len(chunks),
        "sources": unique_sources,
    }
