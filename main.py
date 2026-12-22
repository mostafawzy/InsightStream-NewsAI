import os

import streamlit as st
from dotenv import load_dotenv

from services.config import get_config
from services.embeddings import get_embeddings
from services.ingestion import IngestionError, build_vectorstore
from services.qa import answer_question
from services.validation import ValidationError
from ui.components import (
    question_input,
    render_answer,
    render_header,
    sidebar_inputs,
)
from ui.layout import setup_page

load_dotenv()

CONFIG = get_config()


@st.cache_resource(show_spinner=False)
def _load_embeddings(model_name: str):
    return get_embeddings(model_name)


def main():
    setup_page()
    render_header()

    urls, process_clicked, status = sidebar_inputs()

    if process_clicked:
        try:
            with status:
                with st.spinner("Fetching, chunking, and indexing articles..."):
                    embeddings = _load_embeddings(CONFIG.embedding_model)
                    stats = build_vectorstore(urls, embeddings, CONFIG.index_dir)
            status.success(
                f"Indexed {stats['article_count']} article(s) "
                f"into {stats['chunk_count']} chunks."
            )
        except (ValidationError, IngestionError) as exc:
            status.error(str(exc))
        except Exception as exc:
            status.error(f"Unexpected error while processing articles: {exc}")

    query, params = question_input()

    if query:
        if not os.path.exists(CONFIG.index_dir):
            st.warning("Please analyze at least one article URL in the sidebar first.")
        else:
            try:
                with st.spinner("Generating answer..."):
                    embeddings = _load_embeddings(CONFIG.embedding_model)
                    result = answer_question(
                        query, embeddings, CONFIG.index_dir, **params
                    )
                render_answer(result)
            except (ValidationError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Failed to generate answer: {exc}")


if __name__ == "__main__":
    main()
