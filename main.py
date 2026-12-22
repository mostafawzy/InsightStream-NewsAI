import os

import streamlit as st
from dotenv import load_dotenv

from services.agent import run_agentic_qa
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


def _init_session_state():
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("index_stats", None)


def main():
    setup_page()
    _init_session_state()
    render_header()

    urls, process_clicked, status = sidebar_inputs()

    if process_clicked:
        try:
            with status:
                with st.spinner("Fetching, chunking, and indexing articles..."):
                    embeddings = _load_embeddings(CONFIG.embedding_model)
                    stats = build_vectorstore(urls, embeddings, CONFIG.index_dir)
            st.session_state["index_stats"] = stats
            st.session_state["history"] = []
            status.success(
                f"Indexed {stats['article_count']} article(s) "
                f"into {stats['chunk_count']} chunks."
            )
        except (ValidationError, IngestionError) as exc:
            status.error(str(exc))
        except Exception as exc:
            status.error(f"Unexpected error while processing articles: {exc}")

    if st.session_state.get("index_stats"):
        stats = st.session_state["index_stats"]
        st.sidebar.caption(
            f"Active index: {stats['article_count']} article(s), "
            f"{stats['chunk_count']} chunks"
        )

    if st.session_state["history"] and st.sidebar.button("Clear Conversation"):
        st.session_state["history"] = []
        st.rerun()

    query, params = question_input()

    if query:
        if not os.path.exists(CONFIG.index_dir):
            st.warning("Please analyze at least one article URL in the sidebar first.")
        else:
            try:
                use_agent = bool(params.pop("agentic", True))
                max_retries = int(params.pop("max_retries", 1))
                spinner_label = (
                    "Running LangGraph agentic research workflow..."
                    if use_agent
                    else "Retrieving evidence and generating answer..."
                )
                with st.spinner(spinner_label):
                    embeddings = _load_embeddings(CONFIG.embedding_model)
                    if use_agent:
                        result = run_agentic_qa(
                            question=query,
                            embeddings=embeddings,
                            index_path=CONFIG.index_dir,
                            chat_history=st.session_state["history"],
                            max_retries=max_retries,
                            **params,
                        )
                    else:
                        result = answer_question(
                            question=query,
                            embeddings=embeddings,
                            index_path=CONFIG.index_dir,
                            chat_history=st.session_state["history"],
                            **params,
                        )
                st.session_state["history"].append(
                    {"question": query, "answer": result["answer"]}
                )
                render_answer(result, question=query)
            except (ValidationError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Failed to generate answer: {exc}")

    if len(st.session_state["history"]) > 1:
        with st.expander(f"Previous turns ({len(st.session_state['history']) - 1})"):
            for turn in reversed(st.session_state["history"][:-1]):
                st.markdown(f"**Q:** {turn['question']}")
                st.markdown(f"**A:** {turn['answer']}")
                st.divider()


if __name__ == "__main__":
    main()
