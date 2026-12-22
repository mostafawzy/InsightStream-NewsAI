import os

from langchain.chains import RetrievalQAWithSourcesChain
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from services.config import get_config
from services.validation import require_groq_api_key


def answer_question(
    question: str,
    embeddings,
    index_path: str,
    top_k: int = 4,
) -> dict:
    """Answer a question over the indexed articles using top_k retrieved chunks."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            "No indexed articles found. Please analyze at least one article first."
        )

    require_groq_api_key()
    cfg = get_config()
    safe_top_k = max(1, min(int(top_k), 10))

    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    llm = ChatGroq(
        temperature=0,
        model_name=cfg.llm_model,
    )

    chain = RetrievalQAWithSourcesChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": safe_top_k}),
    )

    return chain.invoke({"question": question.strip()})
