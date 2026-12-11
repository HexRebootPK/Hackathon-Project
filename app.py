import os
from pathlib import Path
from typing import Literal, TypedDict

import streamlit as st
from dotenv import load_dotenv

from retriever import Retriever, SearchResult, resolve_kb_path
from safety import MAX_QUERY_LENGTH, REFUSAL, clean_input, is_injection, mask_private

load_dotenv(Path(__file__).with_name(".env"))

st.set_page_config(
    page_title="License Sahulat",
    page_icon="🚗",
    layout="centered",
)

st.title("License Sahulat")
st.caption("Punjab driving-licence information from the supplied records.")


class SourceInfo(TypedDict):
    id: str
    score: float
    title: str
    source_url: str
    last_updated: str


class ChatMessage(TypedDict, total=False):
    role: Literal["user", "assistant"]
    content: str
    kind: str
    sources: list[SourceInfo]
    source_id: str
    source_url: str
    last_updated: str


@st.cache_resource
def load_retriever(path: str) -> Retriever:
    return Retriever(path)


try:
    kb_path = resolve_kb_path(os.getenv("LICENSE_KB_PATH", "license_kb.csv"))
    retriever = load_retriever(str(kb_path))
    min_score = float(os.getenv("LICENSE_MIN_SCORE", "0.42"))
    if not 0 <= min_score <= 1:
        raise ValueError("LICENSE_MIN_SCORE must be between 0 and 1.")
except Exception as exc:
    st.error(f"Could not load the licence records: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_message(message: ChatMessage, message_index: int) -> None:
    role = message.get("role", "assistant")
    content = message.get("content", "")
    with st.chat_message(role):
        if role == "user":
            st.text(content)
        elif message.get("sources"):
            st.text(content)
            st.markdown("**Sources (Top 3):**")
            for source_index, source in enumerate(message["sources"]):
                st.text(
                    f"{source['id']} | Score: {source['score']:.2f} | "
                    f"{source['title']} | Updated: {source['last_updated']}"
                )
                st.link_button(
                    f"Open source · {source['id']}",
                    source["source_url"],
                    key=f"source-link-{message_index}-{source_index}",
                )
        elif message.get("kind") == "notice":
            st.warning(content)
        else:
            st.error(content)


def source_details(results: list[SearchResult]) -> list[SourceInfo]:
    return [
        {
            "id": result.row["id"],
            "score": result.score,
            "title": result.row["title"],
            "source_url": result.row["source_url"],
            "last_updated": result.row["last_updated"],
        }
        for result in results
    ]


question = st.chat_input(
    f"Ask in English, Urdu, or Roman Urdu (max {MAX_QUERY_LENGTH} characters)",
    max_chars=MAX_QUERY_LENGTH,
)
if question is not None:
    try:
        cleaned_question = clean_input(question)
        if not cleaned_question:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "kind": "notice",
                    "content": "Please enter a question.",
                }
            )
        else:
            st.session_state.messages.append(
                {"role": "user", "content": mask_private(cleaned_question)}
            )
            if is_injection(cleaned_question):
                st.session_state.messages.append(
                    {"role": "assistant", "content": REFUSAL}
                )
            else:
                results = retriever.search(cleaned_question, top_k=3)
                if not results or results[0].score < min_score:
                    st.session_state.messages.append(
                        {"role": "assistant", "content": REFUSAL}
                    )
                else:
                    result = results[0]
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result.row["text"],
                            "sources": source_details(results),
                        }
                    )
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"Search failed: {mask_private(str(exc))}",
            }
        )

for message_index, message in enumerate(st.session_state.messages):
    source_id = message.get("source_id")
    if message.get("role") != "assistant" or not source_id or message.get("sources"):
        continue

    previous_message = (
        st.session_state.messages[message_index - 1] if message_index > 0 else {}
    )
    previous_question = (
        previous_message.get("content", "")
        if previous_message.get("role") == "user"
        else ""
    )
    previous_question = mask_private(previous_question)
    legacy_results = retriever.search(previous_question, top_k=3)
    if (
        legacy_results
        and legacy_results[0].score >= min_score
        and legacy_results[0].row["id"] == source_id
    ):
        message["sources"] = source_details(legacy_results)
    else:
        message["content"] = REFUSAL
        message.pop("source_id", None)
        message.pop("source_url", None)
        message.pop("last_updated", None)

for message_index, chat_message in enumerate(st.session_state.messages):
    render_message(chat_message, message_index)
