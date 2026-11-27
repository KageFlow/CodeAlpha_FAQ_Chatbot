import csv
import re
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AskWise | FAQ Assistant", page_icon="💬", layout="centered")
st.title("💬 AskWise")
st.caption("FAQ assistant · TF-IDF + cosine similarity")

DEFAULT_FAQS = [
    (
        "What is this internship?",
        "It is a learning program with project-based work in artificial intelligence offered by CodeAlpha.",
    ),
    (
        "How many tasks should I complete?",
        "You must complete any 2 or 3 out of the 4 listed tasks. Completing only one task is considered incomplete and no certificate will be issued.",
    ),
    (
        "Where should I upload my source code?",
        "Upload your complete source code to GitHub in a repository named CodeAlpha_ProjectName.",
    ),
    (
        "How do I submit my completed task?",
        "Submit your completed task only through the submission form shared in your internship WhatsApp group.",
    ),
    (
        "What is the object detection task?",
        "Use video or webcam input, a pretrained detector such as YOLO, draw bounding boxes, and apply tracking with IDs.",
    ),
]

FAQ_PATH = Path(__file__).parent / "faqs.csv"


def simple_preprocess(text: str) -> str:
    """Clean text: lowercase, remove punctuation, collapse spaces."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def load_faqs():
    if FAQ_PATH.exists():
        with FAQ_PATH.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and {"question", "answer"}.issubset(rows[0].keys()):
            loaded = [
                (r["question"].strip(), r["answer"].strip())
                for r in rows
                if r.get("question", "").strip() and r.get("answer", "").strip()
            ]
            if loaded:
                return loaded
    return DEFAULT_FAQS


def split_into_questions(text: str) -> list[str]:
    """
    Split a message that may contain multiple questions.
    Handles quoted questions, ?, and simple separators.
    """
    # Prefer quoted segments first
    quoted = re.findall(r'"([^"]+)"', text)
    if len(quoted) >= 2:
        return [q.strip() for q in quoted if len(q.strip()) > 3]

    # Split on ? or newlines
    parts = re.split(r"[?\n]+", text)
    parts = [p.strip(" .,-") for p in parts if len(p.strip(" .,-")) > 3]
    if len(parts) >= 2:
        return parts

    return [text.strip()]


faqs = load_faqs()
questions = [q for q, _ in faqs]
answers = [a for _, a in faqs]


@st.cache_resource
def build_index(q_list):
    cleaned = [simple_preprocess(q) for q in q_list]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        min_df=1,
    )
    matrix = vectorizer.fit_transform(cleaned)
    return vectorizer, matrix


vectorizer, matrix = build_index(questions)

# Higher default threshold so weak matches are rejected
threshold = st.sidebar.slider("Answer confidence threshold", 0.15, 0.85, 0.35, 0.05)
show_top = st.sidebar.checkbox("Show top-3 candidates when match is weak", value=True)
st.sidebar.info(
    f"Knowledge base: **{len(faqs)}** FAQs loaded from `faqs.csv`.\n\n"
    "Edit the CSV and restart the app to update answers."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! Ask me about the CodeAlpha AI internship — tasks, submission, "
                "certificates, GitHub upload, LinkedIn, etc.\n\n"
                "Tip: ask **one clear question** at a time for best results."
            ),
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def find_best_match(query: str):
    cleaned = simple_preprocess(query)
    if not cleaned:
        return None, 0.0, []

    query_vec = vectorizer.transform([cleaned])
    scores = cosine_similarity(query_vec, matrix).ravel()
    ranked = scores.argsort()[::-1]

    best_idx = int(ranked[0])
    confidence = float(scores[best_idx])
    top3 = [(int(i), float(scores[i])) for i in ranked[:3]]
    return best_idx, confidence, top3


question = st.chat_input("Ask your question…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    sub_questions = split_into_questions(question)
    response_parts = []

    for sq in sub_questions:
        best_idx, confidence, top3 = find_best_match(sq)

        if best_idx is None:
            response_parts.append("I need a clearer question to search the FAQ.")
            continue

        if confidence >= threshold:
            ans = answers[best_idx]
            response_parts.append(
                f"**Q:** {sq}\n\n{ans}\n\n*Match confidence: {confidence:.0%}*"
            )
        else:
            # Low confidence — reject or show candidates
            msg = (
                f"**Q:** {sq}\n\n"
                f"I couldn't find a confident match (best score {confidence:.0%}). "
                "Try rephrasing with keywords like *upload*, *submit*, *tasks*, "
                "*certificate*, *object detection*, etc."
            )
            if show_top and top3:
                candidates = "\n".join(
                    f"- {questions[i]}  ({s:.0%})" for i, s in top3 if s > 0.05
                )
                if candidates:
                    msg += f"\n\nClosest FAQs I have:\n{candidates}"
            response_parts.append(msg)

    # Join multiple answers cleanly
    if len(response_parts) == 1:
        final_answer = response_parts[0]
    else:
        final_answer = "\n\n---\n\n".join(response_parts)

    st.session_state.messages.append({"role": "assistant", "content": final_answer})
    st.rerun()
