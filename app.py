"""The demo screen: choose who you are, ask a question, and see the page behind the answer."""

import pypdfium2 as pdfium
import streamlit as st
from qdrant_client import QdrantClient

from rag.access import USERS, everyone_allowed
from rag.answer import Writer
from rag.config import Spend, load_settings, make_client
from rag.data import DATA, SOURCE, documents
from rag.embed import OpenAIEmbedder, VectorCache
from rag.index import SearchIndex
from rag.rerank import ModelReranker
from rag.service import RagService, Result

EXAMPLES = {
    "Net income in 2024": "What was net income in 2024?",
    "EU poverty risk": "What was the EU at-risk-of-poverty rate in 2022 and 2023?",
    "Refuelling safety": "What must be grounded before an aircraft is refuelled?",
    "Derivative collateral": "Was the collateral posted for derivative payables higher in 2024 "
    "than in 2023?",
}

st.set_page_config(page_title="Enterprise document search", layout="wide")


@st.cache_resource(show_spinner="Starting search")
def get_service() -> RagService:
    settings, spend = load_settings(), Spend()
    client = make_client(settings)
    embedder = OpenAIEmbedder(client, settings, VectorCache(DATA / "vectors.sqlite"), spend)
    index = SearchIndex(QdrantClient(settings.qdrant_url), "pictures", embedder)
    writer = Writer(client, settings.model, spend)
    quick = client.with_options(timeout=15, max_retries=1)
    return RagService(index, writer, ModelReranker(quick, settings.model, spend))


@st.cache_data(show_spinner=False, max_entries=50)
def page_image(document_id: str, page: int):
    document = next(d for d in documents() if d.id == document_id)
    with pdfium.PdfDocument(SOURCE / document.department / "pdfs" / document.file) as pdf:
        return pdf[page].render(scale=1.6).to_pil()


def safe(text: str) -> str:
    """Stops Streamlit showing amounts such as $5 to $9 as a maths formula."""
    return text.replace("$", "\\$")


def show(result: Result) -> None:
    left, right = st.columns([1.1, 1], gap="large")
    cited = [s for s in result.answer.sources if f"[{s.number}]" in result.answer.text]
    sources = cited or result.answer.sources
    with left:
        st.markdown(safe(result.answer.text))
        if result.answer.unproven:
            st.warning(
                "Part of this answer could not be matched to the documents. Please check it."
            )
        for source in sources:
            passage = source.passage
            st.markdown(f"**[{source.number}] {passage.title}, page {passage.page + 1}**")
            for quote in source.quotes:
                st.markdown("> " + safe(" ".join(quote.replace("|", " ").split())))
        if result.cached:
            st.caption("Answered from the cache for people with the same access.")
        else:
            steps = ", ".join(f"{name} {value:.2f} s" for name, value in result.seconds.items())
            st.caption(f"Time: {steps}")
    if sources:
        first = sources[0].passage
        with right:
            st.image(
                page_image(first.document, first.page),
                caption=f"{first.title}, page {first.page + 1}",
                width="stretch",
            )


st.title("Enterprise document search")
with st.sidebar:
    st.header("You are")
    name = st.radio(
        "Person",
        list(USERS),
        format_func=lambda key: f"{USERS[key].name}, {USERS[key].role}",
        label_visibility="collapsed",
    )
    user = USERS[name]
    allowed = everyone_allowed()
    readable = [d for d in documents() if set(allowed[d.id]) & set(user.groups)]
    with st.expander(f"Can open {len(readable)} of {len(documents())} documents"):
        for document in readable:
            st.caption(document.title[:60])

columns = st.columns(len(EXAMPLES))
pressed = [c.button(label, width="stretch") for c, label in zip(columns, EXAMPLES, strict=True)]
question = st.chat_input("Ask a question")
if any(pressed):
    question = list(EXAMPLES.values())[pressed.index(True)]
if question:
    st.session_state.question = question
if "question" in st.session_state:
    st.subheader(safe(st.session_state.question))
    try:
        with st.spinner("Searching"):
            result = get_service().ask(st.session_state.question, user)
    except Exception as error:
        st.error(f"Something went wrong ({type(error).__name__}). Is the search database running?")
    else:
        show(result)
