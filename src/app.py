import os
import hashlib
import base64
from pathlib import Path
from io import BytesIO

import chromadb
import streamlit as st
from dotenv import load_dotenv
from mistralai.client import Mistral
from pypdf import PdfReader


# =========================================================
# 1. CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Orchid Island | AI Business Assistant",
    page_icon="✿",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    st.error("MISTRAL_API_KEY is missing. Check your .env file.")
    st.stop()

client = Mistral(api_key=api_key)

# =========================================================
# ORCHID BACKGROUND IMAGE
# =========================================================
# Background image stored in the project's assets folder.
# The first filename matches the image currently shown in your VS Code.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"

BACKGROUND_CANDIDATES = [
    ASSETS_DIR / "Moroccan Archway with Sunlit Shadows.png",
    ASSETS_DIR / "orchid_background.png",
]

BACKGROUND_PATH = next(
    (path for path in BACKGROUND_CANDIDATES if path.exists()),
    None,
)

background_image = ""
if BACKGROUND_PATH is not None:
    background_base64 = base64.b64encode(
        BACKGROUND_PATH.read_bytes()
    ).decode("utf-8")
    background_image = f"data:image/png;base64,{background_base64}"
else:
    st.warning(
        "Background image not found. Place "
        "'Moroccan Archway with Sunlit Shadows.png' "
        "inside the assets folder."
    )


# Load the real Orchid Island SVG logo from assets.
LOGO_PATH = ASSETS_DIR / "orchid-island-logo.svg"
logo_data_uri = ""

if LOGO_PATH.exists():
    logo_base64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8")
    logo_data_uri = f"data:image/svg+xml;base64,{logo_base64}"
else:
    st.warning("Orchid logo not found: assets/orchid-island-logo.svg")


DB_PATH = PROJECT_ROOT / "data" / "chroma_db"
DB_PATH.mkdir(parents=True, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_or_create_collection(
    name="hr_documents",
    metadata={"hnsw:space": "cosine"},
)


# =========================================================
# 2. ORCHID DESIGN SYSTEM
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,400,0,0');

    :root {
        --orchid-brown: #713321;
        --orchid-dark: #482316;
        --terracotta: #A45138;
        --gold: #B69A69;
        --ivory: #F8F5EF;
        --beige: #EAE2D5;
        --ink: #292522;
        --muted: #776D65;
        --white: #FFFFFF;
        --font-body: 'DM Sans', 'Aptos', 'Segoe UI', sans-serif;
        --font-heading: 'Manrope', 'Aptos Display', 'Segoe UI', sans-serif;
    }

    html, body, [class*="st-"], input, textarea {
        font-family: var(--font-body) !important;
    }

    /* Preserve Streamlit's icon font. Overriding button's inherited font
       makes Material Symbols render their ligature names as visible text. */
    button {
        font-family: var(--font-body) !important;
    }
    .material-symbols-rounded,
    .material-symbols-outlined,
    .material-symbols-sharp,
    [class*="material-symbols"] {
        font-family: "Material Symbols Rounded" !important;
        font-weight: normal !important;
        font-style: normal !important;
        font-size: 24px !important;
        line-height: 1 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        word-wrap: normal !important;
        direction: ltr !important;
        -webkit-font-feature-settings: "liga" !important;
        font-feature-settings: "liga" !important;
    }

    .stApp {
        background-color: #F8F5EF;
        color: var(--ink);
    }

    /* Section containers: clean, restrained enterprise panels */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.88) !important;
        border: 1px solid rgba(113, 51, 33, 0.12) !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 10px rgba(41, 37, 34, 0.035) !important;
        padding: 1.05rem 1.15rem !important;
        transition: border-color .2s ease, box-shadow .2s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(164, 81, 56, 0.28) !important;
        box-shadow: 0 5px 16px rgba(41, 37, 34, 0.055) !important;
    }

    /* Keep Streamlit's native sidebar control fully interactive. */
    [data-testid="stHeader"] {
        position: relative !important;
        z-index: 1000 !important;
        background: rgba(248, 245, 239, 0.96) !important;
    }
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
        z-index: 1001 !important;
    }
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button {
        pointer-events: auto !important;
        cursor: pointer !important;
        color: #713321 !important;
        background: #FFFCF8 !important;
        border: 1px solid #DCCBB7 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 8px rgba(41, 37, 34, 0.08) !important;
    }
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover {
        background: #F8EEE5 !important;
        border-color: #A45138 !important;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #713321 0%, #482316 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.6rem;
    }
    [data-testid="stSidebar"] * {
        color: #FFF9F2;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.20);
        margin: 1.2rem 0;
    }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        min-height: 43px;
        text-align: left;
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 10px;
        background: rgba(255,255,255,.08);
        color: #FFF9F2;
        font-weight: 550;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,.16);
        border-color: rgba(255,255,255,.28);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: #FFF9F2;
        border-radius: 12px;
        padding: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] * {
        color: #482316 !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #FFFDF9;
        border: 1px dashed #B69A69;
        border-radius: 9px;
    }

    /* Brand */
    .brand-lockup {
        text-align: center;
        padding: 0.3rem 0 0.5rem;
    }
    .orchid-logo-image {
        display: block;
        width: min(190px, 82%);
        max-height: 150px;
        object-fit: contain;
        margin: 0 auto;
        /* Convert the original dark logo to ivory for the brown sidebar. */
        filter: brightness(0) invert(1);
    }
    .brand-rule {
        width: 72%;
        height: 1px;
        background: rgba(226,199,158,.45);
        margin: 1.2rem auto;
        position: relative;
    }
    .brand-rule:after {
        content: "✥";
        position: absolute;
        left: 48%;
        top: -11px;
        color: #D9B77F;
        background: #5A2B1C;
        padding: 0 7px;
    }

    /* Main header */
    .eyebrow {
        color: #A45138;
        font-size: .72rem;
        letter-spacing: .24em;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .page-title {
        font-family: var(--font-heading) !important;
        color: #542719;
        font-size: clamp(2rem, 3vw, 2.65rem);
        line-height: 1.16;
        font-weight: 800;
        letter-spacing: -0.045em;
        margin: 0;
    }
    .page-subtitle {
        color: #776D65;
        font-size: 1rem;
        margin-top: .65rem;
        max-width: 700px;
    }
    .ornament {
        color: #B69A69;
        letter-spacing: .45em;
        margin: .8rem 0 1.25rem;
    }

    /* Cards */
    .metric-card, .panel-card {
        background: rgba(255,255,255,.90);
        border: 1px solid rgba(113,51,33,.12);
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(41,37,34,.035);
    }
    .metric-card {
        position: relative;
        overflow: hidden;
        padding: 1.15rem 1.25rem;
        min-height: 108px;
    }
    .metric-card:before {
        content: "";
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 3px;
        background: #B69A69;
    }
    .metric-label {
        color: #776D65;
        font-size: .83rem;
        font-weight: 550;
    }
    .metric-value {
        color: #713321;
        font-family: var(--font-heading) !important;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.04em;
        line-height: 1.2;
        margin-top: .3rem;
    }
    .panel-card {
        padding: 1.2rem 1.25rem;
        min-height: 160px;
    }
    .panel-heading {
        font-family: var(--font-heading) !important;
        color: #542719;
        font-size: 1.08rem;
        font-weight: 750;
        letter-spacing: -0.025em;
        margin-bottom: .35rem;
    }
    .panel-description {
        color: #776D65;
        font-size: .86rem;
        margin-bottom: .9rem;
    }
    .tiny-label {
        color: #9A8064;
        font-size: .72rem;
        letter-spacing: .12em;
        text-transform: uppercase;
        font-weight: 700;
    }
    .status-pill {
        display: inline-block;
        border: 1px solid #D9E7D8;
        background: #F0F6EF;
        color: #426B45;
        border-radius: 30px;
        padding: .35rem .7rem;
        font-size: .75rem;
        font-weight: 650;
    }
    .source-card {
        background: #FBF7F0;
        border: 1px solid #E8DCCB;
        border-left: 3px solid #B69A69;
        border-radius: 8px;
        padding: .65rem .8rem;
        margin: .35rem 0;
        color: #57463A;
        font-size: .85rem;
    }

    /* Streamlit controls */
    .stButton > button {
        border-radius: 10px;
        border: 1px solid #DCCBB7;
        color: #713321;
        background: #FFFCF8;
        font-weight: 600;
        min-height: 42px;
    }
    .stButton > button:hover {
        color: #542719;
        border-color: #A45138;
        background: #F8EEE5;
    }
    .stButton > button[kind="primary"] {
        background: #A45138;
        color: white;
        border-color: #A45138;
    }
    .stButton > button[kind="primary"]:hover {
        background: #713321;
        color: white;
    }
    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.90);
        border: 1px solid rgba(113,51,33,.10);
        border-radius: 12px;
        padding: .8rem 1rem;
        box-shadow: 0 2px 8px rgba(41,37,34,.025);
    }
    [data-testid="stChatInput"] {
        border: 1px solid #DCCBB7;
        border-radius: 13px;
        background: #FFFEFC;
    }
    [data-testid="stExpander"] {
        border: 1px solid #E8DCCB;
        border-radius: 10px;
        background: #FFFEFC;
    }
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Apply the local Moroccan architectural image directly to Streamlit's app root.
# Directly embedding the data URI avoids CSS custom-property compatibility issues.
if background_image:
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] > .main {{
            background-color: #F8F5EF;
            background-image:
                linear-gradient(
                    rgba(248, 245, 239, 0.30),
                    rgba(248, 245, 239, 0.42)
                ),
                url("{background_image}");
            background-size: cover;
            background-position: center top;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{
            background: rgba(248, 245, 239, 0.72);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.warning(
        f"Background image not found. Expected one of: "
        f"{', '.join(path.name for path in BACKGROUND_CANDIDATES)} "
        f"inside {ASSETS_DIR}"
    )


# =========================================================
# 3. RAG HELPERS
# =========================================================
def split_text(text, chunk_size=500, overlap=100):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def extract_pdf(file):
    reader = PdfReader(BytesIO(file.getvalue()))
    extracted_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        for chunk in split_text(text):
            extracted_chunks.append({
                "text": chunk,
                "page": page_number,
            })

    return extracted_chunks


def delete_chunks_by_source(source_name):
    """
    Delete every ChromaDB record whose metadata source matches this filename.
    This also handles older records that do not have a file_hash field.
    """
    stored = collection.get(include=["metadatas"])
    ids_to_delete = []

    for chunk_id, metadata in zip(
        stored.get("ids", []),
        stored.get("metadatas", []) or [],
    ):
        if metadata and metadata.get("source") == source_name:
            ids_to_delete.append(chunk_id)

    if ids_to_delete:
        # Delete in batches to remain safe for larger PDFs.
        batch_size = 500
        for start_index in range(0, len(ids_to_delete), batch_size):
            collection.delete(
                ids=ids_to_delete[start_index:start_index + batch_size]
            )

    return len(ids_to_delete)


def index_pdf(file):
    """
    Extract, embed and index a PDF.
    A PDF with the same filename is replaced, not duplicated.
    """
    filename = file.name
    file_bytes = file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    chunks = extract_pdf(file)
    if not chunks:
        raise ValueError(
            "No readable text was extracted from this PDF. "
            "If it is scanned, OCR is required."
        )

    # Generate embeddings before deleting the previous version.
    documents = [item["text"] for item in chunks]
    response = client.embeddings.create(
        model="mistral-embed",
        inputs=documents,
    )
    embeddings = [item.embedding for item in response.data]

    # Remove all old chunks with this filename, including legacy records.
    delete_chunks_by_source(filename)

    ids = [f"{file_hash}_{index}" for index in range(len(chunks))]
    metadatas = [
        {
            "source": filename,
            "page": int(item["page"]),
            "file_hash": file_hash,
        }
        for item in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def get_document_list():
    """Build the document library from the records actually stored in ChromaDB."""
    stored = collection.get(include=["metadatas"])
    unique_documents = {}

    for chunk_id, metadata in zip(
        stored.get("ids", []),
        stored.get("metadatas", []) or [],
    ):
        if not metadata:
            continue

        source = metadata.get("source", "Unknown PDF")
        file_hash = metadata.get("file_hash")
        # Legacy records without file_hash are grouped by their filename.
        document_id = file_hash or f"legacy::{source}"

        if document_id not in unique_documents:
            unique_documents[document_id] = {
                "id": document_id,
                "name": source,
                "chunks": 0,
            }

        unique_documents[document_id]["chunks"] += 1

    return sorted(
        unique_documents.values(),
        key=lambda item: item["name"].lower(),
    )


def get_document_stats():
    documents = get_document_list()
    return len(documents), sum(item["chunks"] for item in documents)


def delete_document(document_id, source_name):
    """
    Delete all chunks by filename, not by file_hash.
    Filename-based matching covers old and new metadata formats.
    """
    deleted_count = delete_chunks_by_source(source_name)
    return deleted_count



def answer_question(question):
    count = collection.count()
    if count == 0:
        return (
            "Aucun document n'est encore indexé. Importez un PDF pour commencer.",
            [],
        )

    embedding_response = client.embeddings.create(
        model="mistral-embed",
        inputs=[question],
    )
    question_embedding = embedding_response.data[0].embedding

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(4, count),
        include=["documents", "metadatas", "distances"],
    )

    context_parts = []
    sources = []

    retrieved_documents = results.get("documents", [[]])[0] or []
    retrieved_metadatas = results.get("metadatas", [[]])[0] or []

    for document, metadata in zip(retrieved_documents, retrieved_metadatas):
        metadata = metadata or {}
        source = metadata.get("source", "Document")
        page = metadata.get("page", "?")
        context_parts.append(
            f"Document: {source}\nPage: {page}\nContent: {document}"
        )
        source_label = f"{source} — page {page}"
        if source_label not in sources:
            sources.append(source_label)

    context = "\n\n---\n\n".join(context_parts)

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are Orchid Island's internal document assistant. "
                    "Answer only from the supplied context. Do not invent facts "
                    "or use outside knowledge. If the context does not contain "
                    "the answer, clearly say that the available documents do "
                    "not specify it. Answer in the same language as the user. "
                    "Be clear, professional and concise."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
    )

    answer = response.choices[0].message.content
    return answer, sources


# =========================================================
# 4. SESSION STATE
# =========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 1
if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# =========================================================
# 5. SIDEBAR
# =========================================================
with st.sidebar:
    if logo_data_uri:
        st.markdown(
            f"""
            <div class="brand-lockup">
                <img
                    class="orchid-logo-image"
                    src="{logo_data_uri}"
                    alt="Orchid Island logo"
                />
                <div class="brand-rule"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-mark">❀</div>
                <div class="brand-name">ORCHID</div>
                <div class="brand-island">ISLAND</div>
                <div class="brand-rule"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="tiny-label">WORKSPACE</div>', unsafe_allow_html=True)

    pages = {
        "⌂  Home": "Home",
        "✧  AI Assistant": "AI Assistant",
        "▤  Documents": "Documents",
        "◷  Conversations": "Conversations",
    }

    for label, page in pages.items():
        if st.button(label, key=f"nav_{page}", use_container_width=True):
            st.session_state.active_page = page
            st.rerun()

    st.divider()
    st.markdown('<div class="tiny-label">ADD TO KNOWLEDGE BASE</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Select PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("＋  Index documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Select at least one PDF first.")
        else:
            indexed_any = False

            for uploaded_file in uploaded_files:
                try:
                    with st.spinner(f"Reading and indexing {uploaded_file.name}..."):
                        chunk_total = index_pdf(uploaded_file)

                    st.success(
                        f"{uploaded_file.name}: {chunk_total} segments indexed."
                    )
                    indexed_any = True

                except Exception as error:
                    st.error(
                        f"Could not index {uploaded_file.name}: {error}"
                    )

            if indexed_any:
                st.session_state["document_to_delete"] = None
                st.rerun()

    st.divider()
    st.markdown(
        """
        <div style="font-size:.78rem;color:#E9D7C4;line-height:1.7">
            <span style="color:#A9D6A5">●</span> Workspace ready<br>
            Powered by Mistral AI
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 6. SHARED DASHBOARD HEADER + METRICS
# =========================================================
document_count, chunk_count = get_document_stats()
documents = get_document_list()

st.markdown('<div class="eyebrow">ORCHID ISLAND · INTERNAL PLATFORM</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">AI Business Assistant</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-subtitle">Your intelligent workspace to explore and get answers from Orchid Island’s internal documents.</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="ornament">────── ✥ ──────</div>', unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">DOCUMENTS</div>'
        f'<div class="metric-value">{document_count}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">INDEXED SEGMENTS</div>'
        f'<div class="metric-value">{chunk_count:,}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">CONVERSATIONS · THIS SESSION</div>'
        f'<div class="metric-value">{st.session_state.conversation_count}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")


# =========================================================
# 7. PAGE CONTENT
# =========================================================
active_page = st.session_state.active_page

if active_page == "Home":
    left, right = st.columns([0.82, 1.55], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">Document library</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-description">'
                'Your indexed company knowledge, ready to search.'
                '</div>',
                unsafe_allow_html=True,
            )

            if documents:
                for document in documents[:6]:
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <strong>▤ &nbsp;{document["name"]}</strong><br>
                            <span style="font-size:.75rem;color:#88796B">
                                {document["chunks"]} indexed segments
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                if len(documents) > 6:
                    st.caption(f"+ {len(documents) - 6} additional documents")
            else:
                st.info("No documents indexed yet. Upload PDF files from the sidebar.")

        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">A more useful way to find knowledge</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-description">'
                "Ask a question in natural language. Orchid's assistant searches "
                "the indexed documents and provides an answer with references."
                '</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<span class="status-pill">● Grounded in company documents</span>',
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-heading">Ask the AI Assistant</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-description">'
                'Get answers from your company documents.'
                '</div>',
                unsafe_allow_html=True,
            )

            if not st.session_state.messages:
                st.markdown(
                    """
                    <div style="text-align:center;padding:2.1rem 1rem 1.2rem">
                        <div style="font-family:var(--font-heading);font-size:3rem;color:#A45138">✿</div>
                        <div style="font-family:var(--font-heading);font-weight:700;font-size:1.35rem;color:#713321;letter-spacing:-.03em">
                            Welcome. How can I help you today?
                        </div>
                        <div style="color:#776D65;font-size:.9rem;margin-top:.5rem">
                            Ask about policies, procedures, or information in your documents.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                suggestions = [
                    "What is the leave policy?",
                    "How are salaries determined?",
                    "What are the onboarding steps?",
                ]
                suggestion_cols = st.columns(3)
                for index, suggestion in enumerate(suggestions):
                    with suggestion_cols[index]:
                        if st.button(
                            suggestion,
                            key=f"suggestion_{index}",
                            use_container_width=True,
                        ):
                            st.session_state.pending_question = suggestion
                            st.session_state.active_page = "AI Assistant"
                            st.rerun()
            else:
                st.caption(
                    "Your recent conversation is available in the AI Assistant workspace."
                )
                if st.button("Continue conversation", use_container_width=True):
                    st.session_state.active_page = "AI Assistant"
                    st.rerun()

elif active_page == "AI Assistant":
    st.markdown('<div class="panel-heading">Your conversation</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-description">Answers are generated from indexed internal documents.</div>', unsafe_allow_html=True)

    action_col, _ = st.columns([1, 4])
    with action_col:
        if st.button("＋ New conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_count += 1
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Document sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f'<div class="source-card">▤ &nbsp;{source}</div>',
                            unsafe_allow_html=True,
                        )

    question = st.chat_input("Ask a question about your company documents...")
    if not question and st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the knowledge base..."):
                    answer, sources = answer_question(question)
                st.markdown(answer)
                if sources:
                    with st.expander("Document sources"):
                        for source in sources:
                            st.markdown(
                                f'<div class="source-card">▤ &nbsp;{source}</div>',
                                unsafe_allow_html=True,
                            )
            except Exception as error:
                answer = f"An error occurred while processing your question: {error}"
                sources = []
                st.error(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

elif active_page == "Documents":
    st.markdown(
        '<div class="panel-heading">Document library</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="panel-description">'
        'Manage the PDFs indexed in Orchid Island’s knowledge base.'
        '</div>',
        unsafe_allow_html=True,
    )

    documents = get_document_list()
    st.caption(
        f"Database: {DB_PATH} · ChromaDB records: {collection.count()}"
    )

    if documents:
        st.caption(
            f"{len(documents)} document(s) · "
            f"{sum(item['chunks'] for item in documents)} indexed segment(s)"
        )

        for document in documents:
            name_col, count_col, action_col = st.columns([3.2, 1.1, 1.0])

            with name_col:
                st.markdown(
                    f"""
                    <div class="source-card">
                        <strong>▤ &nbsp;{document["name"]}</strong><br>
                        <span style="font-size:.75rem;color:#88796B">
                            Indexed and available for semantic search
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with count_col:
                st.markdown(f"**{document['chunks']}** segments")

            with action_col:
                if st.button(
                    "Delete",
                    key=f"delete_{document['id']}",
                    use_container_width=True,
                ):
                    st.session_state["document_to_delete"] = {
                        "id": document["id"],
                        "name": document["name"],
                    }

        pending = st.session_state.get("document_to_delete")
        if pending:
            st.warning(
                f'Are you sure you want to delete "{pending["name"]}"? '
                "Its indexed segments will also be removed from ChromaDB."
            )
            confirm_col, cancel_col = st.columns(2)

            with confirm_col:
                if st.button(
                    "Confirm deletion",
                    type="primary",
                    key="confirm_document_delete",
                ):
                    deleted_count = delete_document(
                        pending["id"],
                        pending["name"],
                    )
                    st.session_state["document_to_delete"] = None

                    if deleted_count:
                        st.success(
                            f'{pending["name"]} deleted. '
                            f'{deleted_count} indexed segment(s) removed.'
                        )
                    else:
                        st.warning(
                            "No matching ChromaDB records were found for this filename. "
                            "Check the database path and collection."
                        )

                    st.rerun()

            with cancel_col:
                if st.button("Cancel", key="cancel_document_delete"):
                    st.session_state["document_to_delete"] = None
                    st.rerun()
    else:
        st.info(
            "No indexed documents. Upload PDF files from the sidebar, "
            "then click 'Index documents'."
        )

elif active_page == "Conversations":
    st.markdown('<div class="panel-heading">Current session</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-description">Conversation history is currently stored for this browser session.</div>', unsafe_allow_html=True)

    if st.session_state.messages:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    else:
        st.info("No messages in this conversation yet.")
