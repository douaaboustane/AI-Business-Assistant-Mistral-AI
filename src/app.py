import os
import hashlib
from io import BytesIO

import streamlit as st
import chromadb

from dotenv import load_dotenv
from mistralai.client import Mistral
from pypdf import PdfReader


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Business Assistant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    st.error("Mistral API key not found.")
    st.stop()

client = Mistral(api_key=api_key)


# =====================================================
# 2. CHROMADB CONNECTION
# =====================================================

chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="hr_documents",
    metadata={"hnsw:space": "cosine"}
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* GLOBAL */

.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    min-width: 280px;
    max-width: 280px;
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stSidebar"] .stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 45px;
    font-weight: 600;
    width: 100%;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stSidebar"] hr {
    border-color: #475569;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background-color: white;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #172554;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF;
    border: 1px dashed #94A3B8;
    border-radius: 10px;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: white;
}

/* BRAND */

.brand-title {
    font-size: 25px;
    font-weight: 750;
    color: white;
    margin-bottom: 5px;
}

.brand-subtitle {
    font-size: 12px;
    letter-spacing: 1px;
    color: #CBD5E1;
}

/* MAIN TITLE */

.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #172554;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 30px;
}

/* KPI CARDS */

.kpi-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.kpi-label {
    color: #64748B;
    font-size: 14px;
}

.kpi-value {
    color: #172554;
    font-size: 28px;
    font-weight: 700;
    margin-top: 10px;
}

/* SECTION TITLE */

.section-title {
    color: #172554;
    font-size: 22px;
    font-weight: 700;
    margin-top: 35px;
    margin-bottom: 15px;
}

/* CHAT */

[data-testid="stChatMessage"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border-radius: 12px;
}

/* BUTTONS */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

/* STATUS */

.status-online {
    color: #86EFAC;
    font-weight: 600;
    font-size: 13px;
}

/* SOURCE BOX */

.source-box {
    background: #EFF6FF;
    border-left: 4px solid #2563EB;
    padding: 12px;
    border-radius: 7px;
    margin-top: 8px;
    color: #1E3A8A;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. TEXT CHUNKING
# =====================================================

def split_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =====================================================
# 5. PDF EXTRACTION
# =====================================================

def extract_pdf(file):

    reader = PdfReader(BytesIO(file.getvalue()))

    all_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if not text:
            continue

        page_chunks = split_text(text)

        for chunk in page_chunks:

            all_chunks.append({
                "text": chunk,
                "page": page_number
            })

    return all_chunks


# =====================================================
# 6. DOCUMENT INDEXING
# =====================================================

def index_pdf(file):

    filename = file.name

    file_hash = hashlib.sha256(
        file.getvalue()
    ).hexdigest()

    chunks = extract_pdf(file)

    if not chunks:
        raise ValueError(
            "No readable text found in this PDF."
        )

    documents = [
        chunk["text"] for chunk in chunks
    ]

    response = client.embeddings.create(
        model="mistral-embed",
        inputs=documents
    )

    embeddings = [
        item.embedding for item in response.data
    ]

    ids = [
        f"{file_hash}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": filename,
            "page": chunk["page"],
            "file_hash": file_hash
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


# =====================================================
# 7. DOCUMENT STATISTICS
# =====================================================

def get_document_stats():

    data = collection.get(
        include=["metadatas"]
    )

    metadatas = data.get("metadatas") or []

    documents = set()

    for metadata in metadatas:

        if metadata:
            documents.add(
                metadata.get(
                    "file_hash",
                    metadata.get("source")
                )
            )

    return len(documents), collection.count()


# =====================================================
# 8. SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 1


# =====================================================
# 9. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-title">
         AI Assistant
    </div>

    <div class="brand-subtitle">
        INTELLIGENT DOCUMENT WORKSPACE
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    if st.button(
        "＋ New conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.conversation_count += 1

        st.rerun()

    st.markdown("### 📁 Document management")

    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        " Index documents",
        use_container_width=True,
        type="primary"
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            for file in uploaded_files:

                try:

                    with st.spinner(
                        f"Indexing {file.name}..."
                    ):

                        number = index_pdf(file)

                    st.success(
                        f"{file.name}: {number} chunks indexed."
                    )

                except Exception as e:

                    st.error(
                        f"Error with {file.name}: {e}"
                    )

    st.divider()

    st.markdown("### ⚙️ Workspace")

    st.caption("Powered by Mistral AI")

    st.markdown(
        '<div class="status-online">● Application ready</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 10. MAIN DASHBOARD
# =====================================================

document_count, chunk_count = get_document_stats()

st.markdown(
    '<div class="main-title">AI Business Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent workspace for enterprise documents.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 11. KPI DASHBOARD
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">📄 Documents</div>
        <div class="kpi-value">{document_count}</div>
    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🧩 Indexed chunks</div>
        <div class="kpi-value">{chunk_count}</div>
    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">💬 Conversations</div>
        <div class="kpi-value">{st.session_state.conversation_count}</div>
    </div>
    """, unsafe_allow_html=True)


with col4:

    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label"> AI Status</div>
        <div class="kpi-value"
             style="font-size:21px;color:#16A34A;">
            ● Online
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 12. CHAT SECTION
# =====================================================

st.markdown(
    '<div class="section-title">💬 Your AI Assistant</div>',
    unsafe_allow_html=True
)

if not st.session_state.messages:

    st.info(
        "Welcome! Ask a question about your uploaded documents."
    )

    st.markdown("#### Suggested questions")

    suggestions = [
        "What is the HR policy?",
        "How are salaries determined?",
        "What are the leave procedures?"
    ]

    cols = st.columns(3)

    for i, suggestion in enumerate(suggestions):

        with cols[i]:

            if st.button(
                suggestion,
                use_container_width=True
            ):

                st.session_state.pending_question = suggestion

                st.rerun()


# =====================================================
# 13. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("📚 Sources"):

                for source in message["sources"]:

                    st.write(f"📄 {source}")


# =====================================================
# 14. USER QUESTION
# =====================================================

question = st.chat_input(
    "Ask anything about your documents..."
)

if (
    not question
    and "pending_question" in st.session_state
):

    question = st.session_state.pop("pending_question")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        if collection.count() == 0:

            answer = (
                "Please upload and index a PDF document first."
            )

            sources = []

            st.warning(answer)

        else:

            try:

                with st.spinner(
                    "Searching your documents..."
                ):

                    # Question embedding

                    embedding_response = client.embeddings.create(
                        model="mistral-embed",
                        inputs=[question]
                    )

                    question_embedding = (
                        embedding_response.data[0].embedding
                    )

                    # Semantic search

                    results = collection.query(
                        query_embeddings=[question_embedding],
                        n_results=min(3, collection.count())
                    )

                    # Context construction

                    context = ""

                    sources = []

                    for i, document in enumerate(
                        results["documents"][0]
                    ):

                        metadata = results["metadatas"][0][i]

                        source_name = metadata["source"]

                        page = metadata["page"]

                        context += (
                            f"\nDocument: {source_name}\n"
                            f"Page: {page}\n"
                            f"Content: {document}\n"
                        )

                        source_label = (
                            f"{source_name} — Page {page}"
                        )

                        if source_label not in sources:

                            sources.append(source_label)

                    # Mistral Small

                    response = client.chat.complete(
                        model="mistral-small-latest",
                        messages=[
                            {
                                "role": "system",
                                "content": """
You are an intelligent enterprise document assistant.

Answer exclusively using the provided context.

Rules:
- Never invent information.
- Never use external knowledge.
- If the answer is absent, say so clearly.
- Answer in the same language as the user's question.
- Be professional, clear and concise.
"""
                            },
                            {
                                "role": "user",
                                "content": f"""
Context:
{context}

User question:
{question}
"""
                            }
                        ]
                    )

                    answer = (
                        response.choices[0].message.content
                    )

                    st.markdown(answer)

                    with st.expander("📚 Sources used"):

                        for source in sources:

                            st.write(f"📄 {source}")

            except Exception as e:

                answer = f"An error occurred: {e}"

                sources = []

                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })