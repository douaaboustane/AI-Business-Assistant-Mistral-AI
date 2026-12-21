# 🤖 AI Business Assistant

### Intelligent Enterprise Document Assistant Powered by Mistral AI & RAG

AI Business Assistant is an intelligent document-based chatbot that enables users to upload PDF documents, ask questions in natural language, and retrieve relevant information through semantic search and Large Language Models.

The application leverages **Retrieval-Augmented Generation (RAG)** to generate contextual answers based on uploaded enterprise documents, helping users access information faster and more efficiently.

---

## 📌 Project Overview

In many organizations, employees spend considerable time searching through internal documents such as HR policies, procedures, reports, and company guidelines.

AI Business Assistant addresses this challenge by providing a centralized conversational interface where users can interact with their documents using natural language.

Instead of manually searching through multiple PDF files, users can simply ask a question and receive a relevant answer based on the available documentation.

---

## ✨ Key Features

- **Multi-PDF Upload:** Upload and manage multiple PDF documents.
- **Automatic Text Extraction:** Extract document content using PyPDF.
- **Text Chunking:** Split documents into smaller text segments for efficient retrieval.
- **Mistral Embeddings:** Convert text chunks into numerical vector representations.
- **Vector Database:** Store and manage embeddings using ChromaDB.
- **Semantic Search:** Retrieve relevant document passages based on the meaning of user queries.
- **AI-Powered Answers:** Generate contextual responses using Mistral Small.
- **Source Tracking:** Display document names and page references used to generate answers.
- **Interactive Chatbot:** Ask questions through a Streamlit web interface.

---

## 🏗️ System Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture.

### Document Indexing Pipeline

```text
       PDF Documents
             |
             v
       Text Extraction
           (PyPDF)
             |
             v
          Chunking
             |
             v
      Mistral Embeddings
             |
             v
          ChromaDB
       Vector Storage
```

### Question Answering Pipeline

```text
      User Question
             |
             v
      Mistral Embeddings
             |
             v
       Semantic Search
             |
             v
          ChromaDB
             |
             v
     Relevant Text Chunks
             |
             v
        Mistral Small
             |
             v
     Contextual Answer
       + Document Sources
```

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| Python | Main programming language |
| Mistral AI | LLM and embedding generation |
| Mistral Small | Contextual answer generation |
| Mistral Embeddings | Text vectorization |
| ChromaDB | Vector database |
| Streamlit | Interactive web application |
| PyPDF | PDF text extraction |
| python-dotenv | Environment variable management |
| Git & GitHub | Version control |

---

## 📂 Project Structure

```text
AI-Business-Assistant/
│
├── data/
│   ├── docs/
│   └── chroma_db/
│
├── src/
│   ├── app.py
│   ├── embeddings.py
│   ├── semantic_search.py
│   ├── rag.py
│   ├── pdf_reader.py
│   └── test_mistral.py
│
├── notebooks/
├── tests/
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Business-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Mistral API key

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key
```

Make sure the `.env` file is included in `.gitignore`.

### 6. Run the application

```bash
streamlit run src/app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

---

## 🔍 How It Works

1. Users upload one or multiple PDF documents.
2. The application extracts text from each document.
3. Extracted content is divided into smaller chunks.
4. Mistral Embeddings converts each chunk into a vector.
5. ChromaDB stores the vectors along with their associated text and metadata.
6. When a user asks a question, the question is also converted into an embedding.
7. Semantic search retrieves the most relevant document chunks.
8. Mistral Small receives the retrieved context and generates an answer.
9. The application displays the answer along with its document source and page reference.

---

## 🔐 Security & Data Handling

- API credentials are stored in environment variables.
- Sensitive configuration files are excluded from version control.
- Uploaded documents and vector database files are excluded from the public repository.
- The assistant is instructed to answer using retrieved document context and to acknowledge missing information.

---

## 🚀 Future Improvements

- Support for additional document formats (DOCX, TXT, XLSX).
- OCR integration for scanned PDF documents.
- Improved semantic retrieval and ranking.
- Conversation history and session management.
- Advanced RAG evaluation and monitoring.
- Cloud deployment.
- User authentication and document access control.

---

## 👩‍💻 Author

**Douaa Boustane**

Computer Science Engineer | MIAGE | Data & Artificial Intelligence

---

*This project is developed as a practical exploration of Generative AI, Retrieval-Augmented Generation, semantic search, and enterprise document intelligence.*
