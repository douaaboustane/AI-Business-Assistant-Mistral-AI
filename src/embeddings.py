import chromadb
import os
from dotenv import load_dotenv
from mistralai.client import Mistral
from pypdf import PdfReader

# 1. Charger la clé API
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    raise ValueError("Clé API Mistral introuvable !")

# 2. Initialiser le client Mistral
client = Mistral(api_key=api_key)

# 3. Lire le PDF
pdf_path = "data/docs/Politique_rh.pdf"
reader = PdfReader(pdf_path)

full_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        full_text += text + "\n"

# 4. Découper le texte en chunks
chunk_size = 500
chunk_overlap = 100

chunks = []
start = 0

while start < len(full_text):
    end = start + chunk_size
    chunks.append(full_text[start:end])
    start += chunk_size - chunk_overlap

print("Nombre de chunks :", len(chunks))

# 5. Générer les embeddings avec Mistral
response = client.embeddings.create(
    model="mistral-embed",
    inputs=chunks
)

# 6. Récupérer les vecteurs
embeddings = [item.embedding for item in response.data]

# 7. Afficher les résultats
print("Nombre d'embeddings :", len(embeddings))
print("Dimension du premier embedding :", len(embeddings[0]))
print("Premières valeurs :", embeddings[0][:10])


# 8. Initialiser ChromaDB
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

# 9. Créer une collection
collection = chroma_client.get_or_create_collection(
    name="hr_documents",
    metadata={"hnsw:space": "cosine"}
)

# 10. Stocker les chunks et leurs embeddings
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=[
        {
            "source": "Politique_rh.pdf",
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]
)

print("\nStockage terminé !")
print("Nombre de chunks dans ChromaDB :", collection.count())