import os
import chromadb
from dotenv import load_dotenv
from mistralai.client import Mistral

# 1. Charger la clé API
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    raise ValueError("Clé API Mistral introuvable !")

# 2. Initialiser Mistral
client = Mistral(api_key=api_key)

# 3. Se connecter à ChromaDB
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_collection(
    name="hr_documents"
)

# 4. Définir la question utilisateur
question = "Combien de jours de vacances un salarié peut-il prendre chaque année ?"

# 5. Transformer la question en embedding
response = client.embeddings.create(
    model="mistral-embed",
    inputs=[question]
)

question_embedding = response.data[0].embedding

# 6. Rechercher les passages les plus pertinents
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# 7. Afficher les résultats
print("\nQuestion :", question)
print("\n--- Passages les plus pertinents ---")

for i, document in enumerate(results["documents"][0]):
    print(f"\nRésultat {i + 1}")
    print("Texte :", document)
    print("Distance :", results["distances"][0][i])
    print("Source :", results["metadatas"][0][i]["source"])