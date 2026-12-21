import os
import chromadb
from dotenv import load_dotenv
from mistralai.client import Mistral

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    raise ValueError("Clé API Mistral introuvable !")

client = Mistral(api_key=api_key)

# ==========================================
# 2. CONNEXION À CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_collection(
    name="hr_documents"
)

# ==========================================
# 3. QUESTION UTILISATEUR
# ==========================================

question = input("\nPose ta question sur le document RH : ")

# ==========================================
# 4. TRANSFORMATION DE LA QUESTION
# ==========================================

embedding_response = client.embeddings.create(
    model="mistral-embed",
    inputs=[question]
)

question_embedding = embedding_response.data[0].embedding

# ==========================================
# 5. RECHERCHE SÉMANTIQUE
# ==========================================

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# ==========================================
# 6. CONSTRUCTION DU CONTEXTE
# ==========================================

context = ""

for i, document in enumerate(results["documents"][0]):

    source = results["metadatas"][0][i]["source"]

    context += f"""
Source : {source}
Passage : {document}
"""

# ==========================================
# 7. GÉNÉRATION DE LA RÉPONSE
# ==========================================

response = client.chat.complete(
    model="mistral-small-latest",
    messages=[
        {
            "role": "system",
            "content": """
Tu es un assistant intelligent spécialisé
dans les ressources humaines.

Tu dois répondre uniquement à partir du contexte
fourni dans la conversation.

Règles obligatoires :
- N'invente aucune information.
- N'utilise pas tes connaissances externes.
- Si le contexte ne contient pas la réponse,
  indique clairement que l'information n'est pas précisée.
- Réponds en français.
- Sois clair, professionnel et concis.
"""
        },
        {
            "role": "user",
            "content": f"""
Voici les informations extraites du document :

{context}

Question de l'utilisateur :
{question}

Réponds à la question en utilisant uniquement
les informations du contexte.
"""
        }
    ]
)

# ==========================================
# 8. AFFICHAGE DU RÉSULTAT
# ==========================================

print("\n================================")
print("       AI BUSINESS ASSISTANT")
print("================================")

print("\nQuestion :", question)

print("\nRéponse :")
print(response.choices[0].message.content)

print("\nSource : Politique_rh.pdf")