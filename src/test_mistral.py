import os
from dotenv import load_dotenv
from mistralai.client import Mistral
# Charger les variables du fichier .env
load_dotenv()

# Récupérer la clé API
api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    raise ValueError("Clé API Mistral introuvable !")

# Initialiser le client Mistral
client = Mistral(api_key=api_key)

# Envoyer une question au modèle
response = client.chat.complete(
    model="mistral-small-latest",
    messages=[
        {
            "role": "user",
            "content": "Bonjour ! Présente-toi en deux phrases."
        }
    ]
)

# Afficher la réponse
print(response.choices[0].message.content)