from pypdf import PdfReader

# 1. Lire le PDF
pdf_path = "data/docs/Politique_rh.pdf"
reader = PdfReader(pdf_path)

# 2. Extraire le texte de toutes les pages
full_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        full_text += text + "\n"

# 3. Définir les paramètres du découpage
chunk_size = 500
chunk_overlap = 100

# 4. Découper le texte
chunks = []

start = 0

while start < len(full_text):
    end = start + chunk_size

    chunk = full_text[start:end]
    chunks.append(chunk)

    start += chunk_size - chunk_overlap

# 5. Afficher les résultats
print("Nombre total de caractères :", len(full_text))
print("Nombre total de chunks :", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- CHUNK {i} ---")
    print(chunk)