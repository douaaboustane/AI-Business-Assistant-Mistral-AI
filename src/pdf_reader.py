from pypdf import PdfReader

# Chemin du document PDF
pdf_path = "data/docs/Politique_rh.pdf"

# Ouvrir le PDF
reader = PdfReader(pdf_path)

# Récupérer le nombre de pages
print("Nombre de pages :", len(reader.pages))

# Extraire le texte
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    print(f"\n--- Page {page_number} ---")
    print(text)