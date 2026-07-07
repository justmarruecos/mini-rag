from vector_db import VectorDB, charger_chunks_depuis_csv
from config import CORPUS_CSV_PATH

# Première exécution : aucune base n'existe encore -> on fournit les chunks
chunks = charger_chunks_depuis_csv(CORPUS_CSV_PATH)
print(f"{len(chunks)} chunks chargés depuis le CSV.")

db = VectorDB(chunks=chunks)

# Test de retrieval immédiat, comme demandé section 3.3 du mini-TP
print("\n--- Test de recherche ---")
resultats = db.retrieve("Quelle est la couleur du chat de Bob ?", n=3)
for doc, meta in zip(resultats["documents"][0], resultats["metadatas"][0]):
    print(f"- {doc}  [source: {meta['source']}, categorie: {meta['categorie']}]")