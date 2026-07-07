import csv
from sentence_transformers import SentenceTransformer
import chromadb

from config import EMBEDDING_MODEL_NAME, CHROMA_DB_PATH, COLLECTION_NAME, CORPUS_CSV_PATH


def charger_chunks_depuis_csv(chemin_csv):
    """
    Lit le CSV fourni (id, text, source, categorie) et renvoie une liste
    de dictionnaires prêts à être encodés et insérés dans ChromaDB.
    """
    chunks = []
    with open(chemin_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            chunks.append({
                "id": row["id"],
                "text": row["text"],
                "source": row["source"],
                "categorie": row["categorie"],
            })
    return chunks


class VectorDB:
    """
    Encapsule la base vectorielle ChromaDB persistée.

    Comportement du constructeur (cf. mini-TP section 3) :
    - Si une collection existe déjà sur disque -> on la recharge (aucun ré-encodage).
    - Sinon, si des chunks sont fournis -> on crée la collection et on les encode.
    - Sinon -> on refuse de démarrer avec une erreur explicite.
    """

    def __init__(self, chunks=None):
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

        try:
            self.collection = self.client.get_collection(name=COLLECTION_NAME)
            base_existe = True
        except Exception:
            self.collection = None
            base_existe = False

        if base_existe:
            self._recharger_base_existante()
        elif chunks:
            self._creer_nouvelle_base(chunks)
        else:
            raise ValueError(
                "Aucune base vectorielle trouvée sur disque, et aucun chunk "
                "n'a été fourni pour en créer une nouvelle. "
                "Fournissez des chunks à VectorDB(chunks=...) pour indexer un corpus."
            )

    def _encoder(self, textes, avec_barre_progression=False):
        """
        Point d'entrée UNIQUE pour tout encodage (indexation ET recherche).
        Garantit que les mêmes paramètres (normalisation, modèle) sont
        toujours utilisés, qu'on encode 200 chunks ou une seule question.
        """
        return self.embedding_model.encode(
            textes,
            batch_size=32,
            normalize_embeddings=True,  # cf. cours section 3 : cohérence obligatoire indexation/recherche
            show_progress_bar=avec_barre_progression,
        )

    def _recharger_base_existante(self):
        """Recharge le modèle d'embedding utilisé à l'indexation (lu dans les métadonnées)."""
        nom_modele_stocke = self.collection.metadata["embedding_model"]
        print(f"[VectorDB] Base existante rechargée. Modèle d'embedding : {nom_modele_stocke}")
        self.embedding_model = SentenceTransformer(nom_modele_stocke)

    def _creer_nouvelle_base(self, chunks):
        """Crée la collection, encode les chunks, et stocke le nom du modèle en métadonnée."""
        print(f"[VectorDB] Aucune base existante : création avec le modèle {EMBEDDING_MODEL_NAME}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        self.collection = self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"embedding_model": EMBEDDING_MODEL_NAME},
        )

        textes = [chunk["text"] for chunk in chunks]

        print(f"[VectorDB] Encodage de {len(textes)} chunks...")
        vecteurs = self._encoder(textes, avec_barre_progression=True)

        self.collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=textes,
            embeddings=vecteurs.tolist(),
            metadatas=[
                {"source": chunk["source"], "categorie": chunk["categorie"]}
                for chunk in chunks
            ],
        )
        print(f"[VectorDB] {len(textes)} chunks insérés et persistés dans {CHROMA_DB_PATH}")

    def retrieve(self, question, n=3):
        """
        Encode la question avec le MÊME modèle et les MÊMES paramètres
        que ceux utilisés à l'indexation (via _encoder), puis renvoie
        les n chunks les plus proches avec leurs métadonnées.
        """
        vecteur_question = self._encoder([question])
        resultats = self.collection.query(
            query_embeddings=vecteur_question.tolist(),
            n_results=n,
        )
        return resultats