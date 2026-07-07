# Modèle d'embedding utilisé en démonstration : multilingue, léger
EMBEDDING_MODEL_NAME = "distiluse-base-multilingual-cased-v2"

# Modèle de génération (LLM) via Groq
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# Chemin de persistance de la base vectorielle ChromaDB
CHROMA_DB_PATH = "./chroma_db"

# Nom de la collection ChromaDB
COLLECTION_NAME = "faits_absurdes"

# Nombre de chunks récupérés par défaut lors d'une recherche
DEFAULT_TOP_K = 3