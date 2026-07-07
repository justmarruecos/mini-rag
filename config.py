# Modèle d'embedding utilisé en démonstration : multilingue, léger
EMBEDDING_MODEL_NAME = "distiluse-base-multilingual-cased-v2"

# Modèle de génération (LLM) via Groq
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# Modèle de modération dédié (famille "safeguard"), pour détecter les prompt injections
MODERATION_MODEL_NAME = "openai/gpt-oss-safeguard-20b"

# Chemin de persistance de la base vectorielle ChromaDB
CHROMA_DB_PATH = "./chroma_db"

# Chemin du corpus CSV fourni (données locales, non versionnées)
CORPUS_CSV_PATH = "./data/05_corpus_rag.csv"

# Nom de la collection ChromaDB
COLLECTION_NAME = "faits_absurdes"

# Nombre de chunks récupérés par défaut lors d'une recherche
DEFAULT_TOP_K = 3