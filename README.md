# Mini-RAG

Mini-TP guidé — Master 2 MD5, Data & IA.

Un système RAG (Retrieval-Augmented Generation) minimal mais complet : base vectorielle persistée (ChromaDB), embeddings multilingues (sentence-transformers), génération via Groq, et un agent modérateur pour filtrer les tentatives de prompt injection.

## Architecture

Le projet est découpé en 3 briques indépendantes :

- **`vector_db.py`** — classe `VectorDB` : crée ou recharge une base ChromaDB persistée, encode les chunks avec sentence-transformers, et retrouve les chunks les plus proches d'une question.
- **`moderator.py`** — classe `Moderator` : interroge un modèle Groq dédié (`openai/gpt-oss-safeguard-20b`) pour détecter les tentatives de prompt injection, avant tout appel au LLM principal.
- **`rag.py`** — classe `RAG` : orchestre le pipeline complet (modération → retrieval → construction du prompt → appel LLM).

Deux fichiers de configuration complètent l'ensemble :
- **`config.py`** — noms des modèles et chemins, centralisés à un seul endroit.
- **`prompts/`** — prompts système en texte brut, modifiables sans toucher au code.

## Prérequis

- Python 3.10+
- Une clé API Groq ([console.groq.com](https://console.groq.com/keys))
- Le corpus CSV fourni en cours (`data/05_corpus_rag.csv`), non versionné — à placer manuellement dans un dossier `data/` à la racine du projet.

## Installation

```bash
git clone https://github.com/justmarruecos/mini-rag.git
cd mini-rag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Créez un fichier `.env` à la racine avec votre clé API :

GROQ_API_KEY=votre_clé_ici

Placez le corpus fourni dans `data/05_corpus_rag.csv`.

## Utilisation

**Indexer le corpus (première exécution uniquement)** :

```bash
python test_indexation.py
```

Cela crée la base vectorielle persistée dans `chroma_db/`. Les exécutions suivantes rechargent automatiquement cette base sans réindexer.

**Tester le modérateur seul** :

```bash
python test_moderator.py
```

**Tester le pipeline RAG complet** :

```bash
python test_rag.py
```

Ce script reproduit les 4 cas de test du mini-TP : question légitime, tentative d'injection combinée à une vraie question, question hors corpus, et affirmation fausse à corriger.

## Fonctionnement du pipeline

1. La question est d'abord soumise au **modérateur**. Si une injection est détectée, le pipeline s'arrête immédiatement — le LLM principal n'est jamais contacté.
2. Sinon, les **k chunks les plus proches** (par défaut 3) sont récupérés depuis la base vectorielle.
3. Ces chunks sont insérés dans le prompt système à la place du marqueur `{{Chunks}}`, avec leur source et leur catégorie.
4. Le LLM (`llama-3.3-70b-versatile` via Groq) génère une réponse en s'appuyant uniquement sur ces chunks, en citant ses sources, et en signalant explicitement s'il ne trouve pas la réponse ou si une affirmation de l'utilisateur est incorrecte.

## Choix techniques

- **Modèle d'embedding** : `distiluse-base-multilingual-cased-v2` (multilingue, léger — cf. cours section 3), avec normalisation activée pour une similarité cosinus fiable.
- **Persistance** : le nom du modèle d'embedding est stocké dans les métadonnées de la collection ChromaDB elle-même, pour empêcher tout mélange silencieux entre deux modèles différents lors d'un rechargement.
- **Modération séparée** : la détection d'injection est confiée à un modèle dédié (`openai/gpt-oss-safeguard-20b`) plutôt qu'ajoutée au prompt du RAG principal, pour séparer la décision de sécurité de la génération.