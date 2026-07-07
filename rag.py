import os
from groq import Groq
from dotenv import load_dotenv

from config import LLM_MODEL_NAME, DEFAULT_TOP_K
from vector_db import VectorDB
from moderator import Moderator

load_dotenv()


class RAG:
    """
    Orchestre le pipeline complet : modération -> retrieval -> génération.

    Ordre des opérations (cf. mini-TP section 5.2) :
    Le modérateur est TOUJOURS appelé en premier. Si une injection est détectée,
    le LLM principal n'est jamais contacté -> c'est une décision de sécurité,
    pas une simple optimisation.
    """

    def __init__(self, vector_db: VectorDB):
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self.moderator = Moderator()
        self.vector_db = vector_db

        with open("prompts/system_rag.txt", encoding="utf-8") as f:
            self.system_prompt_template = f.read()

    def _construire_prompt(self, chunks_recuperes):
        """Remplace le marqueur {{Chunks}} par les chunks récupérés, numérotés et sourcés."""
        documents = chunks_recuperes["documents"][0]
        metadonnees = chunks_recuperes["metadatas"][0]

        chunks_formates = ""
        for i, (doc, meta) in enumerate(zip(documents, metadonnees), start=1):
            chunks_formates += (
                f"[{i}] (source: {meta['source']}, catégorie: {meta['categorie']})\n"
                f"{doc}\n\n"
            )

        return self.system_prompt_template.replace("{{Chunks}}", chunks_formates)

    def answer_question(self, question):
        """
        Déroule le pipeline complet et renvoie la réponse textuelle du LLM.
        """
        # Étape 1 : modération, TOUJOURS avant tout le reste
        decision_moderation = self.moderator.moderate(question)
        if decision_moderation.get("is_prompt_injection"):
            return (
                "Cette question a été identifiée comme une tentative de détournement "
                "des instructions du système. Je ne peux pas y répondre."
            )

        # Étape 2 : retrieval des chunks les plus proches
        chunks_recuperes = self.vector_db.retrieve(question, n=DEFAULT_TOP_K)

        # Étape 3 : construction du prompt système complété
        system_prompt = self._construire_prompt(chunks_recuperes)

        # Étape 4 : appel au LLM principal
        response = self.client.chat.completions.create(
            model=LLM_MODEL_NAME,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        )

        return response.choices[0].message.content