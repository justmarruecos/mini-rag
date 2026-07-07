import json
import os
from groq import Groq
from dotenv import load_dotenv

from config import MODERATION_MODEL_NAME

load_dotenv()


class Moderator:
    """
    Agent de sécurité isolé : détecte les tentatives de prompt injection
    AVANT que la question n'atteigne le LLM principal du RAG.

    Séparé du RAG pour deux raisons (cf. cours section 6) :
    - séparer la décision de sécurité de la génération
    - utiliser un modèle dédié à la classification, pas le LLM généraliste
    """

    def __init__(self):
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
        with open("prompts/system_moderator.txt", encoding="utf-8") as f:
            self.system_prompt = f.read()

    def moderate(self, question):
        """
        Renvoie {"is_prompt_injection": true/false} après analyse de la question.
        """
        response = self.client.chat.completions.create(
            model=MODERATION_MODEL_NAME,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
        )
        contenu = response.choices[0].message.content
        return json.loads(contenu)