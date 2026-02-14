from dataclasses import dataclass
from typing import List
import numpy as np
import ollama
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class LegalClause:
    clause_id: str
    clause_content: str


def load_legal_clauses(file_path: str) -> List[LegalClause]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        document_text = file.read()

    raw_clauses = document_text.split("###")
    return [
        LegalClause(f"clause_{index}", clause.strip())
        for index, clause in enumerate(raw_clauses)
        if clause.strip()
    ]


class LegalClauseRetriever:
    def __init__(self, legal_clauses: List[LegalClause]):
        self.legal_clauses = legal_clauses
        if not legal_clauses:
            self.document_matrix = None
            return

        self.text_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.document_matrix = self.text_vectorizer.fit_transform(
            [clause.clause_content for clause in legal_clauses]
        )

    def retrieve_relevant_sections(self, legal_query: str, top_k: int = 2):

        if self.document_matrix is None:
            return []

        similarity_scores = cosine_similarity(
            self.text_vectorizer.transform([legal_query]),
            self.document_matrix
        ).flatten()

        ranked_indices = np.argsort(similarity_scores)[::-1][:top_k]
        return [self.legal_clauses[i].clause_content for i in ranked_indices]


def generate_legal_answer(context_text: str, legal_question: str) -> str:
    prompt_template = f"""
You are a legal document extraction system.

INSTRUCTIONS:
- Use ONLY the provided clause text.
- Do NOT explain hypotheticals.
- Do NOT discuss missing clauses.
- If the clause exists, quote the relevant sentence exactly.
- If not found, reply exactly: Clause not found in provided document.
- Do NOT add extra commentary.

CLAUSE TEXT:
{context_text}

QUESTION:
{legal_question}

ANSWER:
"""
    response = ollama.generate(
        model="phi3",
        prompt=prompt_template,
        options={"temperature": 0.0}
    )
    return response.get("response", "").strip()



def main():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    legal_file_path = os.path.join(current_directory, "legal_docs.txt")

    legal_clauses = load_legal_clauses(legal_file_path)
    retriever_engine = LegalClauseRetriever(legal_clauses)

    print("Legal Compliance Assistant")
    print("Type 'exit' to quit")

    while True:
        legal_input = input("\nLegal Query: ").strip()
        if legal_input.lower() in ("exit", "quit"):
            break

        matched_clauses = retriever_engine.retrieve_relevant_clauses(legal_input)
        if not matched_clauses:
            print("Clause not found in provided document.")
            continue

        combined_context = "\n\n".join(matched_clauses)
        print("\n--- Extracted Clause ---\n")
        print(generate_legal_answer(combined_context, legal_input))


if __name__ == "__main__":
    main()
