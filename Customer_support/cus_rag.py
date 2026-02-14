from dataclasses import dataclass
from typing import List
import numpy as np
import ollama
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class SupportCase:
    case_id: str
    case_description: str


def load_support_cases(file_path: str) -> List[SupportCase]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        document_text = file.read()

    raw_cases = document_text.split("###")
    return [
        SupportCase(f"case_{index}", case.strip())
        for index, case in enumerate(raw_cases)
        if case.strip()
    ]


class SupportCaseRetriever:
    def __init__(self, support_cases: List[SupportCase]):
        self.support_cases = support_cases
        if not support_cases:
            self.document_matrix = None
            return

        self.text_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.document_matrix = self.text_vectorizer.fit_transform(
            [case.case_description for case in support_cases]
        )

    def retrieve_similar_cases(self, issue_description: str, top_k: int = 4) -> List[str]:
        if self.document_matrix is None:
            return []

        similarity_scores = cosine_similarity(
            self.text_vectorizer.transform([issue_description]),
            self.document_matrix
        ).flatten()

        ranked_indices = np.argsort(similarity_scores)[::-1][:top_k]
        return [self.support_cases[i].case_description for i in ranked_indices]


def generate_support_response(context_text: str, new_ticket: str) -> str:
    prompt_template = f"""
You are a customer support assistant.

Use only the provided similar cases.
Draft a short professional reply.
If insufficient information, reply: Need more information from the user.

PAST CASES:
{context_text}

NEW TICKET:
{new_ticket}

FINAL RESPONSE:
"""
    response = ollama.generate(
        model="phi3",
        prompt=prompt_template,
        options={"temperature": 0.1}
    )
    return response.get("response", "").strip()


def main():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    support_file_path = os.path.join(current_directory, "cus_docs.txt")

    support_cases = load_support_cases(support_file_path)
    retriever_engine = SupportCaseRetriever(support_cases)

    print("Customer Support Assistant")
    print("Type 'exit' to quit")

    while True:
        ticket_input = input("\nNew Ticket: ").strip()
        if ticket_input.lower() in ("exit", "quit"):
            break

        matched_cases = retriever_engine.retrieve_similar_cases(ticket_input)
        if not matched_cases:
            print("Need more information from the user.")
            continue

        combined_context = "\n\n".join(matched_cases)
        print("\n--- Draft Response ---\n")
        print(generate_support_response(combined_context, ticket_input))


if __name__ == "__main__":
    main()
