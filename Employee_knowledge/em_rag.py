from dataclasses import dataclass
from typing import List
import numpy as np
import ollama
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PolicySection:
    section_id: str
    section_text: str


def load_policy_sections(file_path: str) -> List[PolicySection]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        document_text = file.read()

    raw_sections = document_text.split("###")
    return [
        PolicySection(f"policy_{index}", section.strip())
        for index, section in enumerate(raw_sections)
        if section.strip()
    ]


class PolicyRetriever:
    def __init__(self, policy_sections: List[PolicySection]):
        self.policy_sections = policy_sections
        if not policy_sections:
            self.document_matrix = None
            return

        self.text_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.document_matrix = self.text_vectorizer.fit_transform(
            [section.section_text for section in policy_sections]
        )

    def retrieve_relevant_sections(self, user_query: str, top_k: int = 4) -> List[str]:
        if self.document_matrix is None:
            return []

        similarity_scores = cosine_similarity(
            self.text_vectorizer.transform([user_query]),
            self.document_matrix
        ).flatten()

        ranked_indices = np.argsort(similarity_scores)[::-1][:top_k]
        return [self.policy_sections[i].section_text for i in ranked_indices]


def generate_policy_answer(context_text: str, employee_question: str) -> str:
    prompt_template = f"""
You are an internal employee policy assistant.

Answer strictly using the provided policy context.
Keep the answer short and direct.
If not found, reply: Information not found in documentation.

POLICY CONTEXT:
{context_text}

QUESTION:
{employee_question}

FINAL ANSWER:
"""
    response = ollama.generate(
        model="phi3",
        prompt=prompt_template,
        options={"temperature": 0.1}
    )
    return response.get("response", "").strip()


def main():
    current_directory = os.path.dirname(os.path.abspath(__file__))
    policy_file_path = os.path.join(current_directory, "emp_docs.txt")

    policy_sections = load_policy_sections(policy_file_path)
    retriever_engine = PolicyRetriever(policy_sections)

    print("Employee Knowledge Assistant")
    print("Type 'exit' to quit")

    while True:
        employee_input = input("\nEmployee Question: ").strip()
        if employee_input.lower() in ("exit", "quit"):
            break

        matched_sections = retriever_engine.retrieve_relevant_sections(employee_input)
        if not matched_sections:
            print("Information not found in documentation.")
            continue

        combined_context = "\n\n".join(matched_sections)
        print("\n--- Answer ---\n")
        print(generate_policy_answer(combined_context, employee_input))


if __name__ == "__main__":
    main()
