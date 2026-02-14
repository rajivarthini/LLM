from dataclasses import dataclass
from typing import List
import numpy as np
import ollama
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentationSection:
    section_id: str
    section_content: str


def load_documentation_sections(file_path: str) -> List[DocumentationSection]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        document_text = file.read()

    raw_sections = document_text.split("###")
    return [
        DocumentationSection(f"doc_{index}", section.strip())
        for index, section in enumerate(raw_sections)
        if section.strip()
    ]


class DocumentationRetriever:
    def __init__(self, documentation_sections: List[DocumentationSection]):
        self.documentation_sections = documentation_sections
        if not documentation_sections:
            self.document_matrix = None
            return

        self.text_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.document_matrix = self.text_vectorizer.fit_transform(
            [section.section_content for section in documentation_sections]
        )

    def retrieve_relevant_sections(self, developer_query: str, top_k: int = 2):

        if self.document_matrix is None:
            return []

        similarity_scores = cosine_similarity(
            self.text_vectorizer.transform([developer_query]),
            self.document_matrix
        ).flatten()

        ranked_indices = np.argsort(similarity_scores)[::-1][:top_k]
        return [self.documentation_sections[i].section_content for i in ranked_indices]


def generate_technical_answer(context_text: str, developer_question: str) -> str:
    prompt_template = f"""
You are a technical documentation assistant.

Answer strictly using the provided documentation.
Include endpoints or code snippets if available.
If not found, reply: Information not found in documentation.

DOCUMENTATION CONTEXT:
{context_text}

QUESTION:
{developer_question}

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
    documentation_file_path = os.path.join(current_directory, "tech_docs.txt")

    documentation_sections = load_documentation_sections(documentation_file_path)
    retriever_engine = DocumentationRetriever(documentation_sections)

    print("Technical Documentation Assistant")
    print("Type 'exit' to quit")

    while True:
        developer_input = input("\nDeveloper Question: ").strip()
        if developer_input.lower() in ("exit", "quit"):
            break

        matched_sections = retriever_engine.retrieve_relevant_sections(developer_input)
        if not matched_sections:
            print("Information not found in documentation.")
            continue

        combined_context = "\n\n".join(matched_sections)
        print("\n--- Answer ---\n")
        print(generate_technical_answer(combined_context, developer_input))


if __name__ == "__main__":
    main()
