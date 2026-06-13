"""
FAISS similarity search demo.

This script shows the full workflow:
1. Prepare a small document corpus.
2. Generate sentence embeddings.
3. Build a FAISS vector index.
4. Embed a query and retrieve the most similar documents.
"""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# Direct Groq key placeholder, included because the assignment requested it.
# The FAISS + sentence-transformers workflow below does not use Groq.
GROQ_API_KEY = "


def main():
    # Prepare the document corpus.
    corpus = [
        "Artificial Intelligence is transforming industries through automation, prediction, and optimization.",
        "FAISS enables efficient vector similarity search over large collections of embeddings.",
        "Machine learning models require high-quality data for accurate predictions.",
        "Python is widely used for data science, machine learning, and artificial intelligence tasks.",
        "Manufacturing companies use AI to predict equipment failures before they happen.",
        "Healthcare organizations use natural language processing to summarize medical documents.",
        "Retail businesses apply recommendation systems to personalize shopping experiences.",
        "Banks use fraud detection models to identify suspicious transactions in real time.",
        "Logistics teams use AI to optimize delivery routes and reduce transportation costs.",
        "Computer vision systems inspect products on factory lines for quality control.",
        "Customer support teams use chatbots to answer common questions quickly.",
        "Energy companies use predictive analytics to forecast demand and improve grid reliability.",
    ]

    # Generate embeddings with a pre-trained sentence-transformer model.
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(corpus, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    # Build a FAISS index using L2 distance.
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    print(f"Embedding dimension: {d}")
    print(f"Documents indexed: {index.ntotal}")

    # Test retrieval with a natural-language query.
    query = "How can I use AI in industry?"
    query_vector = model.encode([query], convert_to_numpy=True)
    query_vector = np.asarray(query_vector, dtype="float32")

    # Search for the top 2 most similar documents.
    distances, indices = index.search(query_vector, k=2)

    print("\nQuery:", query)
    print("\nTop Results:")
    for rank, idx in enumerate(indices[0], start=1):
        print(f"{rank}. {corpus[idx]}")
        print(f"   L2 distance: {distances[0][rank - 1]:.4f}")


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        missing_package = error.name
        print(f"Missing dependency: {missing_package}")
        print("Install the required packages with:")
        print("python -m pip install sentence-transformers faiss-cpu numpy")
