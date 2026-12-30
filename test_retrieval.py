
import chromadb
from chromadb.utils import embedding_functions

from src.retriever import retrieve_documents


# ==========================================
# 1. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

collection = client.get_collection(
    name="company_documents",
    embedding_function=embedding_function
)

print("Total chunks:", collection.count())


# ==========================================
# 2. TEST QUESTIONS
# ==========================================

questions = [
    "What was Northstar's revenue in 2025?",
    "How many active business customers did it have?",
    "What was the on-time delivery rate in 2025?"
]


# ==========================================
# 3. RETRIEVE DOCUMENTS
# ==========================================

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("=" * 60)

    results = retrieve_documents(
        collection=collection,
        query=question,
        top_k=3
    )

    for index, result in enumerate(results):

        print(f"\nResult {index + 1}")

        print("Distance:", round(result["distance"], 4))

        print("Page:", result["metadata"]["page"])

        print("Content:", result["content"][:400])
