
import chromadb
from chromadb.utils import embedding_functions

from src.rag_pipeline import ask_question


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

print("Database records:", collection.count())


# ==========================================
# 2. TEST QUESTIONS
# ==========================================

questions = [
    "What was Northstar's revenue in 2025?",
    "How many active business customers did Northstar have?",
    "What was the on-time delivery rate in 2025?",
    "What was Northstar's net profit after tax in 2025?"
]


# ==========================================
# 3. RUN COMPLETE RAG PIPELINE
# ==========================================

for question in questions:

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("=" * 60)

    try:
        answer = ask_question(
            collection=collection,
            question=question
        )

        print("\nAI ANSWER:")
        print(answer)

    except Exception as error:
        print("\nERROR:", error)
