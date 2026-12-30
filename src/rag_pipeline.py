
from .generator import generate_answer
from .retriever import retrieve_documents


def ask_question_with_sources(collection, question):

    # 1. Retrieve relevant document chunks
    documents = retrieve_documents(
        collection=collection,
        query=question,
        top_k=3
    )

    # 2. Handle empty retrieval
    if not documents:
        return {
            "answer": "I couldn't find relevant information in the document.",
            "sources": []
        }

    # 3. Build context
    context = "\n\n".join(
        doc["content"] for doc in documents
    )

       # 4. Generate answer
    generation_error = None

    try:
        answer = generate_answer(
            question=question,
            context=context
        )

    except Exception as error:
        answer = (
            "I successfully retrieved relevant information, "
            "but AI answer generation is currently unavailable."
        )

        generation_error = str(error)

    # 5. Return answer and sources
    return {
        "answer": answer,
        "sources": documents,
        "generation_error": generation_error
    }