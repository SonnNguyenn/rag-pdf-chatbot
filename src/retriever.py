
def retrieve_documents(
    collection,
    query,
    top_k=3,
    threshold=None
):
    """
    Retrieve relevant document chunks from ChromaDB.

    Args:
        collection: ChromaDB collection
        query: User's question
        top_k: Number of documents to retrieve
        threshold: Optional maximum cosine distance

    Returns:
        List of retrieved documents and metadata.
    """

    # Step 1: Check database
    total_documents = collection.count()

    if total_documents == 0:
        return []

    # Step 2: Search ChromaDB
    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, total_documents),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # Step 3: Extract results
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved_documents = []

    # Step 4: Process retrieved chunks
    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        # Optional distance filtering
        if threshold is not None and distance > threshold:
            continue

        retrieved_documents.append({
            "content": document,
            "metadata": metadata,
            "distance": distance
        })

    return retrieved_documents
