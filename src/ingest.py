
import chromadb
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils import embedding_functions



pdf_path = "data/company_report.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"Loaded {len(documents)} pages")


# ==========================================
# 2. SPLIT DOCUMENT INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")


# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

# ==========================================
# REBUILD CHROMADB COLLECTION
# ==========================================

collection_name = "company_documents"

existing_collections = [
    c.name for c in client.list_collections()
]

if collection_name in existing_collections:

    client.delete_collection(
        name=collection_name
    )

    print("Deleted old collection.")

collection = client.create_collection(
    name=collection_name,
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

print("Created fresh ChromaDB collection.")


# ==========================================
# 4. PREPARE DOCUMENT DATA
# ==========================================

ids = []
texts = []
metadatas = []

for index, chunk in enumerate(chunks):

    text = chunk.page_content.strip()

    if not text:
        continue

    source = chunk.metadata.get("source", pdf_path)
    page = chunk.metadata.get("page", 0)

    # Create deterministic ID
    unique_content = f"{source}:{page}:{index}:{text}"

    chunk_id = hashlib.sha256(
        unique_content.encode("utf-8")
    ).hexdigest()

    ids.append(chunk_id)
    texts.append(text)

    metadatas.append({
        "source": str(source),
        "page": int(page),
        "chunk_index": index
    })


# ==========================================
# 5. STORE IN CHROMADB
# ==========================================

if ids:
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas
    )

print(f"Stored {len(ids)} chunks successfully!")

print("Total records:", collection.count())
