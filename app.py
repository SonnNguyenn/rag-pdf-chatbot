
import os

# Prevent unnecessary tokenizer parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import chromadb

from chromadb.utils import embedding_functions
from src.rag_pipeline import ask_question_with_sources


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Northstar AI Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. LOAD CHROMADB
# ==========================================

@st.cache_resource
def load_collection():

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

    return collection


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("📚 Northstar AI")

st.sidebar.write(
    "Ask questions about the Northstar Business Performance Report."
)

try:
    collection = load_collection()

    st.sidebar.success("ChromaDB connected")

    st.sidebar.metric(
        "Stored document chunks",
        collection.count()
    )

except Exception as error:

    st.sidebar.error(
        f"Database connection failed: {error}"
    )

    st.stop()


# ==========================================
# 4. MAIN INTERFACE
# ==========================================

st.title("Northstar AI Assistant")

st.caption(
    "Retrieval-Augmented Generation (RAG) PDF Chatbot"
)

st.info(
    "Ask questions about Northstar's financial "
    "performance, operations, employees and strategy."
)


# ==========================================
# 5. INITIALIZE CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 6. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View retrieved sources"):

                    for index, source in enumerate(sources):

                        st.markdown(
                            f"**Source {index + 1}**"
                        )

                        st.write(
                            "Page:",
                            int(source["metadata"]["page"]) + 1
                        )

                        st.write(
                            source["content"]
                        )

                        st.caption(
                            f"Distance: {source['distance']:.4f}"
                        )


# ==========================================
# 7. USER INPUT
# ==========================================

question = st.chat_input(
    "Ask something about the company report..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                result = ask_question_with_sources(
                    collection=collection,
                    question=question
                )
                 # Handle LLM generation errors
                if result.get("generation_error"):
                    st.warning(
                        "LLM generation unavailable. "
                        "You can still inspect the retrieved PDF sources."
                    )

                answer = result["answer"]
                sources = result["sources"] 
                

                st.markdown(answer)
                

                if sources:

                    with st.expander("View retrieved sources"):

                        for index, source in enumerate(sources):

                            st.markdown(
                                f"**Source {index + 1}**"
                            )

                            st.write(
                                "Page:",
                                int(source["metadata"]["page"]) + 1
                            )

                            st.write(
                                source["content"]
                            )

                            st.caption(
                                f"Distance: {source['distance']:.4f}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                error_message = str(error)

                if "429" in error_message:
                    answer = (
                        "OpenAI API credits are unavailable. "
                        "Document retrieval is working, but "
                        "AI answer generation cannot currently run."
                    )

                elif "401" in error_message:
                    answer = (
                        "OpenAI authentication failed. "
                        "Please check your API key."
                    )

                else:
                    answer = (
                        f"An error occurred: {error_message}"
                    )

                st.error(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": []
                })


# ==========================================
# 8. CLEAR CHAT
# ==========================================

if st.sidebar.button("Clear conversation"):

    st.session_state.messages = []

    st.rerun()
