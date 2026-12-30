
# RAG PDF Chatbot

An AI-powered PDF question-answering application
built using Retrieval-Augmented Generation (RAG).

## Features

- PDF document ingestion
- Text chunking and preprocessing
- Semantic search using Sentence Transformers
- Vector storage using ChromaDB
- LLM answer generation using OpenAI
- Interactive Streamlit interface
- Source document references

## Architecture

PDF Document
    ↓
Document Ingestion
    ↓
Text Chunking
    ↓
Sentence Transformer Embeddings
    ↓
ChromaDB
    ↓
Semantic Retrieval
    ↓
OpenAI LLM
    ↓
Streamlit Chatbot

## Tech Stack

- Python
- ChromaDB
- Sentence Transformers
- LangChain
- OpenAI API
- Streamlit

## Installation

Clone the repository:

git clone https://github.com/SonnNguyenn/rag-pdf-chatbot.git

Navigate into the project:

    cd rag-pdf-chatbot

Install dependencies:

    pip install -r requirements.txt

Configure your API key in .env:

    OPENAI_API_KEY=your_api_key

Ingest the PDF:

    python3 src/ingest.py

Launch the chatbot:

    streamlit run app.py

## Dataset

Northstar Business Performance Report.

A fictional dataset created for educational
and RAG application testing purposes.

## Project Status

## Project Status

Core RAG pipeline and Streamlit interface implemented.

- PDF ingestion: Completed
- Embedding and vector storage: Completed
- Semantic retrieval: Completed
- Source inspection: Implemented
- LLM generation: Requires active OpenAI API credits