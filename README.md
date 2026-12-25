# RAG PDF Chatbot

Chat with your PDFs. Upload a PDF, ask a question, get an answer with sources.

## Stack
Python, Streamlit, ChromaDB, sentence-transformers, Groq API

## Run
pip install -r requirements.txt
streamlit run app.py

## How it works
PDF → chunks → embeddings → ChromaDB → retrieve → Groq → answer