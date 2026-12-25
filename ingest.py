import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_db"


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"text": text, "page": i + 1, "source": os.path.basename(pdf_path)})
    return pages


def ingest_pdfs(pdf_paths, persist_dir=CHROMA_DIR):
    pages = []
    for p in pdf_paths:
        pages.extend(extract_text(p))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for pg in pages:
        for piece in splitter.split_text(pg["text"]):
            if piece.strip():
                chunks.append({
                    "text": piece,
                    "metadata": {
                        "source": pg["source"],
                        "page": pg["page"],
                    },
                })

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    vectordb = Chroma.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
    )
    return len(chunks)


def load_vectordb(persist_dir=CHROMA_DIR):
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=get_embeddings(),
    )