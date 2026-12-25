import os
from groq import Groq
from dotenv import load_dotenv
from ingest import load_vectordb

load_dotenv()

MODEL = "openai/gpt-oss-120b"
TOP_K = 4

SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question using ONLY the
provided context. If the answer is not in the context, say "I don't know based on the
provided documents." Cite sources like [source: filename, page: N]."""


def get_client():
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def retrieve(question, k=TOP_K):
    vectordb = load_vectordb()
    return vectordb.similarity_search_with_score(question, k=k)


def build_context(results):
    parts = []
    for doc, _score in results:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[source: {src}, page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def answer(question):
    results = retrieve(question)
    context = build_context(results)

    client = get_client()
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content, results