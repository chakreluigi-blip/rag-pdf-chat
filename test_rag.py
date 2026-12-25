from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma.from_texts(["Cats like to sleep.", "Python is a programming language."], emb)
print(db.similarity_search("What is Python?", k=1)[0].page_content)