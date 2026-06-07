# indicizza.py — Fase 1 del RAG: costruisce e salva l'indice (eseguire 1 volta)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("manuale.pdf")
pagine = loader.load()
print(f"Caricate {len(pagine)} pagine")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(pagine)
print(f"Ottenuti {len(chunks)} chunk")

emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
indice = FAISS.from_documents(chunks, emb)
indice.save_local("indice_rag")
print("Indice salvato in ./indice_rag")
