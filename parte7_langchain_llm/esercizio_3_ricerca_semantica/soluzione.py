# esercizio3_ricerca.py — Ricerca semantica con embedding e FAISS
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 1) modello di embedding locale, gratuito e MULTILINGUE (gestisce l'italiano)
emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 2) intuizione: similarità coseno tra frasi
def coseno(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

va = emb.embed_query("Come faccio a resettare la password?")
vb = emb.embed_query("Ho dimenticato le credenziali di accesso")
vc = emb.embed_query("Qual è la capitale del Giappone?")
print("simili    :", round(coseno(va, vb), 3))
print("scorrelati:", round(coseno(va, vc), 3))

# 3) un piccolo corpus su due argomenti
documenti = [
    Document(page_content="Per cuocere la pasta porta a ebollizione abbondante acqua salata."),
    Document(page_content="Il soffritto di cipolla e carota è la base di molti sughi."),
    Document(page_content="La cottura al dente preserva la consistenza della pasta."),
    Document(page_content="Per un buon risotto si tosta il riso prima di aggiungere il brodo."),
    Document(page_content="In Python una variabile è un nome associato a un valore."),
    Document(page_content="Le liste in Python sono ordinate e modificabili."),
    Document(page_content="Un ciclo for itera sugli elementi di una sequenza."),
    Document(page_content="Le funzioni evitano la duplicazione del codice (principio DRY)."),
]

# 4) indicizza
indice = FAISS.from_documents(documenti, emb)
print(f"\nIndicizzati {len(documenti)} documenti.")

# 5) cerca per significato (parole assenti dai documenti)
for d in ["Come si bolle la pasta?", "Come si dichiara una var?", "Quanto dura la garanzia?"]:
    print(f"\n>>> {d}")
    for doc, dist in indice.similarity_search_with_score(d, k=2):
        print(f"   [dist={dist:.3f}] {doc.page_content}")

# 6) salva l'indice
indice.save_local("indice_demo")
print("\nIndice salvato in ./indice_demo")
