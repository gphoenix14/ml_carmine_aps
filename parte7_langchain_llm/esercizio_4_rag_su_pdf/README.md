# Esercizio 4 — Assistente RAG su PDF [Avanzato]

> Difficoltà

## Obiettivo e concetti

*Output:*
```text
Obiettivo. Costruirai un assistente documentale: carica un PDF, lo indicizza e risponde a domande basandosi solo su quel documento, citando la pagina. È l'architettura RAG (Retrieval-Augmented Generation), la più usata oggi per gli assistenti aziendali, e risolve due limiti degli LLM: allucinazioni e knowledge cutoff. Includerai di proposito una domanda fuori tema, per verificare che il sistema risponda onestamente "non lo so".
```
Concetti che metterai in pratica:

- Le **due fasi** del RAG: indicizzazione (una volta) e interrogazione (a ogni domanda) (punto 7.5.1).
- Caricare un PDF e dividerlo in **chunk** con `RecursiveCharacterTextSplitter` (punti 7.5.2, 7.4.4).
- Costruire un **retriever** dal vector store (punto 7.5.3).
- Assemblare la **catena RAG** in LCEL che recupera, aumenta e genera con citazioni (punto 7.5.4).
- Diagnosticare i problemi distinguendo recupero e generazione (punto 7.5.5).

## Soluzione passo per passo

**Passo 0 — Procurati un PDF (o creane uno di prova)**

Ti serve un PDF nella cartella del progetto, chiamato `manuale.pdf`. Va bene qualunque documento testuale (un manuale, un regolamento, delle FAQ). Se non ne hai uno a portata di mano, crea questo PDF di prova con poche righe (richiede `pip install reportlab`):

```python
# crea_pdf_prova.py  (facoltativo)  —  pip install reportlab
from reportlab.pdfgen import canvas

c = canvas.Canvas("manuale.pdf")
# pagina 1
c.drawString(72, 800, "Manuale Prodotto X — Guida rapida")
c.drawString(72, 770, "La garanzia del prodotto dura 24 mesi dalla data d'acquisto.")
c.drawString(72, 740, "Per resettare il dispositivo, tieni premuto il tasto")
c.drawString(72, 725, "di accensione per 10 secondi.")
c.showPage()
# pagina 2
c.drawString(72, 800, "Assistenza e contatti")
c.drawString(72, 770, "L'assistenza telefonica è attiva dal lunedì al venerdì, 9-18.")
c.drawString(72, 740, "La batteria si sostituisce aprendo lo sportello posteriore.")
c.save()
print("Creato manuale.pdf (2 pagine)")
```
**Nota. **In alternativa, per un file di testo `.txt` puoi usare `TextLoader` al posto di `PyPDFLoader`: il resto del flusso è identico. La teoria parla di PDF, quindi qui restiamo sul PDF.

### Fase 1 — Indicizzazione (file indicizza.py, da eseguire una volta)

**Passo 1 — Carica il PDF**

*Output:*
```text
Idea. PyPDFLoader legge il PDF e restituisce una lista di Document, uno per pagina, già corredati di metadata con il numero di pagina: quel numero ci servirà per le citazioni.
```
```python
# indicizza.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1) CARICA: una pagina -> un Document (con metadata 'page')
loader = PyPDFLoader("manuale.pdf")
pagine = loader.load()
print(f"Caricate {len(pagine)} pagine")
```
**Passo 2 — Dividi in chunk**

*Output:*
```text
Idea. Una pagina intera è spesso troppo grande per un singolo embedding utile. La spezziamo in chunk di ~1000 caratteri con 150 di sovrapposizione (perché un'informazione a cavallo del taglio non vada persa). split_documents conserva i metadata della pagina d'origine.
```
```python
# 2) DIVIDI in chunk (conservando i metadata di pagina)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(pagine)
print(f"Ottenuti {len(chunks)} chunk")
```
**Passo 3 — Embedding e salvataggio dell'indice**

Trasformiamo ogni chunk in embedding (modello locale, gratis) e salviamo il vector store su disco. Questa fase si esegue una volta sola e si rifà solo se i documenti cambiano.

```python
# 3) EMBEDDING + 4) MEMORIZZA su disco
emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
indice = FAISS.from_documents(chunks, emb)
indice.save_local("indice_rag")
print("Indice salvato in ./indice_rag")
```
Esegui la fase di indicizzazione:

```python
python indicizza.py
```
***Output atteso:***

`Caricate 2 pagine`

`Ottenuti 3 chunk`

`Indice salvato in ./indice_rag`

**Checkpoint. **Nella cartella è comparsa `indice_rag/`. La base di conoscenza è pronta: da qui in poi lavoriamo solo sull'interrogazione.

### Fase 2 — Interrogazione (file chiedi.py, da eseguire a ogni domanda)

**Passo 4 — Ricarica l'indice e crea il retriever**

*Output:*
```text
Idea. Il retriever è il componente che, data una domanda, restituisce i chunk più pertinenti. k=4 significa "recupera i 4 chunk più vicini". È l'astrazione che la catena userà per procurarsi il contesto.
```
```python
# chiedi.py
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# stesso modello di embedding usato per indicizzare!
emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
indice = FAISS.load_local("indice_rag", emb,
                          allow_dangerous_deserialization=True)
retriever = indice.as_retriever(search_kwargs={"k": 4})
```
**Attenzione. **Il modello di embedding usato per **interrogare** deve essere lo stesso usato per **indicizzare**: vettori prodotti da modelli diversi non sono confrontabili. È l'errore silenzioso più comune nel RAG.

**Passo 5 — Il modello e il prompt che impone l'ancoraggio**

*Output:*
```text
Idea. Qui sta il segreto del RAG. Usiamo temperature=0 (vogliamo stabilità, non fantasia) e un prompt che ordina esplicitamente: rispondi solo col contesto fornito, cita la pagina, e se la risposta non c'è dillo. È questa istruzione a trasformare un modello incline a inventare in un assistente disciplinato.
```
```python
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic",
                      temperature=0)

prompt = ChatPromptTemplate.from_template(
    "Rispondi alla domanda basandoti ESCLUSIVAMENTE sul contesto qui "
    "sotto. Se la risposta non è nel contesto, rispondi esattamente: "
    "\"Non lo so in base ai documenti forniti.\" Non inventare. "
    "Cita la pagina tra parentesi quadre, es. [pag. 1].\n\n"
    "Contesto:\n{contesto}\n\n"
    "Domanda: {domanda}\n\n"
    "Risposta:"
)
```
**Passo 6 — Formatta i chunk con la fonte**

Prima di passare i chunk al prompt, li trasformiamo in testo, anteponendo a ciascuno la sua pagina: così il modello "vede" la fonte e può citarla.

```python
def formatta(docs):
    return "\n\n".join(
        f"[pag. {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )
```
**Passo 7 — Assembla la catena RAG**

*Output:*
```text
Idea. Ora la composizione finale. La domanda alimenta due rami: per contesto passa nel retriever e poi in formatta; per domanda passa intatta (RunnablePassthrough). Le due variabili riempiono il prompt → modello → parser. Un'unica espressione descrive "recupera → aumenta → genera".
```
```python
rag = (
    {"contesto": retriever | formatta,
     "domanda": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```
**Passo 8 — Fai le domande (inclusa una senza risposta)**

Poniamo alcune domande sul documento e, di proposito, una il cui contenuto **non** è nel PDF: deve attivare il "non lo so".

```python
domande = [
    "Quanto dura la garanzia?",                 # c'è (pag. 1)
    "Come si resetta il dispositivo?",          # c'è (pag. 1)
    "Quando è attiva l'assistenza?",            # c'è (pag. 2)
    "Qual è il prezzo del prodotto?",           # NON c'è nel PDF
]

for d in domande:
    print(f"\nD: {d}")
    print(f"R: {rag.invoke(d)}")
```
Esegui l'interrogazione:

```python
python chiedi.py
```
***Output atteso:***

`D: Quanto dura la garanzia?`

`R: La garanzia dura 24 mesi dalla data d'acquisto. [pag. 1]`

`D: Come si resetta il dispositivo?`

`R: Tieni premuto il tasto di accensione per 10 secondi. [pag. 1]`

`D: Quando è attiva l'assistenza?`

`R: L'assistenza telefonica è attiva dal lunedì al venerdì, 9-18. [pag. 2]`

`D: Qual è il prezzo del prodotto?`

`R: Non lo so in base ai documenti forniti.`

**Checkpoint. **Le prime tre risposte sono corrette **e citano la pagina**; l'ultima ammette di non sapere invece di inventare un prezzo. Questo è esattamente il comportamento che vogliamo da un RAG: ancorato e onesto.

**Passo 9 — Diagnosi: cosa ha recuperato il retriever?**

*Output:*
```text
Idea. Quando una risposta è sbagliata, la prima domanda è: "i chunk giusti sono stati recuperati?". Se sì ma la risposta è errata, il problema è nella generazione; se no, è nel recupero (chunking, embedding, k). Ispeziona così ciò che il retriever pesca:
```
```python
for doc in retriever.invoke("Quanto dura la garanzia?"):
    pag = doc.metadata.get("page", "?")
    print(f"[pag. {pag}] {doc.page_content[:70]}...")
```
*Output:*
```text
Collegamento. Il RAG è la sintesi del corso: pulizia dei testi (Pandas, Parte 3), embedding come vettori e distanze (NumPy, Parte 2), reti Transformer che generano (Parte 6), orchestrazione dei pezzi (LangChain, questo modulo).
```

## Codice completo

### indicizza.py

```python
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
```

### chiedi.py

```python
# chiedi.py — Fase 2 del RAG: recupera, aumenta, genera (con citazioni)
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
indice = FAISS.load_local("indice_rag", emb, allow_dangerous_deserialization=True)
retriever = indice.as_retriever(search_kwargs={"k": 4})

llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic", temperature=0)

prompt = ChatPromptTemplate.from_template(
    "Rispondi alla domanda basandoti ESCLUSIVAMENTE sul contesto qui sotto. "
    "Se la risposta non è nel contesto, rispondi esattamente: "
    "\"Non lo so in base ai documenti forniti.\" Non inventare. "
    "Cita la pagina tra parentesi quadre, es. [pag. 1].\n\n"
    "Contesto:\n{contesto}\n\n"
    "Domanda: {domanda}\n\nRisposta:"
)

def formatta(docs):
    return "\n\n".join(
        f"[pag. {d.metadata.get('page', '?')}]\n{d.page_content}" for d in docs
    )

rag = (
    {"contesto": retriever | formatta, "domanda": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

for d in ["Quanto dura la garanzia?",
          "Come si resetta il dispositivo?",
          "Quando è attiva l'assistenza?",
          "Qual è il prezzo del prodotto?"]:
    print(f"\nD: {d}")
    print(f"R: {rag.invoke(d)}")
```

## Errori comuni

> Messaggio / sintomo

## Varianti e sfide extra

- **[Avanzato] **Usa un tuo PDF reale (20–30 pagine) e prepara 8 domande di prova, metà con risposta nel testo e metà senza; valuta quante risposte sono corrette e oneste.
- **[Avanzato] **Confronta due valori di `chunk_size` (es. 500 e 1500) sulle stesse domande e commenta l'effetto sulla qualità del recupero.
- **[Avanzato] **Trasforma `chiedi.py` in una mini-app Streamlit (anticipata nella Parte 8): un campo per la domanda, l'area risposta e l'elenco delle fonti. È il nucleo del progetto di fine modulo.

## Checklist di completamento

- So distinguere le due fasi del RAG e perché si separano.
- So caricare un PDF, dividerlo in chunk e indicizzarlo.
- So costruire un retriever e una catena RAG in LCEL.
- So far citare le fonti e ottenere un onesto "non lo so".
- So diagnosticare un fallimento distinguendo recupero e generazione.

---

## Come eseguire

Questo esercizio è una **pipeline in più file**. Esegui in ordine:

```bash
pip install -r ../requirements.txt
python crea_pdf_prova.py   # crea un manuale.pdf di prova
python indicizza.py        # costruisce l'indice FAISS (fase 1)
python chiedi.py           # interroga con citazioni (fase 2)
```

> Serve una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`). Gli embedding sono locali e multilingue.
