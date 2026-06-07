# Esercizio 3 — Ricerca semantica [Intermedio]

> Difficoltà

## Obiettivo e concetti

*Output:*
```text
Obiettivo. Costruirai un piccolo motore di ricerca che trova i testi pertinenti per significato, non per parole in comune: cercando "come si bolle la pasta" troverà una frase su "acqua in ebollizione" anche se la parola "bollire" non c'è. È il cuore della ricerca semantica e la base del RAG dell'esercizio 4. Tutto gira in locale: niente chiave API.
```
Concetti che metterai in pratica:

- Trasformare un testo in **embedding**, un vettore numerico di significato (punto 7.4.1).
- Misurare la vicinanza tra testi con la **similarità coseno** (punto 7.4.2).
- Indicizzare e cercare su scala con un **vector store FAISS** (punto 7.4.3).
- Salvare e ricaricare l'indice per non ricalcolarlo (punto 7.4.3).

## Soluzione passo per passo

**Passo 1 — Carica il modello di embedding (locale)**

*Output:*
```text
Idea. Useremo un modello di embedding locale e gratuito (paraphrase-multilingual-MiniLM-L12-v2, multilingue): gira sul tuo computer, non manda dati a nessuno e non costa nulla. Trasforma una frase in un vettore di 384 numeri. La prima volta scarica i pesi (~470 MB).
```
```python
# esercizio3_ricerca.py
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

v = emb.embed_query("Il gatto dorme sul divano")
print("Dimensione del vettore:", len(v))   # 384
print("Primi 5 numeri:", v[:5])
```
***Output atteso:***

`Dimensione del vettore: 384`

`Primi 5 numeri: [0.041, -0.013, 0.078, ...]`

**Nota. **Perché proprio questo modello? È **multilingue** e quindi gestisce bene l'italiano. Esistono modelli più piccoli e veloci ma addestrati quasi solo sull'inglese (es. `all-MiniLM-L6-v2`): su frasi italiane discriminano peggio il significato e possono restituire il documento sbagliato. Per un corpus in italiano — come quello di questi esercizi — un modello multilingue è la scelta corretta; in cambio pesa di più (~470 MB) e la prima esecuzione lo scarica. Entrambi producono comunque vettori a 384 dimensioni.

**Passo 2 — Costruisci l'intuizione: la similarità coseno**

*Output:*
```text
Idea. Due testi con significato simile hanno vettori che "puntano" nella stessa direzione. La similarità coseno misura proprio questo: vale ~1 per significati vicini, ~0 per scorrelati. Verifichiamolo con NumPy su tre frasi.
```
```python
import numpy as np

def coseno(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

va = emb.embed_query("Come faccio a resettare la password?")
vb = emb.embed_query("Ho dimenticato le credenziali di accesso")
vc = emb.embed_query("Qual è la capitale del Giappone?")

print("simili   :", round(coseno(va, vb), 3))   # alto
print("scorrelati:", round(coseno(va, vc), 3))  # basso
```
***Output atteso (valori indicativi):***

`simili   : 0.62`

`scorrelati: 0.08`

**Checkpoint. **Il primo valore (frasi sullo stesso tema, parole diverse) è nettamente più alto del secondo. Hai verificato che la vicinanza geometrica riflette la vicinanza di significato.

*Output:*
```text
Collegamento. Un embedding è letteralmente un array di NumPy (Parte 2): un punto in uno spazio a molte dimensioni. La ricerca semantica è geometria applicata al significato.
```
**Passo 3 — Prepara un piccolo corpus su due argomenti**

Creiamo alcuni documenti su due temi distinti (cucina e Python): ci serviranno per verificare che la ricerca distingua gli argomenti. Ogni testo diventa un oggetto `Document`.

```python
from langchain_core.documents import Document

documenti = [
    Document(page_content="Per cuocere la pasta porta a ebollizione "
                          "abbondante acqua salata."),
    Document(page_content="Il soffritto di cipolla e carota è la base "
                          "di molti sughi."),
    Document(page_content="La cottura al dente preserva la consistenza "
                          "della pasta."),
    Document(page_content="Per un buon risotto si tosta il riso prima "
                          "di aggiungere il brodo."),
    Document(page_content="In Python una variabile è un nome associato "
                          "a un valore."),
    Document(page_content="Le liste in Python sono ordinate e modificabili."),
    Document(page_content="Un ciclo for itera sugli elementi di una sequenza."),
    Document(page_content="Le funzioni evitano la duplicazione del codice "
                          "(principio DRY)."),
]
```
**Passo 4 — Indicizza i documenti in FAISS**

*Output:*
```text
Idea. Un vector store memorizza gli embedding e ne recupera i più simili in millisecondi. FAISS.from_documents calcola l'embedding di ogni documento e costruisce l'indice in una riga.
```
```python
from langchain_community.vectorstores import FAISS

indice = FAISS.from_documents(documenti, emb)
print(f"Indicizzati {len(documenti)} documenti.")
```
**Passo 5 — Cerca per significato, non per parole**

*Output:*
```text
Idea. Ora la prova del nove: poniamo domande con parole che non compaiono nei documenti. Se il recupero funziona, troverà comunque i testi giusti, perché cerca per significato. similarity_search_with_score restituisce anche la distanza.
```
```python
domande = [
    "Come si bolle la pasta?",        # 'bollire' non c'è: c'è 'ebollizione'
    "Come si dichiara una var?",      # 'dichiarare' non c'è
    "Quanto dura la garanzia?",       # nessun documento ne parla
]

for d in domande:
    print(f"\n>>> {d}")
    for doc, dist in indice.similarity_search_with_score(d, k=2):
        print(f"   [dist={dist:.3f}] {doc.page_content}")
```
***Output atteso (le distanze variano, conta l'ordine):***

`>>> Come si bolle la pasta?`

`   [dist=0.71] Per cuocere la pasta porta a ebollizione abbondante acqua salata.`

`   [dist=0.93] La cottura al dente preserva la consistenza della pasta.`

`>>> Come si dichiara una var?`

`   [dist=0.68] In Python una variabile è un nome associato a un valore.`

`   [dist=1.02] Le liste in Python sono ordinate e modificabili.`

`>>> Quanto dura la garanzia?`

`   [dist=1.40] In Python una variabile è un nome associato a un valore.`

`   [dist=1.45] Le liste in Python sono ordinate e modificabili.`

**Attenzione. **Con FAISS la metrica predefinita è la distanza L2: **più piccola = più simile** (l'opposto del coseno, dove più grande = più simile). Nota anche l'ultima domanda: nessun documento parla di garanzia, eppure il vector store restituisce **comunque** i due meno lontani — con distanze però molto alte. Un vector store trova sempre qualcosa: è il sistema a valle (il RAG) a dover dire "non lo so" quando il recupero non è abbastanza pertinente.

**Checkpoint. **Le prime due domande recuperano il documento giusto pur senza parole in comune; la terza restituisce risultati lontani. La ricerca semantica funziona.

**Passo 6 — Salva l'indice su disco**

Calcolare gli embedding è costoso su grandi corpora. Salviamo l'indice per ricaricarlo all'istante in futuro (lo riuserai nell'esercizio 4).

```python
indice.save_local("indice_demo")

# in un altro programma lo ricarichi così:
# indice = FAISS.load_local(
#     "indice_demo", emb,
#     allow_dangerous_deserialization=True,  # richiesto da FAISS in locale
# )
```

## Codice completo

```python
# esercizio3_ricerca.py — Ricerca semantica con embedding e FAISS
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 1) modello di embedding locale e gratuito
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
```

## Errori comuni

> Messaggio / sintomo

## Varianti e sfide extra

- **[Intermedio] **Aggiungi un terzo argomento al corpus (es. sport) e verifica che le ricerche restino ben separate tra i tre temi.
- **[Intermedio] **Calcola e stampa la matrice di similarità coseno tra tutte le coppie del corpus e osserva i blocchi per argomento.
- **[Avanzato] **Confronta due modelli di embedding diversi (uno multilingue) sulle stesse domande e commenta le differenze nel recupero.

## Checklist di completamento

- So trasformare un testo in embedding e dire cos'è quel vettore.
- So misurare la similarità coseno e interpretarla.
- So costruire un indice FAISS ed eseguire `similarity_search`.
- So che FAISS usa la distanza (più piccola = più simile) e so salvare/ricaricare l'indice.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> Serve una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`). Gli embedding sono locali e multilingue.
