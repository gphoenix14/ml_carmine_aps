# Parte 7 — LangChain e LLM

**PROGRAMMA DIDATTICO**

Da Zero a Machine Learning e LLM con Python

**PARTE 7 · ESERCIZI**

**Guida pratica agli esercizi**

LangChain e LLM — dalla prima catena al RAG e agli agenti

*5 esercizi svolti passo per passo, dalla A alla Z*

**CyberMagister S.r.l.**

Formazione in Cybersecurity, AI/LLM e Sviluppo Software

Companion del modulo “Parte 7 — LangChain e LLM (sviluppo dettagliato)”

**Indice degli esercizi**

*Suggerimento: in Word, click destro sull'indice → "Aggiorna campo" per generare i numeri di pagina.*

**Come usare questa guida**

*Output:*
```text
Idea. Questo documento è il compagno pratico della guida teorica della Parte 7. Lì hai imparato il perché; qui costruisci il come, scrivendo cinque applicazioni LLM complete con le tue mani. Ogni esercizio parte da una cartella vuota e arriva a un programma funzionante, spiegando ogni riga: nulla è dato per scontato.
I cinque esercizi seguono l'ordine del modulo e si costruiscono l'uno sull'altro: la prima catena (LCEL), poi la memoria conversazionale, poi la ricerca semantica, infine i due pilastri applicativi — il RAG e gli agenti. Affrontandoli in ordine, alla fine avrai toccato con mano ogni concetto della Parte 7.
```

### Il percorso in cinque tappe

> #

### Com'è fatto ogni esercizio

Tutti gli esercizi seguono la stessa struttura, così sai sempre cosa aspettarti:

- **Scheda** — difficoltà, concetti coinvolti, file che produrrai, tempo stimato, se serve la chiave API.
- **Obiettivo** — cosa costruirai e a che cosa serve, in due righe.
- **Concetti che userai** — un breve richiamo, con il rimando al punto della teoria.
- **Soluzione passo per passo** — il cuore: ogni passo ha una spiegazione, il codice da scrivere e, dove utile, l'output atteso e un checkpoint per verificare di essere sulla buona strada.
- **Codice completo** — l'intero script pronto da copiare in un file ed eseguire.
- **Errori comuni** — una tabella sintomo → causa → soluzione per sbloccarti in fretta.
- **Varianti e sfide extra** — modifiche per consolidare e mettersi alla prova.
- **Checklist** — le caselle da spuntare per dire "fatto e capito".

### Legenda dei livelli

- **[Base]** verifica la comprensione di un singolo concetto.
- **[Intermedio]** combina più concetti dello stesso modulo.
- **[Avanzato]** richiede ragionamento e integrazione tra più idee.

### Convenzioni grafiche

Nel testo trovi tre tipi di riquadro. I blocchi su sfondo grigio sono **codice da scrivere**; quelli su sfondo verde sono **l'output che dovresti vedere** eseguendo; i riquadri **Checkpoint** (verdi, con barra) ti dicono come verificare che il passo sia riuscito prima di proseguire.

```python
questo è un blocco di CODICE da scrivere in un file .py
```
***Output atteso (esempio):***

`questo è l'OUTPUT che vedrai nel terminale eseguendo lo script`

**Nota. **Gli esempi usano **Claude** di Anthropic come modello di riferimento, ma LangChain è indipendente dal fornitore: per usare un altro modello basta cambiare una riga (modello e provider in `init_chat_model`). Dove serve un embedding usiamo un modello **locale e gratuito**, che gira sul tuo computer senza chiave API. I nomi dei modelli sono esempi e cambiano nel tempo: conta il concetto, non la stringa esatta.

**Preparazione comune dell'ambiente**

*Output:*
```text
Obiettivo. Prima del primo esercizio prepariamo una volta sola un ambiente di lavoro pulito e riproducibile, esattamente come nella Parte 0. Tutti e cinque gli esercizi vivranno nella stessa cartella di progetto e useranno lo stesso ambiente virtuale: lo allestisci adesso e non ci pensi più.
```
**Passo 1 — Crea la cartella e l'ambiente virtuale**

Apri un terminale (PowerShell su Windows), crea la cartella del progetto, entraci e crea un ambiente virtuale isolato:

```python
# crea la cartella del progetto e spostatici dentro
mkdir corso-llm
cd corso-llm

# crea e attiva l'ambiente virtuale (Windows PowerShell)
python -m venv .venv
.venv\Scripts\activate
# su Linux/macOS sarebbe:  source .venv/bin/activate
```
**Checkpoint. **Quando l'ambiente è attivo, il prompt del terminale mostra il prefisso `(.venv)`. Da ora ogni `pip install` resta confinato in questo progetto e non "sporca" il Python di sistema.

**Passo 2 — Installa le librerie**

Installiamo tutto ciò che serve ai cinque esercizi. Sono pochi pacchetti modulari: il nucleo di LangChain, l'integrazione con il fornitore del modello, gli strumenti per embedding/RAG e quelli per gli agenti.

```python
# nucleo di LangChain
pip install langchain langchain-core langchain-community

# fornitore del modello di chat (Claude di Anthropic)
pip install langchain-anthropic

# embedding LOCALI e gratuiti (esercizi 3 e 4) — nessuna chiave richiesta
pip install langchain-huggingface sentence-transformers

# splitting dei documenti, vector store e lettura PDF (esercizi 3 e 4)
pip install langchain-text-splitters faiss-cpu pypdf

# agenti (esercizio 5)
pip install langgraph

# gestione sicura delle chiavi API
pip install python-dotenv

# congela le versioni per la riproducibilità
pip freeze > requirements.txt
```
**Nota. **La prima volta che eseguirai un esercizio con gli embedding (3 e 4), il modello locale multilingue (~470 MB) verrà scaricato automaticamente: serve una connessione a Internet e qualche secondo di attesa. Dalle esecuzioni successive è già in cache e parte subito.

**Passo 3 — Configura la chiave API**

*Output:*
```text
Obiettivo. Gli esercizi 1, 2, 4 (fase di risposta) e 5 chiamano un modello in cloud e richiedono una chiave API del fornitore: una stringa segreta, da trattare come una password. Non va mai scritta nel codice né caricata online: la mettiamo in un file .env che resta solo sul tuo computer.
```
Crea un file chiamato `.env` nella cartella del progetto, con dentro la tua chiave:

```python
# file .env  —  NON condividere, NON caricare su GitHub
ANTHROPIC_API_KEY=sk-ant-...la-tua-chiave-qui...
```
**Attenzione. **Se usi git, aggiungi subito `.env` al file `.gitignore` perché non finisca per errore in un repository. Una chiave esposta può essere usata da altri a tue spese. L'esercizio 3 e la fase di indicizzazione dell'esercizio 4 girano invece **completamente in locale e gratis**: per quelli la chiave non serve.

**Passo 4 — Verifica che tutto funzioni**

Prima di iniziare, un test di trenta secondi. Crea un file `prova_ambiente.py` con questo contenuto ed eseguilo:

```python
# prova_ambiente.py
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()                       # legge la chiave dal file .env
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic")
print(llm.invoke("Rispondi solo: ambiente pronto.").content)
```
Eseguilo dal terminale (con l'ambiente attivo):

```python
python prova_ambiente.py
```
***Output atteso:***

`ambiente pronto.`

**Checkpoint. **Se vedi `ambiente pronto.` sei a posto: librerie installate, chiave valida, modello raggiungibile. Se invece compare un errore, salta alla tabella **Errori comuni** in fondo a questo capitolo prima di proseguire.

### Come eseguire gli script degli esercizi

Per ogni esercizio creerai uno o più file `.py` nella cartella del progetto e li eseguirai con `python nome_file.py`, sempre con l'ambiente virtuale attivo (prefisso `(.venv)`). I nomi dei file sono indicati nella scheda di ciascun esercizio.

### Errori comuni durante la preparazione

> Messaggio / sintomo


## Esercizi

1. [Esercizio 1 — Catena multi-stile (Base)](esercizio_1_catena_multistile/)
2. [Esercizio 2 — Chatbot con memoria (Intermedio)](esercizio_2_chatbot_con_memoria/)
3. [Esercizio 3 — Ricerca semantica (Intermedio)](esercizio_3_ricerca_semantica/)
4. [Esercizio 4 — Assistente RAG su PDF (Avanzato)](esercizio_4_rag_su_pdf/)
5. [Esercizio 5 — Agente con strumenti (Avanzato)](esercizio_5_agente_con_strumenti/)
