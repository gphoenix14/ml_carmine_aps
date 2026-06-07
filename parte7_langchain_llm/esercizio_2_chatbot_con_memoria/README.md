# Esercizio 2 — Chatbot con memoria [Intermedio]

> Difficoltà

## Obiettivo e concetti

*Output:*
```text
Obiettivo. Costruirai un chatbot da riga di comando che ricorda ciò che gli dici: se gli comunichi il tuo nome e i tuoi interessi all'inizio, li userà nelle risposte successive. Imparerai così a dare "memoria" a un modello che, di suo, è privo di stato — e a tenere sotto controllo il costo che la memoria comporta.
```
Concetti che metterai in pratica:

- Perché gli LLM sono **privi di stato** e cosa significa per un chatbot (punto 7.1.5).
- Lasciare uno spazio per la storia nel prompt con `MessagesPlaceholder` (punto 7.3.3).
- Gestire la storia in automatico con `RunnableWithMessageHistory`, separando le sessioni (punto 7.3.3).
- Contenere i costi tagliando la storia con `trim_messages` (punto 7.3.4).

## Soluzione passo per passo

**Passo 1 — Tocca con mano il problema: nessuna memoria**

*Output:*
```text
Idea. Prima di risolvere, vediamo il problema. Senza memoria, due chiamate consecutive sono come due sconosciuti: la seconda non sa nulla della prima. Crea pure questo frammento di prova (poi lo sostituiremo).
```
```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic")

print(llm.invoke("Mi chiamo Anna.").content)   # saluta Anna
print(llm.invoke("Come mi chiamo?").content)    # NON lo sa: chiamata nuova
```
***Output atteso (il modello non ricorda):***

`Ciao Anna! Piacere di conoscerti. Come posso aiutarti?`

`Non ho modo di saperlo: non mi hai detto il tuo nome in questa conversazione.`

**Checkpoint. **Hai visto il problema in azione. La "memoria" non è una proprietà del modello: dobbiamo costruirla noi, reinviando la storia a ogni turno. È ciò che faremo nei passi seguenti.

**Passo 2 — Prepara il file: import e modello**

Crea `esercizio2_chatbot.py`. Importiamo gli strumenti per la memoria automatica. Per un chatbot conversazionale una temperatura media (0.7) dà risposte naturali.

```python
# esercizio2_chatbot.py
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic",
                      temperature=0.7)
```
**Passo 3 — Un prompt con lo spazio per la storia**

*Output:*
```text
Idea. MessagesPlaceholder("storia") è un segnaposto speciale: non un testo, ma un punto in cui verrà inserita l'intera lista dei messaggi passati. Il messaggio di sistema fissa il comportamento; sotto, la storia; infine il nuovo input dell'utente.
```
```python
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Sei un assistente cordiale e conversazionale. Ricorda i dettagli "
     "che l'utente ti comunica (nome, interessi, preferenze) e usali in "
     "modo naturale nelle risposte successive."),
    MessagesPlaceholder("storia"),   # qui verrà inserita la conversazione
    ("human", "{input}"),
])

catena = prompt | llm
```
**Passo 4 — Un magazzino di cronologie per sessione**

*Output:*
```text
Idea. Un'app reale serve più utenti insieme, ciascuno con la propria conversazione. Identifichiamo ogni conversazione con un session_id e teniamo una cronologia separata per ciascuno. La funzione qui sotto, dato un id, restituisce (creandola se serve) la cronologia di quella sessione.
```
```python
# un dizionario: id sessione -> cronologia dei messaggi
_sessioni = {}

def cronologia(session_id: str):
    if session_id not in _sessioni:
        _sessioni[session_id] = InMemoryChatMessageHistory()
    return _sessioni[session_id]
```
**Passo 5 — Avvolgi la catena con la memoria automatica**

`RunnableWithMessageHistory` avvolge la catena e si occupa da solo di salvare ogni turno e reinserire la storia nel placeholder. Gli diciamo quale chiave è l'input dell'utente e quale corrisponde alla storia.

```python
chat = RunnableWithMessageHistory(
    catena, cronologia,
    input_messages_key="input",      # la variabile dell'utente nel prompt
    history_messages_key="storia",   # il nome del MessagesPlaceholder
)
```
**Nota. **In LangChain 1.x `RunnableWithMessageHistory` è **deprecato** in favore della persistenza integrata di **LangGraph**, ma resta pienamente funzionante ed è il modo più semplice per capire la memoria: per gli scopi del corso va benissimo. Se durante l'esecuzione vedi un avviso di deprecazione, sappi che l'alternativa moderna è LangGraph, che gestisce stato e cronologia con la stessa idea di fondo.

**Passo 6 — Il ciclo di conversazione (REPL)**

Ora il loop interattivo: leggiamo una riga dall'utente, la passiamo alla catena con un `session_id` fisso (siamo un solo utente da terminale) e stampiamo la risposta. Si esce digitando "esci".

```python
cfg = {"configurable": {"session_id": "utente-1"}}

print("Chatbot pronto. Scrivi 'esci' per terminare.\n")
while True:
    testo = input("Tu:  ")
    if testo.strip().lower() in {"esci", "exit", "quit"}:
        print("Bot: Arrivederci!")
        break
    risposta = chat.invoke({"input": testo}, config=cfg)
    print("Bot:", risposta.content, "\n")
```
Esegui e prova a presentarti, poi chiedi se ricorda:

```python
python esercizio2_chatbot.py
```
***Esempio di sessione:***

`Chatbot pronto. Scrivi 'esci' per terminare.`

`Tu:  Ciao, mi chiamo Anna e sto imparando Python.`

`Bot: Ciao Anna! Che bello, Python è un ottimo punto di partenza.`

`     Su cosa stai lavorando?`

`Tu:  Come mi chiamo e cosa sto studiando?`

`Bot: Ti chiami Anna e stai imparando Python. Posso aiutarti con un`

`     argomento in particolare?`

`Tu:  esci`

`Bot: Arrivederci!`

**Checkpoint. **Se alla seconda domanda il bot risponde correttamente "Anna" e "Python", la memoria funziona: la catena sta reinviando al modello tutta la storia a ogni turno.

**Passo 7 — Tenere a bada i costi: taglia la storia**

*Output:*
```text
Obiettivo. C'è un problema in agguato: a ogni turno la storia cresce, e con essa i token inviati — quindi costo, lentezza e il rischio di sfondare la finestra di contesto. trim_messages taglia la storia mantenendo solo gli ultimi messaggi entro un budget di token. È la strategia "a finestra" del punto 7.3.2.
Idea. Inseriamo il tagliatore nella catena, applicandolo alla sola storia prima che riempia il placeholder. Il messaggio di sistema vive nel template (non nella storia), quindi qui include_system=False: il sistema non viene mai toccato.
```
```python
from operator import itemgetter
from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnablePassthrough

tagliatore = trim_messages(
    max_tokens=800,        # budget di token per la sola storia
    strategy="last",       # tieni i messaggi più RECENTI
    token_counter=llm,     # conta i token col tokenizzatore del modello
    include_system=False,  # il system è nel template, non nella storia
    start_on="human",      # la storia tagliata inizia da un turno utente
)

# la storia passa nel tagliatore PRIMA di entrare nel prompt
catena = (
    RunnablePassthrough.assign(storia=itemgetter("storia") | tagliatore)
    | prompt
    | llm
)
```
Per *vedere* l'effetto, stampa a ogni turno i token usati in input. Modifica la riga della risposta nel loop così:

```python
risposta = chat.invoke({"input": testo}, config=cfg)
usati = risposta.usage_metadata["input_tokens"]   # token del prompt
print(f"Bot: {risposta.content}")
print(f"     [token in input: {usati}]\n")
```
**Checkpoint. **Conversa a lungo: senza tagliatore i token in input crescono a ogni turno; con il tagliatore si stabilizzano sotto il budget. Hai reso il costo del chatbot prevedibile, qualunque sia la lunghezza della conversazione.

**Nota. **`InMemoryChatMessageHistory` tiene la storia in RAM: si perde alla chiusura del programma. In produzione si usano cronologie persistenti (file, database, Redis) con la stessa interfaccia. Per flussi più complessi, **LangGraph** offre una gestione dello stato più potente.

## Codice completo

```python
# esercizio2_chatbot.py — Chatbot con memoria (e taglio dei costi)
from operator import itemgetter
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import trim_messages

load_dotenv()
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic",
                      temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Sei un assistente cordiale e conversazionale. Ricorda i dettagli "
     "che l'utente ti comunica (nome, interessi, preferenze) e usali in "
     "modo naturale nelle risposte successive."),
    MessagesPlaceholder("storia"),
    ("human", "{input}"),
])

# taglia la storia entro un budget di token (strategia 'a finestra')
tagliatore = trim_messages(
    max_tokens=800, strategy="last", token_counter=llm,
    include_system=False, start_on="human",
)

catena = (
    RunnablePassthrough.assign(storia=itemgetter("storia") | tagliatore)
    | prompt
    | llm
)

# una cronologia separata per ogni id di sessione
_sessioni = {}
def cronologia(session_id: str):
    if session_id not in _sessioni:
        _sessioni[session_id] = InMemoryChatMessageHistory()
    return _sessioni[session_id]

chat = RunnableWithMessageHistory(
    catena, cronologia,
    input_messages_key="input", history_messages_key="storia",
)

cfg = {"configurable": {"session_id": "utente-1"}}
print("Chatbot pronto. Scrivi 'esci' per terminare.\n")
while True:
    testo = input("Tu:  ")
    if testo.strip().lower() in {"esci", "exit", "quit"}:
        print("Bot: Arrivederci!")
        break
    risposta = chat.invoke({"input": testo}, config=cfg)
    usati = risposta.usage_metadata["input_tokens"]
    print(f"Bot: {risposta.content}")
    print(f"     [token in input: {usati}]\n")
```

## Errori comuni

> Messaggio / sintomo

## Varianti e sfide extra

- **[Intermedio] **Aggiungi un comando "nuova" che cambia `session_id` e fa ripartire la conversazione da zero, dimostrando l'isolamento tra sessioni.
- **[Intermedio] **Cambia `strategy` o `max_tokens` del tagliatore e osserva da quale punto il bot inizia a "dimenticare" l'inizio.
- **[Avanzato] **Sostituisci `InMemoryChatMessageHistory` con una versione che salva e ricarica la storia da un file JSON, così la conversazione sopravvive al riavvio.

## Checklist di completamento

- So spiegare perché un LLM è privo di stato e come si simula la memoria.
- So usare `MessagesPlaceholder` e `RunnableWithMessageHistory`.
- So separare le conversazioni per `session_id`.
- So contenere il costo con `trim_messages` e dimostrarlo contando i token.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> Serve una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`). Gli embedding sono locali e multilingue.
