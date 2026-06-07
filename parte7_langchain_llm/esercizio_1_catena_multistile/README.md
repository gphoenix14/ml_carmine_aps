# Esercizio 1 — Catena multi-stile [Base]

> Difficoltà

## Obiettivo e concetti

*Output:*
```text
Obiettivo. Costruirai la tua prima catena LangChain: un piccolo programma che prende un testo e lo riscrive in tre stili diversi (formale, informale, tecnico). È l'"hello world" delle applicazioni LLM e introduce il mattone che ritroverai ovunque: prompt | modello | parser.
```
Concetti che metterai in pratica, con il rimando alla teoria:

- Creare un modello uniforme con `init_chat_model` (punto 7.0).
- Scrivere un'istruzione parametrica con `ChatPromptTemplate` e i segnaposto (punto 7.2.2).
- Estrarre il testo pulito della risposta con `StrOutputParser` (punto 7.2.3).
- Comporre i pezzi con LCEL, l'operatore pipe `|` (punto 7.2.4).
- Eseguire la stessa catena con `invoke`, `batch` e `stream` (punto 7.2.4).

## Soluzione passo per passo

**Passo 1 — Importa gli strumenti e carica la chiave**

Crea il file `esercizio1_stili.py`. In testa importiamo ciò che serve e carichiamo la chiave dal file `.env`. La riga `load_dotenv()` va eseguita **prima** di creare il modello.

```python
# esercizio1_stili.py
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()   # rende disponibile ANTHROPIC_API_KEY
```
**Passo 2 — Crea il modello**

Creiamo il chat model. Per una riscrittura vogliamo testo naturale ma fedele al contenuto: una temperatura **bassa ma non nulla** (0.4) dà varietà di stile senza inventare. Sulla temperatura vedi il punto 7.1.3.

```python
llm = init_chat_model(
    "claude-sonnet-4-6",
    model_provider="anthropic",
    temperature=0.4,
)
```
**Passo 3 — Scrivi il prompt parametrico**

*Output:*
```text
Idea. Invece di incollare lo stile nel testo con fragili concatenazioni di stringhe, definiamo un template con due "buchi": {stile} e {testo}. Mettiamo le regole stabili nel messaggio di sistema (il più "forte") e lasciamo variabili solo i dati. Così la stessa catena serve per qualunque stile e qualunque testo.
```
```python
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Sei un assistente di scrittura. Riscrivi il testo dell'utente "
     "nello stile richiesto, mantenendone fedelmente il significato. "
     "Rispondi SOLO con il testo riscritto, senza commenti né premesse."),
    ("human",
     "Stile richiesto: {stile}\n\nTesto da riscrivere:\n{testo}"),
])
```
**Passo 4 — Componi la catena con LCEL**

Ora il momento chiave: concateniamo i tre mattoni con l'operatore pipe `|`. Si legge da sinistra a destra — le variabili riempiono il prompt, il prompt va al modello, l'output del modello viene ripulito dal parser e torna come stringa.

```python
catena = prompt | llm | StrOutputParser()
```
*Output:*
```text
Collegamento. È lo stesso spirito della Pipeline di scikit-learn (Parte 5) e del pipe della shell Unix: blocchi semplici e collaudati che, concatenati, formano un flusso complesso.
```
**Passo 5 — Esegui la catena per ogni stile**

Definiamo il testo di partenza e cicliamo sui tre stili, invocando la catena con `invoke` (un input, una risposta completa). Nota come a ogni giro cambiamo solo il dizionario delle variabili.

```python
testo = ("Ehi, volevo dirti che la riunione di domani è spostata "
         "alle 15. Fammi sapere se per te va bene.")

stili = ["formale", "informale e amichevole", "tecnico e sintetico"]

for stile in stili:
    print(f"\n===== STILE: {stile.upper()} =====")
    print(catena.invoke({"stile": stile, "testo": testo}))
```
Esegui dal terminale:

```python
python esercizio1_stili.py
```
***Output atteso (il testo esatto varia a ogni esecuzione):***

`===== STILE: FORMALE =====`

`La informo che la riunione prevista per domani è stata posticipata`

`alle ore 15:00. Resto in attesa di un Suo riscontro.`

`===== STILE: INFORMALE E AMICHEVOLE =====`

`Ciao! Piccolo cambio: la riunione di domani slitta alle 15.`

`Dimmi se ti va bene!`

`===== STILE: TECNICO E SINTETICO =====`

`Riunione di domani riprogrammata: ore 15:00. Conferma disponibilità.`

**Checkpoint. **Se vedi tre versioni chiaramente diverse dello stesso messaggio, la catena funziona: hai costruito e usato la tua prima applicazione LLM.

**Passo 6 — Più efficiente: tutte le riscritture con `batch`**

*Output:*
```text
Idea. Le tre chiamate del passo precedente sono indipendenti: non c'è motivo di farle in fila. batch le esegue insieme (in parallelo quando possibile), restituendo una lista di risultati nello stesso ordine. Su molti input è molto più veloce.
```
```python
richieste = [{"stile": s, "testo": testo} for s in stili]
risposte = catena.batch(richieste)

for stile, risposta in zip(stili, risposte):
    print(f"\n===== {stile.upper()} =====\n{risposta}")
```
**Passo 7 — Risposta progressiva con `stream`**

Nelle interfacce chat l'utente vede il testo comparire man mano. `stream` restituisce la risposta a pezzetti, appena generati. Provalo con uno stile in più:

```python
print("\n===== STILE: POETICO (in streaming) =====")
for pezzo in catena.stream({"stile": "poetico", "testo": testo}):
    print(pezzo, end="", flush=True)
print()
```
**Nota. **`invoke`, `batch` e `stream` sono la stessa interfaccia (il protocollo Runnable) esposta da ogni catena LCEL: imparata su una catena, la conosci per tutte. Esistono anche le varianti asincrone (`ainvoke`, ...) per le app web ad alta concorrenza.

## Codice completo

```python
# esercizio1_stili.py — Catena multi-stile (LCEL)
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1) il modello (temperatura bassa: varietà di stile, fedeltà al contenuto)
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic",
                      temperature=0.4)

# 2) il prompt parametrico: due segnaposto, {stile} e {testo}
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Sei un assistente di scrittura. Riscrivi il testo dell'utente "
     "nello stile richiesto, mantenendone fedelmente il significato. "
     "Rispondi SOLO con il testo riscritto, senza commenti né premesse."),
    ("human",
     "Stile richiesto: {stile}\n\nTesto da riscrivere:\n{testo}"),
])

# 3) la catena: variabili -> prompt -> modello -> stringa pulita
catena = prompt | llm | StrOutputParser()

testo = ("Ehi, volevo dirti che la riunione di domani è spostata "
         "alle 15. Fammi sapere se per te va bene.")
stili = ["formale", "informale e amichevole", "tecnico e sintetico"]

# 4) una riscrittura per ogni stile (invoke)
for stile in stili:
    print(f"\n===== STILE: {stile.upper()} =====")
    print(catena.invoke({"stile": stile, "testo": testo}))

# 5) le stesse riscritture in un colpo solo (batch)
print("\n\n--- Versione con batch ---")
risposte = catena.batch([{"stile": s, "testo": testo} for s in stili])
for stile, risposta in zip(stili, risposte):
    print(f"\n===== {stile.upper()} =====\n{risposta}")

# 6) risposta progressiva (stream)
print("\n\n===== STILE: POETICO (in streaming) =====")
for pezzo in catena.stream({"stile": "poetico", "testo": testo}):
    print(pezzo, end="", flush=True)
print()
```

## Errori comuni

> Messaggio / sintomo

## Varianti e sfide extra

- **[Base] **Aggiungi un quarto stile a piacere (es. "da telegramma", "in rima") senza toccare la catena: solo la lista `stili`.
- **[Base] **Sposta il testo da riscrivere in un `input()`, così l'utente lo digita al volo.
- **[Intermedio] **Cronometra con `time.perf_counter()` 10 riscritture fatte con `batch` rispetto a 10 `invoke` in sequenza, e confronta i tempi.
- **[Intermedio] **Aggiungi un terzo segnaposto `{lingua}` e fai tradurre+riscrivere nello stile richiesto in una lingua a scelta.

## Checklist di completamento

- So creare un modello con `init_chat_model` e impostarne la temperatura.
- So scrivere un `ChatPromptTemplate` con segnaposto e riempirlo a runtime.
- So comporre `prompt | llm | parser` e spiegare cosa fa ogni pezzo.
- So usare `invoke`, `batch` e `stream` e quando conviene ciascuno.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> Serve una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`). Gli embedding sono locali e multilingue.
