# Esercizio 5 — Agente con strumenti [Avanzato]

> Difficoltà

## Obiettivo e concetti

*Output:*
```text
Obiettivo. Costruirai un agente: un LLM a cui dai degli strumenti (una calcolatrice sicura e un orologio) e che decide da solo quali usare, e in quale ordine, per rispondere. Porrai una domanda che richiede entrambi gli strumenti e ispezionerai la "catena di pensiero" dell'agente — quali tool ha invocato e con quali risultati. Chiuderai con le precauzioni di sicurezza, tema centrale quando un LLM può agire sul mondo.
```
Concetti che metterai in pratica:

- Il pattern **ReAct**: ragiona → agisci → osserva, in ciclo (punto 7.6.1).
- Definire uno **strumento** con `@tool` e una docstring chiara (punto 7.6.2).
- Costruire ed eseguire un agente con `create_react_agent` (punto 7.6.3).
- Ispezionare le azioni e applicare i principi di **sicurezza** (punto 7.6.4).

## Soluzione passo per passo

**Passo 1 — Perché un agente: il limite del calcolo "a mente"**

*Output:*
```text
Idea. Gli LLM sbagliano spesso i calcoli precisi: prevedono testo plausibile, non eseguono aritmetica. La soluzione non è un modello "più bravo a contare", ma dargli lo strumento giusto — una calcolatrice — e lasciargli decidere quando usarla. Questo è il salto dall'LLM che parla all'agente che agisce.
```
**Passo 2 — Definisci una calcolatrice SICURA**

*Output:*
```text
Idea. Uno strumento è una semplice funzione Python decorata con @tool. Il modello legge nome, docstring e parametri per decidere quando invocarla: la docstring va scritta come un'istruzione. Evitiamo eval (pericoloso: eseguirebbe codice arbitrario) e valutiamo solo espressioni aritmetiche con un parser controllato.
```
```python
# esercizio5_agente.py
import ast, operator, datetime
from langchain_core.tools import tool

# operatori aritmetici ammessi (niente altro)
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def _valuta(nodo):
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
        return nodo.value
    if isinstance(nodo, ast.BinOp):
        return _OPS[type(nodo.op)](_valuta(nodo.left), _valuta(nodo.right))
    if isinstance(nodo, ast.UnaryOp):
        return _OPS[type(nodo.op)](_valuta(nodo.operand))
    raise ValueError("Espressione non consentita")

@tool
def calcola(espressione: str) -> str:
    """Calcola un'espressione aritmetica (somma, sottrazione, prodotto,
    divisione, potenza, modulo). Usa SEMPRE questo strumento per qualsiasi
    calcolo numerico preciso. Esempio di input: '2480 * 0.17'."""
    try:
        return str(_valuta(ast.parse(espressione, mode="eval").body))
    except Exception as e:
        return f"Errore nel calcolo: {e}"
```
**Sicurezza. **Abbiamo evitato `eval` di proposito: dare a un agente uno strumento che esegue codice arbitrario è una porta aperta sul sistema. Il nostro valutatore accetta **solo** numeri e operatori aritmetici: è il principio del privilegio minimo applicato a uno strumento.

**Passo 3 — Aggiungi un secondo strumento: data e ora**

Un secondo strumento, semplice, per una capacità che il modello non ha: conoscere l'ora corrente (il suo knowledge cutoff non include "adesso").

```python
@tool
def data_e_ora() -> str:
    """Restituisce la data e l'ora correnti del sistema.
    Usa questo strumento quando serve sapere che giorno o che ora è ora."""
    return datetime.datetime.now().strftime("%d/%m/%Y, ore %H:%M")
```
**Passo 4 — Crea l'agente ReAct**

*Output:*
```text
Idea. create_react_agent di LangGraph assembla un agente pronto: gli passi il modello e la lista di strumenti, e lui orchestra il ciclo ragiona-agisci-osserva. Il modello deve supportare il tool calling (la maggior parte dei modelli moderni lo fa). Usiamo temperature=0 per decisioni stabili.
```
```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

load_dotenv()
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic",
                      temperature=0)

agente = create_react_agent(llm, tools=[calcola, data_e_ora])
```
**Passo 5 — Poni una domanda che richiede entrambi gli strumenti**

Interroghiamo l'agente passando una lista di messaggi. La domanda richiede sia l'orologio sia la calcolatrice: l'agente dovrà capirlo e usarli entrambi.

```python
domanda = "Che giorno è oggi? E quanto fa il 17% di 2480?"

risposta = agente.invoke({"messages": [("user", domanda)]})

# l'ultimo messaggio contiene la risposta finale
print("RISPOSTA FINALE:\n", risposta["messages"][-1].content)
```
***Output atteso (la data è quella odierna):***

`RISPOSTA FINALE:`

` Oggi è il 07/06/2026. Il 17% di 2480 è 421,6.`

**Checkpoint. **L'agente ha risposto correttamente a entrambe le parti. Dietro le quinte ha chiamato `data_e_ora` e `calcola`: nel prossimo passo lo vediamo nero su bianco.

**Passo 6 — Ispeziona la catena di pensiero e di azioni**

*Output:*
```text
Idea. Il valore di risposta["messages"] è l'intera traccia: la domanda, le richieste di chiamata agli strumenti (con gli argomenti decisi dal modello), i risultati osservati e la risposta finale. È prezioso per il debug e per capire come l'agente ragiona.
```
```python
print("\n----- TRACCIA COMPLETA -----")
for m in risposta["messages"]:
    m.pretty_print()
```
***Output atteso (semplificato):***

`================ Human Message ================`

`Che giorno è oggi? E quanto fa il 17% di 2480?`

`================ Ai Message ===================`

`Tool Calls: data_e_ora()  |  calcola(espressione="2480 * 0.17")`

`================ Tool Message =================`

`Name: data_e_ora  ->  07/06/2026, ore 10:30`

`================ Tool Message =================`

`Name: calcola      ->  421.6`

`================ Ai Message ===================`

`Oggi è il 07/06/2026. Il 17% di 2480 è 421,6.`

**Checkpoint. **Nella traccia vedi i due `Tool Calls` decisi dall'agente, i due `Tool Message` con i risultati e la sintesi finale. Hai osservato il pattern ReAct in funzione.

**Passo 7 — Pensa alla sicurezza prima di dare più potere**

**Sicurezza. **Gli agenti ampliano enormemente le possibilità, ma dare a un LLM la capacità di **agire** significa dargli la capacità di sbagliare con conseguenze reali — e di essere manipolato (prompt injection). Principi guida: **privilegio minimo** (solo gli strumenti necessari), **conferma umana** per le azioni irreversibili (inviare, cancellare, pagare), **sandbox** per l'esecuzione di codice, **validazione** degli input e **log** di ogni azione.

**Nota. **Regola pratica: usa la potenza minima sufficiente. Se a un compito basta una catena RAG (deterministica e prevedibile), non serve un agente. Riserva gli agenti ai problemi che richiedono davvero decisioni dinamiche e uso di strumenti, e progettali sempre con vincoli e supervisione. La domanda "questa azione è reversibile?" deve guidare ogni scelta.

## Codice completo

```python
# esercizio5_agente.py — Agente ReAct con strumenti (calcolatrice sicura + orologio)
import ast, operator, datetime
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

load_dotenv()

# --- strumento 1: calcolatrice SICURA (niente eval) ---
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}
def _valuta(nodo):
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
        return nodo.value
    if isinstance(nodo, ast.BinOp):
        return _OPS[type(nodo.op)](_valuta(nodo.left), _valuta(nodo.right))
    if isinstance(nodo, ast.UnaryOp):
        return _OPS[type(nodo.op)](_valuta(nodo.operand))
    raise ValueError("Espressione non consentita")

@tool
def calcola(espressione: str) -> str:
    """Calcola un'espressione aritmetica (somma, sottrazione, prodotto,
    divisione, potenza, modulo). Usa SEMPRE questo strumento per i calcoli
    numerici precisi. Esempio di input: '2480 * 0.17'."""
    try:
        return str(_valuta(ast.parse(espressione, mode="eval").body))
    except Exception as e:
        return f"Errore nel calcolo: {e}"

# --- strumento 2: data e ora correnti ---
@tool
def data_e_ora() -> str:
    """Restituisce la data e l'ora correnti del sistema.
    Usa questo strumento quando serve sapere che giorno o che ora è ora."""
    return datetime.datetime.now().strftime("%d/%m/%Y, ore %H:%M")

# --- l'agente ---
llm = init_chat_model("claude-sonnet-4-6", model_provider="anthropic", temperature=0)
agente = create_react_agent(llm, tools=[calcola, data_e_ora])

domanda = "Che giorno è oggi? E quanto fa il 17% di 2480?"
risposta = agente.invoke({"messages": [("user", domanda)]})

print("RISPOSTA FINALE:\n", risposta["messages"][-1].content)

print("\n----- TRACCIA COMPLETA -----")
for m in risposta["messages"]:
    m.pretty_print()
```

## Errori comuni

> Messaggio / sintomo

## Varianti e sfide extra

- **[Avanzato] **Aggiungi un terzo strumento (es. lunghezza di un testo, o conversione valuta con tasso fisso) e poni una domanda che richieda tutti e tre.
- **[Avanzato] **Trasforma l'agente in conversazionale aggiungendo la memoria (esercizio 2) e fai domande di follow-up che riusino risultati precedenti.
- **[Avanzato] **Unisci RAG e agente: dai all'agente, oltre alla calcolatrice, uno strumento che interroga l'indice dell'esercizio 4, e lascia che decida quando cercare nei documenti.

## Checklist di completamento

- So spiegare il pattern ReAct e perché un agente usa strumenti.
- So definire uno strumento con `@tool` e una docstring efficace.
- So costruire ed eseguire un agente con `create_react_agent`.
- So ispezionare la traccia delle azioni dell'agente.
- So elencare i rischi di sicurezza e i principi per mitigarli.
**Riepilogo e prossimi passi**

*Output:*
```text
Obiettivo. Completati i cinque esercizi, hai costruito con le tue mani l'intero arco delle applicazioni LLM: dalla prima catena fino a sistemi che cercano per significato, rispondono ancorati alle fonti e usano strumenti. Hai toccato ogni concetto della Parte 7, non in teoria ma in codice funzionante.
```

### Cosa hai costruito

> Esercizio

### Autovalutazione finale

Sai fare, senza guardare la soluzione, ciascuna di queste cose?

- Comporre una catena `prompt | llm | parser` e usarla con invoke/batch/stream.
- Dare memoria a un chatbot e contenerne il costo tagliando la storia.
- Indicizzare testi in un vector store ed eseguire ricerca semantica.
- Costruire un RAG completo che cita le fonti e ammette quando non sa.
- Definire strumenti e far ragionare un agente, conoscendone i rischi.
*Output:*
```text
Collegamento. Il passo naturale ora è il progetto di fine modulo: un assistente documentale RAG su un corpus reale, con un'interfaccia minimale (Streamlit/Gradio, Parte 8) e una valutazione delle risposte. L'esercizio 4 ne è il nucleo: estendilo con la memoria dell'esercizio 2 e, se vuoi, con uno strumento dell'esercizio 5. Da lì si arriva al progetto finale della Parte 9, dove un'applicazione LLM/RAG è una delle direzioni possibili.
```
**Nota. **Conserva la cartella di progetto con il suo `requirements.txt`: è il tuo ambiente riproducibile per il progetto di fine modulo. Tutti gli script di questi esercizi sono mattoni che potrai ricomporre nel progetto.

---

## Come eseguire

```bash
pip install -r ../requirements.txt
python soluzione.py
```

> Serve una chiave API in un file `.env` (`ANTHROPIC_API_KEY=...`). Gli embedding sono locali e multilingue.
