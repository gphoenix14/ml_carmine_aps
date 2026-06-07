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
