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
