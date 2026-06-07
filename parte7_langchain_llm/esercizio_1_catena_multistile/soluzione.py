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
