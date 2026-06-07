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
    '"Non lo so in base ai documenti forniti." Non inventare. '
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
