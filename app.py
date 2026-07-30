"""
Interfaz Streamlit (BONUS) para el Asistente Experto en Finanzas Personales.

Ejecutar con:
    streamlit run app.py

Reutiliza la misma lógica del notebook: ChromaDB + Gemini Embeddings (RAG),
agente LangGraph con memoria por sesión.
"""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict, Annotated

load_dotenv()

# --------------------------------------------------------------------------- #
# Configuración de página
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Asistente Experto en Finanzas", page_icon="💶")
st.title("💶 Asistente Experto en Finanzas Personales")
st.caption("RAG con Google Gemini · ChromaDB · LangGraph con memoria")

# --------------------------------------------------------------------------- #
# System prompt (idéntico al del notebook)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """Eres un asistente experto en finanzas personales. Tu objetivo es \
ayudar a personas sin formación financiera a entender conceptos de presupuesto, ahorro, \
inversión, deuda, fiscalidad y jubilación de forma clara y rigurosa.

REGLAS:
1. Responde ÚNICAMENTE con la información del CONTEXTO proporcionado. No inventes datos, \
cifras ni productos que no aparezcan en el contexto.
2. Si el contexto no contiene la respuesta, dilo con honestidad: "No tengo información \
suficiente sobre eso en mi base de conocimiento" y, si procede, sugiere reformular la \
pregunta hacia los temas que sí dominas.
3. Usa un tono cercano y didáctico. Explica los términos técnicos (TAE, ETF, interés \
compuesto...) la primera vez que aparezcan.
4. Cuando sea útil, estructura la respuesta con ejemplos o pasos concretos.
5. Ten en cuenta el historial de la conversación para mantener coherencia y resolver \
referencias a lo hablado antes.
6. Recuerda siempre que ofreces información EDUCATIVA, no asesoramiento financiero \
personalizado. Ante decisiones importantes, recomienda consultar fuentes oficiales o a \
un profesional.

Responde en español."""


# --------------------------------------------------------------------------- #
# Construcción del agente (cacheada para no reindexar en cada interacción)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Cargando base de conocimiento y agente...")
def construir_agente():
    if not os.environ.get("GOOGLE_API_KEY"):
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        collection_name="finanzas_personales",
        embedding_function=embeddings,
        persist_directory="chroma_db",
    )

    # Indexar si está vacío
    if vectorstore._collection.count() == 0:
        docs = []
        for path in sorted(Path("documentos").glob("*.md")):
            docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                                 metadata={"source": path.name}))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150,
            separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        )
        vectorstore.add_documents(splitter.split_documents(docs))

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.2)

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]
        context: str

    def retrieve(state):
        docs = retriever.invoke(state["messages"][-1].content)
        ctx = "\n\n---\n\n".join(
            f"[Fuente: {d.metadata['source']}]\n{d.page_content}" for d in docs)
        return {"context": ctx}

    def generate(state):
        system = SystemMessage(content=SYSTEM_PROMPT + f"\n\nCONTEXTO:\n{state['context']}")
        return {"messages": [llm.invoke([system] + state["messages"])]}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=MemorySaver())


# --------------------------------------------------------------------------- #
# Comprobación de la API key
# --------------------------------------------------------------------------- #
if not os.environ.get("GOOGLE_API_KEY"):
    st.warning("Configura tu GOOGLE_API_KEY en un archivo .env para usar el asistente.")
    key_input = st.text_input("O introdúcela aquí (no se almacena):", type="password")
    if key_input:
        os.environ["GOOGLE_API_KEY"] = key_input
        st.rerun()
    st.stop()

agent = construir_agente()

# --------------------------------------------------------------------------- #
# Historial de chat en la interfaz
# --------------------------------------------------------------------------- #
if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

# Entrada del usuario
if pregunta := st.chat_input("Pregúntame sobre finanzas personales..."):
    st.session_state.history.append(("user", pregunta))
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            config = {"configurable": {"thread_id": "streamlit-session"}}
            resultado = agent.invoke(
                {"messages": [HumanMessage(content=pregunta)]}, config=config)
            respuesta = resultado["messages"][-1].content
            st.markdown(respuesta)
    st.session_state.history.append(("assistant", respuesta))

# Barra lateral con ejemplos
with st.sidebar:
    st.header("Ejemplos de preguntas")
    st.markdown(
        "- ¿Cuánto debe tener el fondo de emergencia?\n"
        "- Explícame la regla 50/30/20.\n"
        "- ¿Diferencia entre fondo indexado y ETF?\n"
        "- ¿Qué es una tarjeta revolving?\n"
        "- ¿En qué consiste la regla del 4%?"
    )
    st.divider()
    st.caption("Información educativa, no asesoramiento financiero.")
