"""Genera el notebook asistente_experto.ipynb con nbformat (JSON válido garantizado)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------------------
md("""# Asistente Experto en Finanzas Personales
### Proyecto Final — IA Generativa · RAG con Google Gemini, ChromaDB y LangGraph

Este notebook implementa un **agente experto en finanzas personales** que responde
preguntas usando **Retrieval-Augmented Generation (RAG)**. La arquitectura combina:

- **Google Gemini** como modelo de lenguaje (LLM) y para generar *embeddings*.
- **ChromaDB** como base de conocimiento vectorial.
- **LangGraph** (sobre LangChain) como framework del agente, con **memoria de conversación**.

**Flujo del agente:** pregunta del usuario → recuperación de fragmentos relevantes en
ChromaDB → generación de la respuesta con Gemini usando ese contexto + el historial de
la conversación.

> **Requisito:** una API key de Google Gemini (gratuita en https://aistudio.google.com/apikey).
""")

# --- 1. Instalación ---------------------------------------------------------
md("""## 1. Instalación de dependencias

Ejecuta esta celda la primera vez. Si trabajas en un entorno local con el
`requirements.txt` ya instalado, puedes omitirla.""")

code("""# Descomenta para instalar (necesario en Google Colab o entorno limpio)
# %pip install -q langchain langchain-google-genai langchain-chroma langgraph \\
#     chromadb google-generativeai python-dotenv""")

# --- 2. API key -------------------------------------------------------------
md("""## 2. Configuración de la API key de Gemini

**Buena práctica:** nunca escribas la clave en el código. Usa una variable de entorno
o un archivo `.env`. Este notebook intenta, por orden:

1. Leer `GOOGLE_API_KEY` de un archivo `.env` (entorno local).
2. Leer la variable de entorno del sistema.
3. Pedirla de forma segura por teclado (útil en Colab).""")

code("""import os
from getpass import getpass

# Intento 1: cargar desde .env si existe python-dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Intento 2/3: variable de entorno o entrada manual segura
api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    api_key = getpass("Introduce tu GOOGLE_API_KEY de Gemini: ")
    os.environ["GOOGLE_API_KEY"] = api_key

assert os.environ.get("GOOGLE_API_KEY"), "No se ha configurado la API key."
print("API key configurada correctamente.")""")

# --- 3. Carga de documentos -------------------------------------------------
md("""## 3. Carga de los documentos de conocimiento

La base de conocimiento son **3 documentos** sobre finanzas personales (~20 páginas
de texto en total), ubicados en la carpeta `documentos/`:

1. `01_fundamentos_presupuesto_ahorro.md` — presupuesto, ahorro, fondo de emergencia,
   interés compuesto e inflación.
2. `02_inversion_productos_riesgo.md` — renta fija/variable, fondos, ETFs,
   diversificación, perfil de riesgo y estrategias.
3. `03_deuda_credito_fiscalidad_jubilacion.md` — deuda, hipotecas, fiscalidad y
   planificación de la jubilación.""")

code("""from pathlib import Path
from langchain_core.documents import Document

DOCS_DIR = Path("documentos")
raw_docs = []
for path in sorted(DOCS_DIR.glob("*.md")):
    text = path.read_text(encoding="utf-8")
    raw_docs.append(Document(page_content=text, metadata={"source": path.name}))
    print(f"Cargado: {path.name}  ({len(text):,} caracteres)")

print(f"\\nTotal documentos cargados: {len(raw_docs)}")""")

# --- 4. Chunking ------------------------------------------------------------
md("""## 4. Preprocesado: segmentación en fragmentos (*chunking*)

Los documentos se dividen en fragmentos más pequeños con solapamiento. El *chunking*
mejora la recuperación: fragmentos de tamaño medio permiten recuperar justo la parte
relevante, y el solapamiento (`chunk_overlap`) evita cortar ideas a la mitad.

Usamos `RecursiveCharacterTextSplitter`, que intenta partir por párrafos y frases
antes que por caracteres sueltos, preservando la coherencia semántica.""")

code("""from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,       # ~200-250 palabras por fragmento
    chunk_overlap=150,     # solapamiento para no cortar ideas
    separators=["\\n## ", "\\n### ", "\\n\\n", "\\n", ". ", " ", ""],
)

chunks = splitter.split_documents(raw_docs)
print(f"Fragmentos generados: {len(chunks)}")
print("\\nEjemplo de fragmento:\\n" + "-" * 60)
print(chunks[3].page_content[:400], "...")""")

# --- 5. Embeddings + ChromaDB ----------------------------------------------
md("""## 5. Base de conocimiento vectorial (ChromaDB + Gemini Embeddings)

Cada fragmento se convierte en un vector numérico (*embedding*) con el modelo de
embeddings de Gemini (`models/text-embedding-004`). Esos vectores se almacenan en
**ChromaDB**, que persiste en disco en `./chroma_db`. Al recuperar, ChromaDB busca los
fragmentos cuyos vectores son más próximos (similitud semántica) a la pregunta.""")

code('''from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

PERSIST_DIR = "chroma_db"
COLLECTION = "finanzas_personales"

vectorstore = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)

# Indexamos solo si la colección está vacía (evita duplicar en re-ejecuciones)
if vectorstore._collection.count() == 0:
    vectorstore.add_documents(chunks)
    print(f"Indexados {len(chunks)} fragmentos en ChromaDB.")
else:
    print(f"La colección ya contiene {vectorstore._collection.count()} fragmentos "
          "(no se reindexta). Borra la carpeta chroma_db para reindexar.")''')

# --- 6. Prueba de recuperación ---------------------------------------------
md("""## 6. Verificación de la base vectorial

Antes de conectar el agente, comprobamos que la colección responde bien a consultas de
prueba. Recuperamos los fragmentos más relevantes para una pregunta y revisamos que el
contenido tenga sentido.""")

code('''retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

prueba = "¿Cuánto dinero debo tener en el fondo de emergencia?"
resultados = retriever.invoke(prueba)

print(f"Consulta de prueba: {prueba}\\n" + "=" * 60)
for i, doc in enumerate(resultados, 1):
    print(f"\\n[{i}] Fuente: {doc.metadata['source']}")
    print(doc.page_content[:250], "...")''')

# --- 7. System prompt -------------------------------------------------------
md("""## 7. Diseño del *system prompt*

El *system prompt* define el **rol**, el **tono** y las **limitaciones** del agente.
Decisiones de diseño (justificadas en detalle en el README):

- **Rol**: asesor experto en finanzas personales, divulgativo y riguroso.
- **Anclaje al contexto (anti-alucinación)**: debe responder **solo** con la
  información recuperada de la base de conocimiento; si no está, debe reconocerlo.
- **Tono**: cercano, claro, sin jerga innecesaria; explica los términos técnicos.
- **Límite legal**: aclara que ofrece información educativa, no asesoramiento
  financiero personalizado.
- **Coherencia conversacional**: usa el historial para resolver referencias
  ("¿y en ese caso...?").""")

code('''SYSTEM_PROMPT = """Eres un asistente experto en finanzas personales. Tu objetivo es \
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

print(SYSTEM_PROMPT)''')

# --- 8. Agente LangGraph ----------------------------------------------------
md("""## 8. El agente en LangGraph (RAG + memoria)

Construimos el agente como un **grafo de estados** con dos nodos:

1. **`retrieve`** — toma la última pregunta del usuario, consulta ChromaDB y guarda los
   fragmentos relevantes en el estado.
2. **`generate`** — llama a Gemini con el *system prompt*, el contexto recuperado y **todo
   el historial de mensajes**, y produce la respuesta.

La **memoria de conversación** se implementa con un `MemorySaver` (checkpointer): LangGraph
guarda el estado de cada conversación identificada por un `thread_id`, de modo que en cada
turno el agente recibe los mensajes anteriores y mantiene el contexto.""")

code('''from typing import List
from typing_extensions import TypedDict, Annotated

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# LLM de Gemini (temperatura baja = respuestas más deterministas y fieles al contexto)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)


# Estado del grafo: historial de mensajes + contexto recuperado en el turno actual
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    context: str


def retrieve(state: AgentState) -> dict:
    """Recupera fragmentos relevantes para la última pregunta del usuario."""
    last_user_msg = state["messages"][-1].content
    docs = retriever.invoke(last_user_msg)
    context = "\\n\\n---\\n\\n".join(
        f"[Fuente: {d.metadata['source']}]\\n{d.page_content}" for d in docs
    )
    return {"context": context}


def generate(state: AgentState) -> dict:
    """Genera la respuesta con Gemini usando system prompt + contexto + historial."""
    system = SystemMessage(content=SYSTEM_PROMPT + f"\\n\\nCONTEXTO:\\n{state['context']}")
    # Enviamos el system message + todo el historial de la conversación
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}


# Montaje del grafo
graph = StateGraph(AgentState)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

# Checkpointer = memoria de conversación
memory = MemorySaver()
agent = graph.compile(checkpointer=memory)
print("Agente compilado correctamente.")''')

md("""### Visualización del grafo (opcional)
Muestra la estructura del agente: `START → retrieve → generate → END`.""")

code('''try:
    from IPython.display import Image, display
    display(Image(agent.get_graph().draw_mermaid_png()))
except Exception as e:
    print("No se pudo renderizar el diagrama (requiere conexión). Estructura del grafo:")
    print(agent.get_graph().draw_ascii())''')

# --- 9. Función de chat -----------------------------------------------------
md("""## 9. Función de conversación

`preguntar()` envía un mensaje al agente dentro de un `thread_id` (una conversación).
Mientras se mantenga el mismo `thread_id`, el agente **recuerda** los turnos anteriores.""")

code('''def preguntar(texto: str, thread_id: str = "conversacion-demo", verbose: bool = True) -> str:
    """Envía una pregunta al agente y devuelve la respuesta, manteniendo memoria por thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    resultado = agent.invoke({"messages": [HumanMessage(content=texto)]}, config=config)
    respuesta = resultado["messages"][-1].content
    if verbose:
        print(f"USUARIO: {texto}\\n")
        print(f"ASISTENTE: {respuesta}\\n" + "=" * 70)
    return respuesta''')

# --- 10. Ejemplos -----------------------------------------------------------
md("""## 10. Ejemplos documentados (mínimo 5)

Cinco preguntas sobre distintos temas de la base de conocimiento. Cada una usa RAG:
recupera el contexto relevante y genera la respuesta con Gemini.""")

code('''# Ejemplo 1 — Fondo de emergencia
_ = preguntar("¿Qué es el fondo de emergencia y cuánto dinero debería tener?",
              thread_id="ejemplos")''')

code('''# Ejemplo 2 — Regla 50/30/20
_ = preguntar("Explícame la regla 50/30/20 para hacer un presupuesto.",
              thread_id="ejemplos")''')

code('''# Ejemplo 3 — Diferencia entre productos de inversión
_ = preguntar("¿Cuál es la diferencia entre un fondo indexado y un ETF?",
              thread_id="ejemplos")''')

code('''# Ejemplo 4 — Deuda
_ = preguntar("¿Qué diferencia hay entre deuda buena y deuda mala? ¿Y qué es una tarjeta revolving?",
              thread_id="ejemplos")''')

code('''# Ejemplo 5 — Jubilación
_ = preguntar("¿En qué consiste la regla del 4% para la jubilación?",
              thread_id="ejemplos")''')

# --- 11. Demostración de memoria -------------------------------------------
md("""## 11. Demostración de la memoria de conversación

Aquí se comprueba que la memoria funciona. Usamos un **nuevo `thread_id`** y hacemos una
pregunta de seguimiento que **solo tiene sentido si el agente recuerda la respuesta
anterior** (usa "eso" y "en ese caso" sin repetir el tema).""")

code('''# Turno 1: establecemos el tema
_ = preguntar("¿Qué es el interés compuesto?", thread_id="memoria-demo")''')

code('''# Turno 2: pregunta de seguimiento con referencia implícita ("eso", "empezar pronto")
# El agente debe entender que "eso" = interés compuesto, gracias a la memoria.
_ = preguntar("¿Y por qué dices que empezar pronto es tan importante para eso?",
              thread_id="memoria-demo")''')

code('''# Turno 3: otra referencia al hilo anterior sin nombrar el tema
_ = preguntar("Ponme un ejemplo con números de lo que acabas de explicar.",
              thread_id="memoria-demo")''')

# --- 12. Chat interactivo ---------------------------------------------------
md("""## 12. Celda de chat interactiva

Ejecuta esta celda para conversar libremente con el agente desde el notebook. Escribe tus
preguntas y pulsa Enter. Escribe `salir` para terminar. La conversación mantiene memoria.""")

code('''thread_interactivo = "chat-usuario"
print("Chat con el Asistente Experto en Finanzas Personales.")
print("Escribe 'salir' para terminar.\\n" + "=" * 70)

while True:
    try:
        pregunta = input("\\nTú: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\\nConversación terminada.")
        break
    if pregunta.lower() in {"salir", "exit", "quit", ""}:
        print("Conversación terminada.")
        break
    respuesta = preguntar(pregunta, thread_id=thread_interactivo, verbose=False)
    print(f"\\nAsistente: {respuesta}")''')

# --- 13. Cierre -------------------------------------------------------------
md("""## 13. Conclusiones

Este notebook cumple todos los entregables del MVP:

- ✅ **Base de conocimiento vectorial** con ChromaDB + Gemini Embeddings (3 documentos, ~20 páginas).
- ✅ **RAG** con recuperación semántica + generación con Gemini.
- ✅ **Agente LangGraph** con grafo `retrieve → generate`.
- ✅ **System prompt** personalizado y justificado (ver README).
- ✅ **Memoria de conversación** con `MemorySaver` y demostración explícita.
- ✅ **Celda de chat interactiva** y **5+ ejemplos documentados**.

El bonus (interfaz **Streamlit**) está implementado en `app.py`.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

with open("asistente_experto.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito con {len(cells)} celdas.")
