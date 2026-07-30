# Asistente Experto en Finanzas Personales

Proyecto Final del módulo de **IA Generativa** — Asistente Experto con **Google Gemini**, **RAG** y **Agentes**.

Un agente conversacional que responde preguntas sobre **finanzas personales** consultando su
propia base de conocimiento vectorial mediante *Retrieval-Augmented Generation* (RAG). Usa
**Gemini** como LLM y motor de *embeddings*, **ChromaDB** como base vectorial y **LangGraph**
como framework del agente, con **memoria de conversación**.

---

## 1. Dominio elegido

El agente es experto en **finanzas personales**: presupuesto y ahorro, fondo de emergencia,
interés compuesto e inflación, inversión (renta fija y variable, fondos, ETFs,
diversificación, perfil de riesgo), gestión de la deuda, hipotecas, fiscalidad básica del
ahorro y planificación de la jubilación.

Se eligió este dominio porque es **acotado pero rico**, permite una demo clara con preguntas
cotidianas, y facilita comprobar la calidad del RAG (las respuestas deben ceñirse a los
documentos y no inventar cifras).

La base de conocimiento son **3 documentos** (~20 páginas de texto) en la carpeta `documentos/`:

| Documento | Contenido |
|-----------|-----------|
| `01_fundamentos_presupuesto_ahorro.md` | Presupuesto, método 50/30/20, ahorro, fondo de emergencia, interés compuesto, inflación, objetivos. |
| `02_inversion_productos_riesgo.md` | Rentabilidad vs. riesgo, renta fija/variable, fondos, ETFs, diversificación, perfil de inversor, estrategias. |
| `03_deuda_credito_fiscalidad_jubilacion.md` | Deuda buena/mala, TIN/TAE, hipotecas, fiscalidad del ahorro, jubilación, regla del 4%, seguros. |

---

## 2. Arquitectura

```
Pregunta del usuario
        │
        ▼
   [ retrieve ]  ── consulta ChromaDB (Gemini Embeddings) → fragmentos relevantes
        │
        ▼
   [ generate ]  ── Gemini (LLM) + system prompt + contexto + historial → respuesta
        │
        ▼
    Respuesta   (la memoria se guarda por thread_id con MemorySaver)
```

- **LLM:** `gemini-1.5-flash` (Google Gemini), temperatura 0.2 para respuestas fieles al contexto.
- **Embeddings:** `models/text-embedding-004` de Gemini.
- **Base vectorial:** ChromaDB persistente en `./chroma_db`.
- **Agente:** grafo de LangGraph con nodos `retrieve` y `generate`.
- **Memoria:** `MemorySaver` de LangGraph, indexada por `thread_id`.

---

## 3. Requisitos

- Python 3.10 o superior.
- Una **API key de Google Gemini** (gratuita): https://aistudio.google.com/apikey
- Dependencias en `requirements.txt`:
  - `langchain`, `langchain-google-genai`, `langchain-chroma`, `langgraph`
  - `chromadb`, `google-generativeai`, `python-dotenv`
  - `streamlit` (solo para el bonus)

---

## 4. Instalación y ejecución

### 4.1 Instalar dependencias

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4.2 Configurar la API key

Copia `.env.example` a `.env` y pon tu clave:

```bash
cp .env.example .env
# edita .env y escribe:  GOOGLE_API_KEY=tu_clave_aqui
```

> La clave **nunca** se escribe en el código. En Google Colab, el notebook la pedirá de
> forma segura por teclado si no encuentra el `.env`.

### 4.3 Ejecutar el notebook

```bash
jupyter notebook asistente_experto.ipynb
```

Ejecuta las celdas en orden. La primera vez, ChromaDB indexará los documentos; en
ejecuciones posteriores reutilizará la base persistida en `./chroma_db`.

### 4.4 (Bonus) Ejecutar la interfaz Streamlit

```bash
streamlit run app.py
```

---

## 5. Justificación del *system prompt*

El *system prompt* completo está en el notebook (sección 7) y en `app.py`. Las decisiones de
diseño y su porqué:

1. **Definición del rol** ("asistente experto en finanzas personales", divulgativo).
   Enfoca al modelo en el dominio y fija el registro adecuado para un público sin formación
   financiera.

2. **Anclaje estricto al contexto** ("responde ÚNICAMENTE con la información del CONTEXTO").
   Es la regla clave del RAG: reduce las **alucinaciones** y obliga al modelo a basarse en los
   documentos recuperados, no en su conocimiento general (que podría estar desactualizado o ser
   incorrecto para cifras y normativa).

3. **Gestión honesta de la ignorancia** ("si el contexto no lo contiene, dilo").
   Evita que el agente invente respuestas cuando la base de conocimiento no cubre el tema, un
   requisito explícito del enunciado (cómo comportarse cuando no hay información suficiente).

4. **Tono didáctico y explicación de tecnicismos.**
   El público objetivo no domina la jerga; pedir que explique términos como TAE, ETF o interés
   compuesto mejora la utilidad real de las respuestas.

5. **Uso del historial para coherencia conversacional.**
   Instruye al modelo a apoyarse en la memoria para resolver referencias ("¿y en ese caso...?"),
   lo que da continuidad a la conversación.

6. **Descargo legal** ("información educativa, no asesoramiento personalizado").
   Las finanzas son un ámbito sensible; el prompt deja claros los límites de responsabilidad y
   recomienda consultar a un profesional para decisiones importantes.

7. **Temperatura baja (0.2).**
   Prioriza respuestas consistentes y fieles al contexto frente a la creatividad, lo adecuado
   para un asistente informativo basado en documentos.

---

## 6. Cómo se demuestra la memoria

La sección 11 del notebook usa un `thread_id` propio y encadena preguntas de seguimiento que
solo tienen sentido si el agente recuerda lo anterior (p. ej., "¿y por qué **eso** es tan
importante?" tras hablar del interés compuesto). El agente resuelve las referencias gracias al
`MemorySaver`, que le devuelve todo el historial de la conversación en cada turno.

---

## 7. Estructura del proyecto

```
asistente-experto-finanzas/
├── asistente_experto.ipynb      # Notebook principal (entregable 1)
├── README.md                    # Este archivo (entregable 2)
├── app.py                       # Interfaz Streamlit (bonus)
├── requirements.txt             # Dependencias
├── .env.example                 # Plantilla de la API key
├── build_notebook.py            # Script que genera el notebook (reproducibilidad)
└── documentos/
    ├── 01_fundamentos_presupuesto_ahorro.md
    ├── 02_inversion_productos_riesgo.md
    └── 03_deuda_credito_fiscalidad_jubilacion.md
```

---

## 8. Aviso

El contenido de la base de conocimiento tiene finalidad **educativa** y no constituye
asesoramiento financiero personalizado.
