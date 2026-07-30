# Guion de la presentación — Asistente Experto en Finanzas Personales
### Proyecto Final IA Generativa · RAG con Gemini, ChromaDB y LangGraph · Duración: 5–10 min

> **Cómo usar este guion:** el texto en *cursiva* es lo que puedes decir en voz alta (adáptalo a tus palabras).
> Los bloques **[ACCIÓN]** son lo que haces en pantalla. Los tiempos son orientativos.
> **Antes de empezar:** deja el notebook ya ejecutado (con las salidas visibles) y ten la API key cargada, por si haces la demo en vivo.

---

## 0. Preparación (antes de presentar)

- Notebook abierto y **ya ejecutado** una vez (todas las celdas con su salida). Así, si falla la red, tienes las respuestas visibles.
- Ten a mano la celda de **chat interactivo** (sección 12) y la de **memoria** (sección 11) para la demo.
- Cierra pestañas y notificaciones. Ten el README abierto en otra ventana por si preguntan.
- Opcional: `streamlit run app.py` ya arrancado en el navegador para enseñar la interfaz.

---

## 1. Apertura y problema (≈1 min)

*"Buenos días. Mi proyecto es un **Asistente Experto en Finanzas Personales**: un agente conversacional que responde preguntas sobre presupuesto, ahorro, inversión, deuda y jubilación."*

*"El problema que resuelve: un modelo de lenguaje normal, como Gemini o ChatGPT, puede inventarse cifras o dar información desactualizada cuando le preguntas de un tema concreto. La solución es **RAG, Retrieval-Augmented Generation**: en lugar de dejar que el modelo responda de memoria, primero **recupera** información de una base de conocimiento propia y **genera** la respuesta basándose solo en ella. Así las respuestas son fiables y controladas."*

---

## 2. Arquitectura y stack (≈1,5 min)

*"El proyecto usa el stack que pedía el enunciado:"*

- **Google Gemini** → el modelo de lenguaje (`gemini-1.5-flash`) y también los *embeddings*.
- **ChromaDB** → la base de conocimiento vectorial.
- **LangGraph** (sobre LangChain) → el framework del agente, con memoria.

**[ACCIÓN]** Enseña el diagrama del README o dilo con las manos:

*"El flujo tiene dos pasos. Cuando llega una pregunta, el nodo **retrieve** la convierte en un vector y busca en ChromaDB los fragmentos de texto más parecidos semánticamente. Esos fragmentos, el contexto, se los paso al nodo **generate**, que llama a Gemini con un system prompt, ese contexto y el historial de la conversación, y produce la respuesta."*

*"La clave de RAG es que Gemini no responde con lo que 'sabe', sino con lo que le he dado en el contexto."*

---

## 3. La base de conocimiento (≈1 min)

*"Mi dominio es **finanzas personales**. La base son **3 documentos** que redacté sobre presupuesto y ahorro, inversión, y deuda y fiscalidad."*

**[ACCIÓN]** Muestra la celda de carga y la de *chunking*.

*"Los documentos no se guardan enteros: se parten en **fragmentos** de unas 200 palabras con solapamiento. Esto se llama *chunking* y mejora la recuperación, porque puedo traer justo el trozo relevante en vez del documento completo. Cada fragmento se convierte en un **embedding** —un vector numérico que representa su significado— con el modelo de embeddings de Gemini, y se guarda en ChromaDB."*

**[ACCIÓN]** Muestra la celda de **prueba de recuperación** (sección 6).

*"Antes de conectar el agente, verifiqué que la base funciona: le pregunto por el fondo de emergencia y me devuelve los fragmentos correctos del documento de fundamentos."*

---

## 4. El system prompt (≈1 min)

**[ACCIÓN]** Muestra la celda del system prompt (sección 7).

*"El **system prompt** define cómo se comporta el agente. Las tres decisiones más importantes:"*

1. *"Le obligo a responder **solo con el contexto recuperado**. Esto es lo que evita las alucinaciones: si la respuesta no está en mis documentos, no se la puede inventar."*
2. *"Le digo que, **si no tiene la información, lo reconozca** en vez de improvisar. Lo veréis en la demo."*
3. *"Tono **didáctico**, que explique los tecnicismos, y un **descargo legal**: es información educativa, no asesoramiento financiero."*

*"Además uso **temperatura baja, 0.2**, para que las respuestas sean consistentes y fieles al contexto, no creativas."*

---

## 5. DEMO EN VIVO (≈2–3 min) — la parte más importante

### 5.1 Pregunta normal (RAG funcionando)
**[ACCIÓN]** En la celda de chat, pregunta:
> *¿Cuánto dinero debería tener en el fondo de emergencia?*

*"Fijaos: responde 'entre 3 y 6 meses de gastos', que es exactamente lo que dice mi documento. No se lo inventa."*

### 5.2 Demostración de la MEMORIA
**[ACCIÓN]** Pregunta primero:
> *¿Qué es el interés compuesto?*

Y en cuanto responda, sin nombrar el tema, pregunta:
> *¿Y por qué empezar pronto es tan importante para eso?*

*"Aquí digo 'eso' y 'empezar pronto' sin repetir 'interés compuesto'. El agente lo entiende porque tiene **memoria de conversación**: LangGraph guarda el historial con un checkpointer y se lo devuelve en cada turno. Sin memoria, no sabría a qué me refiero."*

### 5.3 Pregunta fuera de dominio (anti-alucinación)
**[ACCIÓN]** Pregunta algo que NO está en los documentos:
> *¿Cómo cocino una paella?*

*"Y aquí, en vez de inventarse una receta, reconoce que no tiene esa información en su base de conocimiento. Esto demuestra que el anclaje al contexto funciona."*

---

## 6. Bonus: Streamlit (≈30 s, opcional)

**[ACCIÓN]** Enseña la app si la tienes arrancada.

*"Como extra, monté una **interfaz web con Streamlit** que usa exactamente el mismo agente, para poder conversar sin abrir el notebook."*

---

## 7. Cierre (≈30 s)

*"En resumen, el proyecto integra todo lo del módulo: una base vectorial con ChromaDB y embeddings de Gemini, un pipeline RAG, un agente en LangGraph con memoria, e ingeniería de prompts para controlar el comportamiento. El resultado es un asistente que responde con información fiable de mi propia base y reconoce cuando no sabe algo. ¿Preguntas?"*

---

## Preguntas probables y cómo responderlas

- **"¿Por qué RAG y no reentrenar el modelo (fine-tuning)?"**
  *RAG es más barato, rápido de actualizar (solo cambio los documentos) y reduce alucinaciones al citar una fuente concreta. El fine-tuning es caro y no garantiza que el modelo deje de inventar.*

- **"¿Qué es un embedding?"**
  *Una representación numérica (un vector) del significado de un texto. Textos con significado parecido tienen vectores cercanos, y eso es lo que permite la búsqueda semántica.*

- **"¿Cómo funciona exactamente la memoria?"**
  *LangGraph usa un checkpointer (MemorySaver) que guarda el estado de la conversación indexado por un `thread_id`. En cada pregunta, el agente recibe todos los mensajes anteriores de ese hilo.*

- **"¿Qué pasa si subo más documentos?"**
  *Los dejo en la carpeta `documentos/`, borro la carpeta `chroma_db` y re-ejecuto: se reindexta todo automáticamente.*

- **"¿Por qué temperatura 0.2 y no 0?"**
  *0.2 da respuestas casi deterministas pero con un mínimo de naturalidad en la redacción. Para un asistente basado en hechos no quiero creatividad alta.*

- **"¿Por qué chunk_size de 1000 y overlap de 150?"**
  *Fragmentos ni muy grandes (traerían ruido) ni muy pequeños (perderían contexto), y el solapamiento evita cortar una idea justo por la mitad entre dos fragmentos.*
