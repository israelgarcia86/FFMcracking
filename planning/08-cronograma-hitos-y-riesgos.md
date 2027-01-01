# 08. Cronograma, hitos y riesgos

[← Índice del plan](README.md) · Anterior: [07 Validación](07-validacion-y-pruebas.md) · Siguiente: [09 Issues propuestos →](09-issues-propuestos.md)

Orden de ejecución, puntos de control y riesgos del conjunto. Las fechas del TFM no están fijadas en este plan: el calendario se expresa en semanas de trabajo y es orientativo.

## 1. Fase 0 — Correcciones y puesta a punto

El detalle, con la explicación de cada corrección y sus pasos, está en [02b](02b-fase0-correcciones.md).

| Tarea | Qué | Abaqus | Confirmación |
|---|---|---|---|
| F0-T1 | Recuperar los arreglos de robustez del commit `66ec51b` | Sí: regresión N3 (ejemplos 1 y 2 en copias limpias, con mismas longitudes en el 2) y proporcionalidad N4 | **Sí** |
| F0-T2 | Entorno, tiempos y ejecución base | Sí | No |
| F0-T3 | Abrir la discusión con Israel | No | — |
| F0-T4 | Nodos físicos de contorno por instancia y etiqueta, y lectura de `NFORC` | Sí, modelos de validación según 02b | Enfoque confirmado en el #17 |
| F0-T5 | Correcciones de documentación | No | Sólo `AGENTS.md` |
| F0-T6 | Campaña de cálculo mientras dura la licencia | Sí | No |

**Urgente.** La licencia educativa de Abaqus caduca hacia el 16 de diciembre de 2026. Antes de esa fecha conviene hacer F0-T2, el barrido de F1-T1 y la verificación `abaqus verify -user_std` de F4-T1. El calendario de esa ventana está en el [apartado 3 de 02b](02b-fase0-correcciones.md#3-urgente-la-ventana-de-licencia-f0-t6).

**Estado de F0-T1.** La etiqueta local `rescate-66ec51b` conserva el commit original. El PR #22 está abierto hacia `main` y contiene el arreglo del dominio que necesita el caso de dos instancias de F0-T4.

Si se decide no recuperar los arreglos (P1), F0-T4 adelanta el arreglo del dominio XFEM (para la prueba de dos instancias) y el módulo de dobles en `test/`, el arreglo del criterio tensional entra con F1-T4, y los otros dos (caché y rutas) pasan a ser los primeros pasos de F2-T1.

## 2. Dependencias entre fases

```mermaid
flowchart TD
    subgraph F0["Fase 0 · Correcciones y puesta a punto"]
        A1["F0-T1 Recuperar arreglos"]
        A2["F0-T2 Entorno y tiempos"]
        A3["F0-T3 Issues y decisiones"]
        A4["F0-T4 Nodos por instancia"]
        A5["F0-T5 Documentación"]
        A6["F0-T6 Campaña con licencia"]
    end
    subgraph F1["Fase 1 · Optimización"]
        B1["F1-T1 Medir la función objetivo"]
        B2["F1-T2 a T6<br/>Configuración, perfil,<br/>'crossing', respaldo"]
        B3["F1-T7<br/>Banco sin Abaqus"]
        B5["F1-T8 y T9 · nivel Objetivo<br/>Gradiente y<br/>bayesiana compuesta"]
        B4["F1-T10 Validación y D1"]
    end
    subgraph F2["Fase 2 · Generalización"]
        C1["F2-T1 Núcleo robusto"]
        C2["F2-T2 Varios tramos"]
        C3["F2-T3 Caminos generales"]
        C4["F2-T4 Familias y ángulo"]
        C5["F2-T5 Criterios"]
        C6["F2-T6 Una grieta o dos"]
        C7["F2-T7 Casos de validación<br/>M: 1–4 · O: 5–10"]
    end
    subgraph F3["Fase 3 · Crecimiento"]
        G1["F3-T1 Referencia con grieta"]
        G2a["F3-T2 Estabilidad y referencia J"]
        G2b["F3-T3 Bucle en dirección fija"]
        G3["F3-T5 (Mínimo) y F3-T9<br/>Validación base y salida"]
        G4a["F3-T4 y F3-T6 · Objetivo<br/>Mínima energía y XFEM-VCCT"]
        G4b["F3-T8 y F3-T5 (Objetivo)<br/>Dirección libre y casos Objetivo"]
    end
    subgraph F4["Fase 4 · Forma de la grieta"]
        E1["F4-T1 Entorno"]
        E2["F4-T2 Tensiones principales"]
        E3["F4-T3 y T4<br/>Phase field y extracción"]
        E4["F4-T5<br/>Acoplamiento con el criterio"]
        E5["F4-T6 y T7 · nivel Objetivo<br/>Caso curvo y sensibilidad"]
    end

    A1 -->|"o dentro de F1-T4 (P1)"| B2
    A1 -.->|"o en F0-T4 si P1"| A4
    A1 --> A5
    A3 --> A4
    A3 -.->|"aprobación cambios centrales"| B2
    A2 --> A6
    A6 -.->|"adelanta el cálculo"| B1
    A6 -.->|"adelanta la comprobación"| E1
    A4 --> C1
    A4 --> G1
    A2 --> B1
    A2 --> E1
    A3 --> B4
    B1 --> B3
    B2 --> B3
    B1 --> B5
    B2 --> B5
    B3 --> B5
    B2 --> B4
    B3 --> B4
    B5 -.->|"si se han hecho"| B4
    A1 -->|"o como primeros pasos (P1)"| C1
    B2 --> C1
    C1 --> C2
    C2 --> C3
    B2 --> C3
    C3 --> C4
    B2 --> C4
    C3 --> C5
    B2 --> C5
    C2 --> C6
    C4 --> C6
    C4 --> C7
    C5 -.->|"casos con otro criterio"| C7
    C6 -.->|"caso 9 (Objetivo)"| C7
    C2 --> G1
    C3 --> G1
    B2 --> G2a
    G1 --> G2b
    G2a --> G2b
    B2 --> G2b
    B1 -.->|"resolución medida"| G2b
    G2b --> G3
    G2a --> G4a
    G2b --> G4a
    G3 --> G4b
    C3 --> G4b
    G4a -.->|"circona (F3-T4 → F3-T5)"| G4b
    E1 --> E3
    E2 --> E4
    E3 --> E4
    C3 --> E4
    B2 --> E4
    E4 --> E5
```

Lectura del diagrama:

- **Qué se dibuja.** Los diagramas de cada fase detallan sus tareas; las flechas entre fases están sólo aquí. No se dibujan las ampliaciones ni las tareas de documentación de las fases 1 a 4.
- **La Fase 0 adelanta cálculo.** F0-T6 lanza el barrido de F1-T1 y la comprobación del compilador de F4-T1 mientras dura la licencia. F0-T4 no bloquea la Fase 1, cuyos ejemplos tienen una sola instancia, pero sí F2-T1.
- **Aprobaciones de diseño.** Israel confirmó F0-T4 en el #17. Siguen pendientes los argumentos opcionales y la energía con signo en `Compute_crit_factor_FFM` (F1-T3/F1-T4), D2 (`modConfig`) y el despliegue de D1 (valor definitivo en F1-T10/H3), consultados en #19, y D5, consultada en #5. Las funciones puras pueden avanzar.
- **Dependencia para el crecimiento.** F3-T1 reutiliza el contorno físico de F0-T4 y el registro de geometrías auxiliares de F2-T2. La comprobación de correspondencia y del balance energético entre dos ODB agrietados forma parte de H6. Fase 4 reutiliza F2-T2/F2-T3 para evaluar polilíneas con el criterio acoplado. Su caso de iniciación no necesita esperar la comprobación de crecimiento de F3-T1.
- **F0-T1 no es un bloqueo rígido.** El diagrama dibuja el caso en que los arreglos se recuperan. Si se decide no recuperarlos (P1), las dos flechas marcadas con P1 dejan de ser un bloqueo previo: F0-T4 adelanta el arreglo del dominio XFEM y el módulo de dobles en `test/`, el arreglo del criterio tensional entra con F1-T4 dentro del bloque F1-T2 a T6, y los otros dos (caché y rutas) pasan a ser los primeros pasos de F2-T1. La Fase 1 no espera.
- **La Fase 1 es la base.** `minimize_cc` se reutiliza en el ángulo (Fase 2), en cada paso de crecimiento (Fase 3) y sobre la longitud de arco (Fase 4). El perfil de tensiones de F1-T4 se unifica con el de F2-T3, y la resolución que mida F1-T1 fija el paso mínimo de la Fase 3.
- **La grieta de varios tramos es el segundo cuello de botella.** F2-T2 y F2-T3 avanzan acopladas (`FFM_Crack` y `generate_crack` en F2-T2 desbloquean la lectura de longitud en material de F2-T3, con la que F2-T2 cierra `evaluate_DE`). F2-T2 es requisito de las fases 3 y 4, y F2-T3 lo es de la optimización del ángulo, de F3-T1 y F3-T8 en la Fase 3, y de la Fase 4, donde las candidatas son polilíneas. Por eso ambas son de nivel Mínimo en la [Fase 2](04-fase2-generalizacion.md) y entran en H4. Conviene abordarlas pronto dentro de la fase.
- **Dos líneas pueden avanzar en paralelo (con Fase 4 diferida al final).** F1-T1 es tiempo de cálculo: mientras corre se programa F1-T2 a T6. Desde el punto de vista técnico, F4-T1, F4-T2 y F4-T3 no dependen de la grieta de varios tramos y sus trayectorias sólo requieren F2-T2 y F2-T3 para evaluarse; no obstante, por decisión de prioridad (`AGENTS.md`, sección 13), la Fase 4 (`modPhaseField.py`, `Subesquema 2I` de [02](02-arquitectura-y-configuracion.md)) se deja **diferida al final del proyecto**, centrando primero el desarrollo en las Fases 1–3 con geometrías de grieta definidas explícitamente.

## 3. Hitos

| Hito | Tareas | Criterio de salida |
|---|---|---|
| **H0 · Base lista** | F0-T1 a T3, T5 y T6 | `main` contiene los arreglos de robustez, sus pruebas y la documentación corregida. Ejemplos reproducidos. Tiempo por análisis y fecha de caducidad de la licencia conocidos. Barrido global de F1-T1 exportado. Borradores iniciales 1, 2 y 7 tramitados según F0-T3. Detalle y salidas parciales en [02b](02b-fase0-correcciones.md#9-criterio-de-salida) |
| **H1 · Función objetivo medida** | F1-T1 | Nota de F1-T1 con sus siete respuestas: si hay escalonado, de qué tipo, cómo cambia el error con la longitud, la energía por dos vías con cuánto cambia `ALLAE`, el cruce, el menor valor del barrido y si la energía liberada crece siempre |
| **H2 · Optimizador configurable** | F1-T2 a T7 | Bandera, despachador, `'crossing'`, respaldo, caché y traza. Pruebas N1 y N2 superadas |
| **H3 · Decisión D1** | F1-T10 y T11. F1-T8 y T9 si se han abordado | Validación en Abaqus de las estrategias disponibles. Valor por defecto acordado con Israel. Si se ha hecho F1-T8, conclusión del estudio del gradiente |
| **H4 · Generalización mínima** | F0-T4, F2-T1 a T4 y los casos 1 a 4 de F2-T7 | Grieta de varios tramos. Inicio, ángulo y longitud como variables. Un concentrador singular, la entalla en V, comprobado con sus leyes de escala. Estudio de tres mallas e índice GCI para los casos 2 y 3 |
| **H5 · Generalización objetivo** | F2-T5, F2-T6, los casos de nivel Objetivo de F2-T7 y F2-T13 | Criterios intercambiables, una o dos grietas, placas de PMMA y menú/selector interactivo de `.inp` con «Ejemplo 2» por defecto en GUI (omitido en `noGUI`) |
| **H6 · Crecimiento mínimo** | F3-T1 a T3, T5 en sus casos de nivel Mínimo, y T9 | Correspondencia del contorno físico y balance energético comprobados entre estados con grieta. Diagnóstico de estabilidad en todo resultado. Historia carga–longitud contrastada con las soluciones analíticas de la grieta central y de la viga doble en voladizo |
| **H7 · Crecimiento objetivo** | F3-T4, T6, T8 y los casos de nivel Objetivo de F3-T5 | Regla de mínima energía, comparación con Abaqus y casos de circona, grieta inclinada y trayectoria curva |
| **H8 · Forma mínima** | F4-T1 a T3 y la parte de nivel Mínimo de F4-T4 y T5 | Trayectoria por tensiones principales. *Phase field* validado. Punto de inicio y dirección inicial extraídos de la banda de daño, y candidata recta evaluada con el criterio |
| **H9 · Forma objetivo** | La parte de nivel Objetivo de F4-T4 y T5, F4-T6 y T7 | Polilínea completa evaluada sobre sus prefijos. Un caso con trayectoria curva y su estudio de sensibilidad |
| **H10 · Memoria** | M-T1 a M-T4 | Memoria con la estructura de [11](11-memoria-y-defensa.md), fuentes cotejadas, paquete de reproducibilidad y defensa preparada. Cada hipótesis figura como aceptada, rechazada, contrastada sin resolución suficiente o no contrastada, según la matriz del apartado 10.6 de [00](00-contexto-y-alcance.md) |

**Definición de terminado** para cualquier tarea que toque `src/`:

- [ ] Rama de trabajo y rama de publicación confirmadas con Manuel antes de empezar.
- [ ] Código compatible con Python 2.7 y 3.10, sin dependencias nuevas.
- [ ] Pruebas N1 añadidas y superadas (ejecutarlas en Python 3 no demuestra compatibilidad con Python 2.7).
- [ ] Regresión N3 superada en todo pull request que toque `src/`: ejemplos 1 y 2 en copias limpias (mismas longitudes o semilla en el 2), salvo excepción explícita con responsable e hito.
- [ ] Wiki en español e inglés, README y `AGENTS.md` actualizados si procede.
- [ ] `graphify update .`
- [ ] Pull request con la ficha de validación y revisión de Israel.
- [ ] Si el resultado va a la memoria: su traza, los datos de campo que use la figura y el script que la regenera ([07](07-validacion-y-pruebas.md), apartado 10).

## 4. Calendario orientativo

> **Cómo leer estas cifras.** Son una estimación de quien redacta el plan, en semanas de trabajo a dedicación completa. No se basan en la disponibilidad real de Manuel ni en tiempos medidos. Se revisan en H1, cuando se conozcan el tiempo por análisis y el ruido. Los plazos de revisión de Israel no están incluidos.

### Esfuerzo por fase

| Fase | Mínimo | Añadido para el Objetivo | Qué pesa más |
|---|---|---|---|
| 0 · Correcciones y puesta a punto | 1 a 1.5 | — | La campaña de cálculo y esperar la revisión |
| 1 · Optimización | 3.5 a 4 | 1.5 a 2 | F1-T5, y el cálculo de F1-T1 |
| 2 · Generalización | 4 a 5 | 3 | Integrar la grieta de varios tramos; preparar modelos nuevos |
| 3 · Crecimiento | 3.5 | 2.5 a 3 | Número de análisis; comparación con Abaqus |
| 4 · Forma de la grieta | 3.5 a 4 | 2 | Poner en marcha *phase field* |
| Memoria | 3 a 4 | — | Se alimenta de las notas de cada tarea |

La Fase 0 ampliada apenas cambia el total: F0-T4 sale de F2-T1 y el cálculo de F1-T1 se adelanta. Lo nuevo, la campaña de cálculo y la documentación, suma como mucho media semana.

### Tres recorridos

| Recorrido | Contenido | Semanas, sin la memoria |
|---|---|---|
| **Completo en Mínimo** | Las cuatro fases en su nivel Mínimo | 15 a 17 |
| **Propuesto** | Objetivo en las fases 1 y 2; Mínimo en las fases 3 y 4 | 20 a 22 |
| **Todo el Objetivo** | Las cuatro fases en su nivel Objetivo | 24 a 27 |

La hoja de ruta completa en nivel Objetivo supone, con estas estimaciones, unas 25 semanas a dedicación completa sin contar la memoria. Si eso excede el tiempo del TFM, los niveles permiten decidir con Israel dónde profundizar. El recorrido propuesto asegura las dos primeras fases, que son la base de las otras dos y las que más mejoran la librería, y llega al final de la hoja de ruta con un resultado en cada punto.

### Recorrido propuesto, por semanas

| Bloque | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | 11–12 | 13–14 | 15–16 | 17–18 | 19–20 | 21–22 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Fase 0 y campaña con licencia | ■ | | | | | | | | | | |
| Fase 1 · Mínimo | ■ | ■ | ■ | | | | | | | | |
| Fase 1 · Objetivo | | | ■ | ■ | | | | | | | |
| Fase 2 · Mínimo | | | | ■ | ■ | ■ | | | | | |
| Fase 2 · Objetivo | | | | | | ■ | ■ | | | | |
| Fase 3 · Mínimo | | | | | | | ■ | ■ | ■ | | |
| Fase 4 · entorno y *phase field* de referencia | □ | | | | □ | □ | □ | | | | |
| Fase 4 · Mínimo | | | | | | | | | ■ | ■ | ■ |
| Notas para la memoria | □ | □ | □ | □ | □ | □ | □ | □ | □ | □ | □ |

■ trabajo principal · □ trabajo en paralelo o de fondo

Las semanas 1 y 2 coinciden con la ventana de licencia. El barrido de F1-T1 se hace en ellas, aunque la programación de la Fase 1 siga después.

## 5. Puntos de decisión

La última columna dice qué se hace si la decisión depende de una respuesta y la respuesta no llega: ninguna detiene el trabajo. Un guion indica que no depende de una respuesta: lo decide una medida o una prueba.

| # | Cuándo | Pregunta | Si la respuesta es sí | Si es no | Si no hay respuesta |
|---|---|---|---|---|---|
| P1 | F0-T1 | ¿Se recuperan los arreglos de robustez y los aprueba Israel? | Se sigue sobre `main` | Se rehace lo que pida. Si no se recuperan, F0-T4 adelanta el dominio XFEM y el módulo de dobles en `test/`, el criterio tensional va a F1-T4 y los otros dos (caché y rutas) a F2-T1 | La Fase 1 avanza en su rama; F0-T4 adelanta dominio XFEM y dobles en `test/` |
| P2 | F1-T1 | ¿Es el ruido de $t_{EC}$ menor que la tolerancia deseada en carga? | Tolerancias finas; el estudio del gradiente tiene sentido | La tolerancia es la resolución medida y `'crossing'` lleva un margen de ruido. Se discute D3. En un modelo plano Abaqus no ofrece otro enriquecimiento de punta: la alternativa es una malla conforme con liberación de nodos, usada como referencia | Se sigue con XFEM, con margen de ruido y la resolución anotada |
| P3 | F1-T8 | ¿Coincide alguna estimación de $G$ con la pendiente medida? | Se evalúa en un prototipo de estudio frente a `'crossing'` contando **todos** los análisis en Abaqus (incluidos los de $G$) a igualdad de precisión (sin añadir otra bandera pública en Fase 1 salvo decisión posterior con Israel) | Se documenta y se cierra. La estrategia determinista principal (`'crossing'`) no cambia | — |
| P4 | F1-T10 | ¿Cumple `'crossing'` los criterios en Abaqus? | Se propone cambiar el valor por defecto (D1) | Sigue `'bayesian'` por defecto y se analiza el fallo | Sigue `'bayesian'` por defecto. La estrategia nueva queda disponible con la bandera |
| P5 | F2-T2 | ¿Se retoma la rama de Israel? Hoy no se puede importar: Python 3 falla antes por importaciones con asterisco locales (`SyntaxError`), `FFM_Crack` da `NameError` al evaluarse aislada y dos funciones usan la definición antigua ([04](04-fase2-generalizacion.md), apartado 9.2) | Se integra, corrigiendo antes esos fallos | Se reescribe sobre `main` conservando su diseño | Se reescribe sobre `main` conservando su diseño |
| P6 | F2-T6 | ¿Admite Abaqus dos grietas XFEM en el mismo modelo como se espera? | Comparación de topologías en un solo modelo | Si fallan característica común y conjuntos disjuntos en la misma instancia: bajo tracción simétrica se compara media placa (par) frente a placa completa (una grieta) declarando no verificada la equivalencia en placa completa; sin simetría, malla conforme para dos grietas o no resuelto | — |
| P7 | F3-T1 | ¿Son aditivas las energías entre estados con grieta? | Se construye el bucle | Se depura con las pruebas mínimas de F2-T2 (quiebros en aristas o de una pieza). Si sigue fallando, **no se cierran H6 ni la comparación de historia de H7** (HI5 sin contrastar en esa parte); si hay energías de corte simple o una $J$ independiente, se conservan sólo el diagnóstico de estabilidad de iniciación y la prueba de disparo con VCCT (sin referencia independiente, VCCT queda como curva descriptiva) | — |
| P8 | F4-T1 | ¿Hay compilador Fortran enlazado con Abaqus? | Vía Abaqus | Vía externa con FEniCSx. Si tampoco es posible, se aplica lo dicho en P9 | — |
| P9 | F4-T3 | ¿Es fiable el *phase field* de referencia? | Estrategia secuencial completa | Registrar qué comprobación falló y probar la variante corregida u otra vía disponible manteniendo la reducción de tensión plana. Sólo si ninguna vía pasa F4-T3, reducir a trayectorias de tensiones principales (sin H8), acordándolo con Israel | Se trabaja con las tensiones principales mientras se acuerda |
| P10 | F0-T6 | ¿Se renueva la licencia de Abaqus antes del 16 de diciembre? | El plan sigue igual | Prioridades de F0-T6, edición de aprendizaje para modelos pequeños y equipos del grupo. Las validaciones N3 y N4 quedan pendientes y se recalcula el calendario | Se actúa como si no |

## 6. Registro de riesgos

La probabilidad y el impacto son una valoración cualitativa de quien redacta el plan.

| # | Riesgo | Fase | Prob. | Impacto | Señal de alerta | Mitigación |
|---|---|---|---|---|---|---|
| RI1 | El ruido de $t_{EC}$ es mayor de lo esperado | 1, 3 | Media | Alto | Escalones visibles en el barrido fino de F1-T1 | Medir antes de invertir. Métodos de intervalo. Tolerancia ligada a la resolución. Margen de ruido no nulo si el escalonado es en diente de sierra: sin él, el mínimo sale sesgado hacia abajo ([Anexo A](anexos/A-benchmark-semianalitico.md)) |
| RI2 | La revisión de un pull request se alarga | 0, 2, 3 | Media | Medio | Pull requests abiertos sin respuesta | Pull requests pequeños. Trabajo en paralelo que no dependa de esa revisión |
| RI3 | El tiempo de cálculo por análisis limita lo que se puede estudiar | Todas | Media | Alto | Tiempo por análisis alto en F0-T2 | Caché y traza. Bancos sin Abaqus. Presupuesto explícito. Mallas más gruesas para explorar. La caducidad de la licencia es otro riesgo, RI17 |
| RI4 | Regresión en los ejemplos al tocar el núcleo | 2, 3 | Media | Alto | El ejemplo 1 deja de dar `3.9020` | Constructor compatible. N1 y N3 en cada pull request |
| RI5 | La compatibilidad con Python 2.7 no se puede comprobar | Todas | Alta | Medio | Sólo hay Abaqus 2024 | Lista de comprobación. Python 2.7 aparte para N1. Preguntar a Israel |
| RI6 | El alcance supera el tiempo del TFM | Todas | Alta | Alto | Retraso en H2 o H4 | Tres niveles por fase. Orden de recorte del apartado 7 |
| RI7 | La grieta XFEM de varios tramos, o dos grietas, no se comportan como se espera | 2, 3, 4 | Media | Alto | Fallan las pruebas de tramos colineales o de aditividad | Probarlo antes de construir encima. Conjuntos disjuntos en la misma instancia; bajo tracción simétrica, comparar media placa frente a placa completa; sin simetría, malla conforme |
| RI8 | $l_c$ muy pequeña en entallas | 2 | Media | Medio | El resultado cambia con la malla | Refinamiento local. Contraste con la fórmula cerrada |
| RI9 | $G$ estimada con ruido | 3 | Media | Medio | Clasificación de estabilidad que cambia con el incremento | Incrementos no menores que la resolución. Regresión con varios puntos. Referencia con integral $J$ |
| RI10 | No hay compilador Fortran | 4 | Media | Medio | Falla `abaqus verify -user_std` | Vía externa. Si tampoco es posible, alcance reducido a las tensiones principales, a acordar con Israel |
| RI11 | $\ell$ no es pequeña frente al concentrador | 4 | Alta | Medio | La trayectoria cambia con $\ell$ | Es el estudio de F4-T7. PF-CZM como alternativa |
| RI12 | Un valor de la literatura está mal transcrito | N5 | Alta | Medio | Un valor externo usado sin su fila cerrada en el registro de M-T1 | Cotejar con la fuente original antes de usarlo: tarea M-T1 de [11](11-memoria-y-defensa.md). Ya ha ocurrido dos veces en el Anexo A: la fórmula de $F$ se apartaba hasta un 2.1 % de la tabla de Newman, y a la corrección de ancho finito le faltaba un factor |
| RI13 | Dos sesiones o herramientas trabajan a la vez sobre la misma copia | Todas | Media | Medio | Cambios o archivos de bloqueo inesperados | Una rama por tarea. Copias limpias de los ejemplos. No lanzar dos ejecuciones en la misma carpeta |
| RI14 | Estado oculto en Abaqus/CAE | Todas | Media | Bajo | Un cambio de código no tiene efecto | Ejecución por lotes. Reiniciar tras editar `src/` |
| RI15 | Una decisión de diseño sin respuesta de Israel bloquea una tarea | Todas | Media | Medio | Preguntas sin respuesta en los issues | Preguntar al principio de cada fase. Opción por defecto en cada punto de decisión (apartado 5) |
| RI16 | La aportación de la Fase 4 se presenta como más nueva de lo que es | 4 | Media | Medio | Una frase de novedad sin sus antecedentes al lado | La aportación AP3 de [00](00-contexto-y-alcance.md) cita los trabajos que ya combinan daño regularizado y criterio acoplado. Preguntarlo a Israel. Repasar la bibliografía antes de escribir el capítulo |
| RI17 | La licencia de Abaqus caduca antes de terminar el trabajo que la necesita | Todas | Alta | Alto | Caducidad hacia el 16 de diciembre de 2026 | Campaña F0-T6. Pedir la renovación. Exportar los resultados a texto. Edición de aprendizaje para modelos pequeños |
| RI18 | Pérdida del commit original `66ec51b` | 0 | Cerrado | Medio | Se pierde la referencia local | El commit se conserva en `rescate-66ec51b` y sus arreglos se recuperaron en el PR #22 |
| RI19 | $RE$ incorrecto por mezclar nodos de instancias distintas o perder un nodo físico al excluir geometrías auxiliares | 2, 3, 4 | Media | Alto | Etiquetas compartidas, piezas físicas llamadas `Crack-*` o instancias auxiliares que cambian entre referencia y candidata | F0-T4 filtra por claves físicas activas, F2-T2 identifica las auxiliares por su función y F3-T1 contrasta $RE$ con el balance independiente entre estados con grieta |
| RI20 | El código no admite cargas aplicadas: la lectura de `NFORC` da error, y la reacción se cuenta dos veces en nodos con carga y desplazamiento impuesto | 2 | Alta | Medio | El primer modelo con fuerzas o presiones | F0-T4 corrige la lectura. F2-T1 lo valida con una fuerza y una presión |
| RI21 | El campo junto a la punta XFEM no es singular | 3 | Alta | Medio | El factor tensional de incrementos pequeños cambia con la malla | Regla de exclusión, paso mínimo y condición sobre el tamaño de elemento de la [Fase 3](05-fase3-crecimiento-de-grieta.md), apartado 4.2 |
| RI22 | Un valle estrecho de $t_{EC}$, o un segundo cruce, queda entre dos puntos del barrido inicial | 1 | Baja | Medio | El resultado de `'crossing'` queda por encima del menor valor del barrido de F1-T1, o la brecha global queda abierta | Puntos de barrido configurables. Cotas informadas con el tramo que cubren. Cota por celdas si se pide ([03](03-fase1-optimizacion.md), apartado 7) |
| RI23 | La búsqueda con varios parámetros gasta demasiados análisis | 2 | Media | Medio | El presupuesto se agota antes de cumplir la tolerancia del ángulo | Filtro con $t_{SC}$, poda entre ángulos, presupuesto común y caché ([04](04-fase2-generalizacion.md), apartado 9.3) |
| RI24 | Un análisis incompleto, o un ODB de otra versión del modelo, se lee como bueno | Todas | Media | Alto | Un factor que no cambia al cambiar el modelo. Un `.sta` sin la línea de fin | Comprobar el fin de cada análisis y la huella del modelo sin grieta: F0-T1 y F2-T1 |
| RI25 | La energía artificial de los elementos de integración reducida no es despreciable frente a $RE$ | 1, 3 | Baja | Medio | El cambio de `ALLAE` entre los dos análisis no es pequeño frente a $RE$ | Leer `ALLAE` de los ODB archivados. Energía por dos vías ([07](07-validacion-y-pruebas.md), apartado 7.1) |
| RI26 | La comparación con XFEM-VCCT de Abaqus no converge | 3 | Media | Bajo | El análisis se detiene antes de propagar | Control por desplazamiento, tolerancia de crecimiento inestable y estabilización acotada. Es de nivel Objetivo |
| RI27 | La parada cuasiestática de un tramo inestable se lee como una predicción | 3, 4 | Media | Medio | Una longitud de parada citada sin su cota | Informar el candidato cuasiestático y la cota superior por balance de energía. Declarar la limitación |
| RI28 | El código de *phase field* de terceros falla en tensión plana | 4 | Alta | Alto | Confirmado leyendo el código en variantes concretas (`UMATs.f` y separaciones de energía en `UMATg.f`; no es un fallo medido de todas las variantes) ([06](06-fase4-phase-field.md), apartado 8.2) | Comprobaciones de F4-T3 antes de usarlo; corregir el código o cambiar de vía manteniendo la misma reducción plana (cambiar sólo *phase field* a deformación plana no valida el mismo problema) |
| RI29 | La trayectoria extraída es ambigua, o incluye propagación posterior al inicio | 4 | Media | Medio | La trayectoria cambia con el umbral o con el estado de carga | Guardar todas las candidatas, evaluar prefijos y añadir siempre las rectas. Estudio de F4-T7 |

Los riesgos RI22 a RI29 estaban en los documentos de fase y no en este registro, o salieron de la revisión del 8 de diciembre ([Anexo C](anexos/C-revisiones-8-diciembre.md)).

El riesgo RI13 no es teórico: mientras se redactaba este plan, otra sesión confirmó y publicó el commit `66ec51b` en la misma copia de trabajo, y esa misma tarde se retiró. La regla 5 de `AGENTS.md`, añadida ese día, obliga a confirmar la rama antes de empezar.

## 7. Qué recortar si falta tiempo

En este orden:

1. Las ampliaciones de todas las fases.
2. F1-T9 (`'bayesian_composite'`, ya desplazada a ampliación / trabajo futuro). `'crossing'` (con modos monótono y no monótono) y el respaldo `'bayesian'` cubren 1D, y `'nested'` cubre las dos búsquedas de 2 parámetros de la Fase 2.
3. F3-T8, la dirección de crecimiento libre.
4. F2-T5, F2-T6 y los casos de validación de nivel Objetivo de F2-T7 que no usen datos del grupo.
5. F4-T6, F4-T7 y la parte de nivel Objetivo de F4-T4 y F4-T5. La Fase 4 se cierra con la trayectoria por tensiones principales y la dirección inicial de *phase field*.
6. F3-T4 y F3-T6. La Fase 3 se cierra con el diagnóstico de estabilidad y el bucle en dirección fija.
7. F1-T8, el estudio del gradiente, y las placas de PMMA de F2-T7. Son lo último que se recorta del nivel Objetivo: el primero responde a una pregunta de la hoja de ruta y las segundas son los únicos datos de ensayo del grupo.

Lo que no se recorta: F1-T1, la bandera con su respaldo, las pruebas N1 y la documentación de lo que se entregue. El nivel Mínimo de una fase sólo se recorta de acuerdo con Israel.

Cada recorte se anota en la memoria como limitación. Las respuestas previstas para el tribunal que dependen de una tarea recortable tienen su versión sin ella en [11](11-memoria-y-defensa.md), apartado 6.

## 8. Seguimiento

| Qué | Dónde | Cuándo |
|---|---|---|
| Discusión de enfoque | Un issue por fase | Al empezar la fase |
| Cambios de código | Un pull request por tarea o grupo coherente | Al terminar cada tarea |
| Decisiones tomadas | En el issue de la fase y en este plan | Cuando se acuerdan |
| Valores de referencia nuevos | `AGENTS.md`, sección 12 | En el pull request que los produce |
| Paquete de reproducibilidad | Traza, datos de campo y script de cada resultado que entre en la memoria | Con el resultado, no al final |
| Fuentes cotejadas | Registro de la tarea M-T1, en [11](11-memoria-y-defensa.md) | Antes de usar un valor como referencia |
| Estado del plan | [README](README.md) de esta carpeta | En cada hito |

Este plan es un documento local. Si se decide compartirlo con Israel, lo natural es enlazarlo desde los issues o subirlo en una rama propia. Esa decisión es de Manuel.
