# Plan de trabajo del TFM sobre FFMcracking

> **Estado.** Plan local del TFM redactado el 4 de diciembre de 2026. La carpeta `planning/` está excluida por `.gitignore`. Las consultas se publicaron el día 10 y el PR de robustez #22 sigue abierto. El [registro de issues](09-issues-propuestos.md) recoge su estado.
>
> **Revisión del 13 de diciembre.** Israel aprobó la corrección del #17 y señaló que hay que excluir del trabajo de Betti las instancias auxiliares de geometría XFEM cuando ya hay grietas. El plan identifica esas instancias por su función y conserva las piezas físicas que tengan nombres similares. [F0-T4](02b-fase0-correcciones.md#5-f0-t4-nodos-de-contorno-por-instancia-y-etiqueta) fija la extracción, [Fase 2](04-fase2-generalizacion.md#92-decisiones) separa dominio sólido y geometría auxiliar, y [F3-T1](05-fase3-crecimiento-de-grieta.md#f3-t1-estado-de-referencia-con-grieta) comprueba el balance entre dos estados con grieta.
>
> **Revisión del 8 de diciembre.** Se aplicaron las correcciones 29 a 47 y se completaron las rondas 2 a 4 (incluida la de confirmación), contrastando contratos, fórmulas, scripts y coherencia entre documentos. Todo está registrado en el [Anexo C](anexos/C-revisiones-8-diciembre.md).
>
> **Revisión del 7 de diciembre.** Se aplicaron las 28 correcciones de [`correcciones-planning.md`](correcciones-planning.md), algunas con cambios. Para confirmarlas se hicieron, a petición expresa de Manuel, tres comprobaciones en Abaqus 2024: lectura de copias de los ODB del ejemplo 1 y tres análisis de un modelo mínimo. No se han ejecutado los ejemplos ni las pruebas del repositorio. Qué se comprobó y dónde quedó cada corrección está en el [Anexo B](anexos/B-comprobaciones-7-diciembre.md).

Plan para ejecutar la hoja de ruta de cuatro puntos acordada con Israel G. García: optimización, generalización, crecimiento de grieta y predicción de la forma de la grieta con *phase field*. Cada punto tiene su documento, con la teoría, las fuentes, el diseño y las tareas paso a paso.

## Resumen

| Fase | Qué se propone | Idea central | Documento |
|---|---|---|---|
| **0 · Correcciones y puesta a punto** | Recuperar los arreglos de robustez que se retiraron, identificar los nodos por instancia, corregir la lectura de `NFORC` y la documentación, medir el entorno y aprovechar la licencia de Abaqus antes de que caduque | Empezar sin los defectos conocidos en el ámbito cubierto y con los datos de Abaqus ya obtenidos | [02b](02b-fase0-correcciones.md) |
| **1 · Optimización** | Un módulo de configuración con la bandera `OPTIMIZER`. Una estrategia nueva, `'crossing'`. La optimización bayesiana actual queda intacta como estrategia `'bayesian'` y como respaldo automático | El criterio tensional se conoce entero con un solo análisis y, en su forma puntual, no decrece con la longitud. Eso permite descartar sin calcular todo lo que queda a la derecha de un punto donde ya manda la tensión, acotar el error de la carga y convertir el problema en buscar una raíz | [03](03-fase1-optimizacion.md) |
| **2 · Generalización** | Grieta definida por tramos y por familias con inicio, ángulo y longitud. Criterios intercambiables. Núcleo válido para modelos 2D generales | Lo que distingue a una geometría de otra es cómo crecen la tensión y la energía para grietas cortas | [04](04-fase2-generalizacion.md) |
| **3 · Crecimiento** | Un bucle propio sobre FFMcracking. La propagación de Abaqus se usa como comparación | El criterio acoplado aplicado a una grieta que ya existe da Griffith cuando el avance es continuo y un nuevo salto cuando no lo es | [05](05-fase3-crecimiento-de-grieta.md) |
| **4 · Forma de la grieta** | *Phase field* propone la trayectoria y el criterio acoplado decide la carga y el salto | Separar la forma, que *phase field* da sin que nadie la imponga, de la carga, que el criterio acoplado calcula con resistencia y tenacidad independientes | [06](06-fase4-phase-field.md) |

```mermaid
flowchart LR
    F0["Fase 0<br/>Correcciones y<br/>puesta a punto"] --> F1["Fase 1<br/>Optimización<br/>bandera + 'crossing' + respaldo"]
    F1 --> F2["Fase 2<br/>Generalización<br/>tramos, ángulo, criterios"]
    F2 --> F3["Fase 3<br/>Crecimiento<br/>bucle incremental"]
    F2 --> F4["Fase 4<br/>Forma de la grieta<br/>phase field + criterio acoplado"]
    F1 -.->|"minimize_cc se reutiliza"| F3
    F1 -.->|"minimize_cc se reutiliza"| F4
    F3 -.->|"ampliación: FFM inicia,<br/>phase field propaga"| F4
```

## Qué se ha averiguado al preparar el plan

Los hallazgos 1 a 10 salen de un modelo semianalítico, de la lectura del código o de la documentación. El 11 lo comunicó la sesión del 4 de diciembre. Los 12 a 16 son de la revisión del 7 de diciembre; los 12 a 14 se midieron en Abaqus ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)). Los 17 a 30 salen de las revisiones del 8 de diciembre, de leer el código, las fuentes y el propio plan ([Anexo C](anexos/C-revisiones-8-diciembre.md)).

| # | Hallazgo | Consecuencia | Dónde |
|---|---|---|---|
| 1 | Un modelo cerrado de la placa con taladro da un mínimo de 3.753 en $l=2.02$. Su $t_{CC}$ queda entre un 0.35 % y un 0.40 % de Abaqus en tres longitudes (con la rama tensional confirmada directamente en $L=3.5$), y en energía liberada un 0.78 % en $L=3.5$, única medida | Sirve como referencia aproximada y como banco de pruebas de optimizadores. No sustituye a la medida de la energía en Abaqus: eso lo hace F1-T1 | [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 2 | Las dos ejecuciones documentadas del ejemplo 2, con los mismos datos, difieren un 0.7 % en carga y un 7 % en la longitud devuelta. La del 4 de diciembre quedó al menos un 0.738 % por encima del mínimo. Comparadas con el modelo, las dos parecen estar sobre la rama tensional | Ninguna está contrastada como mínimo. Es el punto de partida de la Fase 1 | [Anexo A](anexos/A-benchmark-semianalitico.md), [03](03-fase1-optimizacion.md) |
| 3 | En el modelo, el mínimo está en el cruce de las dos curvas, con pendientes de signo opuesto | Es un pico. Explica por qué falla un método de gradiente aplicado directamente | [01](01-fundamentos-comunes.md) |
| 4 | En el modelo, la estrategia propuesta necesita 8 análisis con grieta, 7 de ellos para localizar el cruce. El optimizador actual usa 15 | La ventaja está en el número de análisis, el determinismo y el criterio de parada, más que en la precisión | [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 5 | La derivada de la energía respecto de la longitud es la tasa de liberación de energía en la punta. Según su documentación, Abaqus sólo calcula integrales de contorno con XFEM en 3D | El gradiente existe, pero en el modelo 2D no se obtiene directamente. Se estudia; no es requisito | [03](03-fase1-optimizacion.md) |
| 6 | En el modelo, a la carga de iniciación la tasa de liberación de energía tras el salto supera a la tenacidad en un 46 % | Indica que un avance infinitesimal adicional reduce la energía a esa carga. El avance y la posible parada se estudian en la Fase 3 | [05](05-fase3-crecimiento-de-grieta.md) |
| 7 | La longitud de *phase field* que reproduce $\sigma_c$ sería 2.14 mm o 0.60 mm, frente a un taladro de radio 1 mm | No es pequeña. La sensibilidad a esa longitud es el estudio central de la Fase 4 | [06](06-fase4-phase-field.md) |
| 8 | El artículo de FFMcracking anticipa parte de la hoja de ruta. El optimizador alternativo y el uso de *phase field* para proponer trayectorias se acordaron después con Israel | Distingue el trabajo futuro ya publicado de las ampliaciones del TFM | [00](00-contexto-y-alcance.md) |
| 9 | Los arreglos de robustez del commit `66ec51b` se retiraron el 4 de diciembre y se recuperaron en `fix/core-robustness-f0-t1`. `main` está pendiente de la revisión del PR #22 | La validación de F0-T4 con dos instancias necesita el arreglo del dominio XFEM del PR #22 o su equivalente | [02b](02b-fase0-correcciones.md) |
| 10 | Los nodos de contorno se identifican sólo por su etiqueta, que se repite entre instancias | Con varias instancias, $RE$ puede salir mal sin aviso. Se adelanta de la Fase 2 a la Fase 0 | [02b](02b-fase0-correcciones.md) |
| 11 | La licencia educativa de Abaqus caduca hacia el 16 de diciembre | El barrido de F1-T1 y la verificación de subrutinas se adelantan a una campaña de cálculo | [02b](02b-fase0-correcciones.md) |
| 12 | En el ejemplo 1 manda la tensión. El factor tensional leído de su ODB es exactamente el valor de referencia, 3.9020. Con la energía de deformación `ALLSE`, el factor energético es 3.2754 | El valor de referencia del ejemplo 1 comprueba la extracción de tensiones, no la energía. Hay ya una referencia de Abaqus para la energía, $RE(3.5)=0.1305$, condicionada a comprobar la energía artificial de los elementos | [07](07-validacion-y-pruebas.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 13 | La lectura con `.data` falla cuando Abaqus guarda `NFORC` en doble precisión. El modelo mínimo también detectó el doble cómputo en un nodo con fuerza aplicada y desplazamiento impuesto | F0-T4 define cómo leer la precisión, identificar los nodos y sumar cada contribución una sola vez | [02b](02b-fase0-correcciones.md) |
| 14 | En un modelo mínimo, Abaqus marca como totalmente agrietado el elemento que contiene la punta de la grieta XFEM. Es un indicador, en una sola posición de la punta | Es compatible con la hipótesis del escalonado de la energía; no la demuestra. Con el código actual sería un diente de sierra, que sesga el mínimo hacia abajo si no se usa un margen de ruido | [Anexo A](anexos/A-benchmark-semianalitico.md), [03](03-fase1-optimizacion.md) |
| 15 | La fórmula del factor de intensidad de tensiones del Anexo A, escrita de memoria, se apartaba hasta un 2.1 % de la tabla de Newman (1971) | El modelo usa ahora la tabla, y todas sus cifras han cambiado. Los valores tomados de la literatura hay que cotejarlos: tarea M-T1 | [Anexo A](anexos/A-benchmark-semianalitico.md), [11](11-memoria-y-defensa.md) |
| 16 | La rama `5-calculate-advancing-cracks` no se puede importar tal como está | Se propone rehacer la grieta de varios tramos sobre `main`, conservando el diseño de la rama. Lo decide Israel (P5) | [04](04-fase2-generalizacion.md) |
| 17 | El análisis sin grieta sólo se crea dentro de la función que lanza también el análisis con grieta, y cada evaluación vuelve a muestrear las tensiones | En una carpeta limpia no hay de dónde leer el perfil de tensiones antes de la primera evaluación, y habría dos valores de $t_{SC}$ para la misma longitud. Hace falta una función de arranque y una sola fuente de $t_{SC}$ | [02](02-arquitectura-y-configuracion.md), [03](03-fase1-optimizacion.md) |
| 18 | Las tensiones se leen sin fijar paso ni frame; la energía sí los fija | En un modelo con varios pasos, los dos factores pueden salir de estados distintos sin aviso. Los ejemplos tienen un solo paso y no lo delatan | [04](04-fase2-generalizacion.md) |
| 19 | La energía sólo suma el trabajo de las fuerzas en $x$ y en $y$, y la fuerza de un nodo sin elementos sale nula | Los modelos accionados desde un punto de referencia, con una fuerza o con un momento, no están cubiertos. F0-T4 los detecta y los rechaza | [02b](02b-fase0-correcciones.md) |
| 20 | A la corrección de ancho finito del modelo le faltaba un factor. Con los dos queda a menos del 1 % de otra tabla de Newman (1971), dentro de su rango; con uno, entre un 2.7 % y un 4.3 % por debajo | Las cifras del modelo han cambiado por segunda vez: de 3.760 en $l=2.05$ a 3.753 en $l=2.02$ | [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 21 | Los primeros casos adversos del prototipo de `'crossing'` mostraron un bucle en un extremo, una brecha negativa, un valle omitido y un candidato infinito devuelto cuando todos eran infinitos. La segunda ronda amplió los casos de ruido, caché y presupuesto | El prototipo y el pseudocódigo explicitan la parada y el alcance de las brechas. La cota por celdas cubre todo el intervalo si las energías liberada y disipada no decrecen | [03](03-fase1-optimizacion.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 22 | El commit retirado `66ec51b`, leído línea a línea, tiene límites que la validación del día 4 no tocó: rutas relativas, análisis con grieta sin comprobar y dominio XFEM con todas las instancias | No invalidan los arreglos. Se anotan en el borrador del pull request y se resuelven en F2-T1 y F2-T2 | [02b](02b-fase0-correcciones.md), [09](09-issues-propuestos.md) |
| 23 | El par simétrico da menor carga de iniciación en los casos de Sapora y coautores para un taladro a tracción. La media placa de los ejemplos representa ese par | En la placa finita con desplazamiento impuesto, la comparación de topologías sigue siendo una hipótesis de F2-T6 | [04](04-fase2-generalizacion.md) |
| 24 | El código público de *phase field* previsto para la vía Abaqus (`UMATg.f`) usa $\varepsilon_{33}=0$ y constantes 3D en `KDriFor` para tensiones planas incluso en modo híbrido (`+16.1 %`/`+48.2 %` en Amor y `+29.1 %`/`+96.1 %` en Miehe), y en `kflagH=2` pierde el cortante y llama a `KStiffMat` antes de actualizar la deformación (leído en el código, no ejecutado) | Sólo la opción sin separación (`kflagD=0, kflagH=1`) es correcta en tensión plana antes de corregir `KDriFor`; cualquier variante pasa F4-T3 antes de usarse | [06](06-fase4-phase-field.md) |
| 25 | En las placas de PMMA del grupo, la propia tesis dice que el criterio acoplado lineal, con las propiedades de ensayos normalizados, no ajusta bien las cargas de rotura. Los tamaños que citaba el plan eran diámetros, no radios | El caso sirve para reproducir las predicciones de la tesis, no como validación independiente | [04](04-fase2-generalizacion.md) |
| 26 | La búsqueda por cruce usa ocho análisis con el modelo suave. La brecha global inicial es del 58 % en relación con la cota inferior. El refinamiento baja esa brecha al 1 % con 19 análisis y al 0.1 % con 27 | El coste de aproximar el cruce y el de acotar todo el intervalo se informan por separado | [03](03-fase1-optimizacion.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 27 | En el modelo sintético de diente de sierra, un margen local depende de la longitud. El margen fijo de 0.02 se ensayó como aproximación | F1-T1 debe medir la magnitud y el alcance del ruido antes de fijar el margen de Abaqus | [03](03-fase1-optimizacion.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 28 | Con cinco elementos por longitud interna, la medida normal a la trayectoria requiere aproximadamente 0.5 en la malla del ejemplo. Con 0.4 hay 36 elementos de la banda que incumplen el criterio | La resolución de *phase field* se comprueba en la dirección normal y se vuelve a medir para otra trayectoria o malla | [06](06-fase4-phase-field.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 29 | El ejemplo público de AbaFracCC crea y malla un modelo conforme con costura por longitud. En total ejecuta 60 análisis | Es una referencia para comparar el coste del barrido con XFEM y con otras estrategias de búsqueda | [03](03-fase1-optimizacion.md), [10](10-referencias.md#jimenezalfaro2026) |
| 30 | Ya hay procedimientos que aplican el criterio acoplado a trayectorias de tensiones principales. En 2022 también se sugirió empezar por *phase field* si se ignora la trayectoria | El TFM propone implementar y comparar la evaluación con XFEM sin cohesión de los prefijos de la trayectoria de *phase field* | [00](00-contexto-y-alcance.md), [06](06-fase4-phase-field.md) |

## Documentos

| # | Documento | Contenido |
|---|---|---|
| 00 | [Contexto y alcance](00-contexto-y-alcance.md) | Origen del plan, estado del repositorio, restricciones, supuestos, decisiones abiertas y planteamiento académico del TFM |
| 01 | [Fundamentos comunes](01-fundamentos-comunes.md) | Notación, criterio acoplado, energía liberada, dónde cae el mínimo, qué pasa tras el salto |
| 02 | [Arquitectura y configuración](02-arquitectura-y-configuracion.md) | Arquitectura actual y objetivo (subesquemas `1A`–`1D` y `2A`–`2I`), módulos, `modConfig.py`, contratos de datos, compatibilidad, mapa de impacto |
| 02b | [Fase 0 — Correcciones y puesta a punto](02b-fase0-correcciones.md) | Qué pasó el 4 de diciembre, arreglos que hay que recuperar, nodos por instancia, documentación, campaña de cálculo antes de que caduque la licencia, tareas F0 |
| 03 | [Fase 1 — Optimización](03-fase1-optimizacion.md) | Por qué fallan los gradientes, estructura del problema, métodos, estrategia `'crossing'`, tareas F1 |
| 04 | [Fase 2 — Generalización](04-fase2-generalizacion.md) | Conceptos por tipo de concentrador y de grieta, variantes de los criterios, diseño, tareas F2, catálogo de validación |
| 05 | [Fase 3 — Crecimiento de la grieta](05-fase3-crecimiento-de-grieta.md) | Teoría, qué se programa y qué se reutiliza, algoritmo, comparación con Abaqus, tareas F3 |
| 06 | [Fase 4 — *Phase field*](06-fase4-phase-field.md) | Teoría de *phase field*, relación con el criterio acoplado, estrategias de acoplamiento, implementación, tareas F4 *(complemento opcional de forma de grietas, diferido al final del proyecto)* |
| 07 | [Validación y pruebas](07-validacion-y-pruebas.md) | Niveles de comprobación, valores de referencia, invariantes, convergencia de malla |
| 08 | [Cronograma, hitos y riesgos](08-cronograma-hitos-y-riesgos.md) | Resumen de la Fase 0, dependencias, hitos, calendario orientativo, puntos de decisión, riesgos |
| 09 | [Issues propuestos](09-issues-propuestos.md) | Borradores en inglés para discutir cada fase con Israel |
| 10 | [Referencias](10-referencias.md) | Las fuentes citadas, agrupadas por tema y con ancla. Los DOI están verificados en Crossref o en doi.org: existen y sus metadatos coinciden. No es una comprobación del contenido |
| 11 | [Memoria y defensa](11-memoria-y-defensa.md) | Estructura de capítulos, qué entregable alimenta cada uno, convenciones de figuras y tablas, cotejo de fuentes, paquete de reproducibilidad y preparación de la defensa. Tareas M |
| A | [Benchmark semianalítico](anexos/A-benchmark-semianalitico.md) | Modelo cerrado de la placa con taladro, comparación de métodos, comprobación del pseudocódigo de `'crossing'` con un prototipo y medida de la malla del ejemplo |
| B | [Comprobaciones del 7 de diciembre](anexos/B-comprobaciones-7-diciembre.md) | Lo que se comprobó en Abaqus, en la documentación y en la literatura al revisar las correcciones, y dónde quedó aplicada cada una |
| C | [Revisiones del 8 de diciembre](anexos/C-revisiones-8-diciembre.md) | Cómo se comprobaron y aplicaron las correcciones 29 a 47, y qué encontró cada ronda de revisión con dos modelos: qué se aceptó, qué se rechazó y por qué |
| — | [`correcciones-planning.md`](correcciones-planning.md) | La lista de correcciones. Las 28 primeras son de Manuel. Las 29 a 47 las añadieron dos revisiones posteriores, la última de GPT-6 Astra. El registro de cómo se aplicó cada una está en los anexos B y C |
| R1–R9 | [Dosieres de investigación](anexos/investigacion/) | Informes completos de la búsqueda bibliográfica, con el nivel de comprobación de cada fuente |

## Cómo leerlo

| Si tienes… | Lee |
|---|---|
| Veinte minutos | Este README, [00](00-contexto-y-alcance.md) y el primer apartado de cada fase |
| Que empezar a trabajar | La Fase 0 en [02b](02b-fase0-correcciones.md) y el plan paso a paso de [03](03-fase1-optimizacion.md) |
| Que hablar con Israel | [09](09-issues-propuestos.md) y las decisiones D1 a D7 de [00](00-contexto-y-alcance.md) |
| Que preparar la memoria | El apartado 10 de [00](00-contexto-y-alcance.md) y [11](11-memoria-y-defensa.md) |
| Dudas sobre una afirmación | El dosier que cita el documento, y la fuente original |

Los diagramas están en Mermaid y las fórmulas en LaTeX. Se ven en GitHub. En VS Code, las fórmulas se ven en la vista previa de Markdown y los diagramas necesitan una extensión de Mermaid.

## Convenciones

| Elemento | Significado |
|---|---|
| `F1-T5` | Tarea 5 de la Fase 1. Cada tarea indica para qué sirve, sus pasos, el entregable, el criterio de aceptación, si necesita Abaqus y si requiere confirmación previa |
| `M-T1` | Tarea 1 de la memoria y la defensa, en [11](11-memoria-y-defensa.md) |
| Mínimo, Objetivo, Ampliación | Niveles de ambición de cada fase. Permiten recortar sin perder coherencia |
| **Requiere confirmación** | El cambio toca lógica compartida y hay que acordarlo antes, según la regla 3 de `AGENTS.md` |
| **Abaqus: sí** | La tarea necesita análisis que lanza Manuel |
| S1–S6 | Supuestos del plan, en [00](00-contexto-y-alcance.md) |
| D1–D7 | Decisiones abiertas, en [00](00-contexto-y-alcance.md) |
| H0–H10 | Hitos, en [08](08-cronograma-hitos-y-riesgos.md) |
| P1–P10 | Puntos de decisión, en [08](08-cronograma-hitos-y-riesgos.md) |
| RI1–RI29 | Riesgos, en [08](08-cronograma-hitos-y-riesgos.md) |
| Q1–Q5, HI1–HI6, OE1–OE6, AP1–AP11 | Preguntas, hipótesis, objetivos y aportaciones del planteamiento académico, en [00](00-contexto-y-alcance.md) |
| N1–N5 | Niveles de comprobación, en [07](07-validacion-y-pruebas.md) |
| R1–R9 | Dosieres de investigación |
| [Autor (año)](10-referencias.md) | Cita con enlace a su entrada en [10](10-referencias.md) |

## Figuras

| Figura | Qué muestra | Se usa en | Script |
|---|---|---|---|
| `cc-curvas-placa-taladro.png` | Curvas de los dos criterios en el ejemplo, con los resultados de Abaqus | 01, Anexo A | `benchmark_semianalitico.py` |
| `g-incremental-vs-diferencial.png` | Tasa de liberación de energía incremental y diferencial a la carga crítica | 05, Anexo A | `benchmark_semianalitico.py` |
| `convergencia-metodos-escalares.png` | Error frente a número de análisis para cuatro métodos | 03, Anexo A | `benchmark_semianalitico.py` |
| `escalonado-sintetico.png` | Efecto hipotético de una longitud de grieta cuantizada por la malla, en diente de sierra y en escalera | Anexo A | `benchmark_semianalitico.py` |
| `escenarios-minimo.png` | Dónde cae el mínimo según la forma de la curva energética | 01 | `figuras_esquematicas.py` |
| `concentradores-exponentes.png` | Tensión y factores críticos según el tipo de concentrador | 04 | `figuras_esquematicas.py` |
| `parametrizacion-grieta.png` | Parámetros de la grieta candidata y topologías | 04 | `figuras_esquematicas.py` |
| `crecimiento-esquema.png` | Salto, tramo inestable, parada y tramo estable | 05 | `figuras_esquematicas.py` |
| `phase-field-perfiles.png` | Perfiles de daño y respuesta homogénea de AT1 y AT2 | 06 | `figuras_esquematicas.py` |
| `phase-field-trayectoria.png` | De la banda de daño a la polilínea y a sus prefijos | 06 | `figuras_esquematicas.py` |

Para regenerarlas, desde la raíz del repositorio:

```text
python planning/anexos/benchmark_semianalitico.py
python planning/anexos/figuras_esquematicas.py
```

Los scripts de cálculo que imprimen tablas y resultados se guardan en `planning/anexos/`. `planning/anexos/prototipo_crossing.py` comprueba el pseudocódigo de la estrategia `'crossing'` e imprime la tabla del apartado A.7 del anexo. `planning/anexos/malla_ejemplo.py` mide la malla del archivo de entrada del ejemplo e imprime la tabla del apartado A.8. `planning/anexos/prueba_crossing.py` contiene los casos aleatorios con solución analítica y la matriz de terminación de la segunda ronda.

El benchmark, las figuras, el prototipo y el guion de prueba usan Python 3, `numpy` y `matplotlib` (el prototipo carga el módulo del benchmark y el guion de prueba carga el prototipo). Sólo `malla_ejemplo.py` usa únicamente Python 3 y `numpy`. No usan Abaqus ni importan nada de `src/`. Si la consola de Windows da un error de codificación, definir antes `PYTHONIOENCODING=utf-8`.

La carpeta `planning/anexos/comprobaciones_abaqus/` es distinta: contiene los dos scripts de las comprobaciones del 7 de diciembre y su salida. Ésos sí necesitan Abaqus, y el segundo llama a funciones de `src/` sin modificarlas. Cómo se lanzan está en el [Anexo B](anexos/B-comprobaciones-7-diciembre.md).

## Cómo se ha hecho

1. Lectura del repositorio: código, wiki, issues, ramas y el archivo de entrada del ejemplo.
2. Nueve búsquedas bibliográficas en paralelo, una de ellas dedicada al grupo de Israel García en la Universidad de Sevilla. Sus informes están en `anexos/investigacion/`.
3. Lectura completa de tres trabajos del grupo en la *Revista Española de Mecánica de la Fractura*, entre ellos el que describe FFMcracking.
4. Un modelo semianalítico del ejemplo, para tener una referencia y un banco de pruebas, y un prototipo que ejercita sobre él el pseudocódigo de la estrategia nueva.
5. Verificación de los 292 DOI de los dosieres en Crossref o en doi.org: que existen y que sus metadatos coinciden. No es una comprobación del contenido ni de los valores numéricos.
6. Una revisión independiente del conjunto en busca de errores de lógica y de diseño.
7. La incorporación del trabajo de otra sesión del 4 de diciembre: arreglos validados en Abaqus, errores pendientes y caducidad de la licencia.
8. La revisión, el 7 de diciembre, de las 28 correcciones propuestas por Manuel. Cada una se contrastó con el código, con el archivo de entrada, con la documentación de Abaqus y con la literatura, y varias con tres comprobaciones en Abaqus. Veintidós se aplicaron como estaban escritas o con ajustes menores y seis con cambios de fondo, porque la comprobación dio otro resultado. Después, una revisión independiente de lo aplicado encontró ocho puntos más, también corregidos. Todo está en el [Anexo B](anexos/B-comprobaciones-7-diciembre.md).
9. Las revisiones del 8 de diciembre: las correcciones 29 a 47 y varias rondas de revisión con dos modelos, GPT-6.2 Astra y Gemini 4 Neon. Cada hallazgo se contrastó con el código, con los scripts o con la fuente antes de aplicarlo. Qué se encontró, qué se aceptó y qué no está en el [Anexo C](anexos/C-revisiones-8-diciembre.md).

## Límites de este plan

- **En Abaqus sólo se han hecho las comprobaciones del 7 de diciembre.** Lectura de los ODB del ejemplo 1 y tres análisis de un modelo mínimo ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)). No se han ejecutado los ejemplos, el barrido de F1-T1 ni ningún caso nuevo. Lo demás que se dice sobre las capacidades de Abaqus procede de su documentación y hay que confirmarlo en la versión instalada.
- **Los números de análisis y el calendario son estimaciones.** Se recalibran cuando la Fase 0 mida el tiempo por análisis y F1-T1 el ruido de la función objetivo.
- **Los valores tomados de la literatura no se han cotejado con el original**, salvo los que indican los anexos [B](anexos/B-comprobaciones-7-diciembre.md) y [C](anexos/C-revisiones-8-diciembre.md). Proceden de los dosieres o los leyó un asistente. Cotejarlos es la tarea M-T1 de [11](11-memoria-y-defensa.md), que lleva la lista con el estado de cada uno.
- **El modelo semianalítico es aproximado.** En $L=3.5$ se pudieron comparar las dos ramas con Abaqus: aproximadamente un 0.4 % en el factor tensional y un 0.8 % en la energía liberada, condicionada a la lectura de `ALLAE`. En las otras dos longitudes observadas sólo se dispone del factor acoplado. El factor de intensidad de tensiones sale de una tabla de Newman (1971) y la corrección de ancho finito de una ecuación de Newman y Raju (1984), las dos leídas en los informes originales. Las dos versiones anteriores del modelo fallaban en alguno de esos dos puntos, y sus cifras han cambiado dos veces.
- **Las rondas de revisión del 8 de diciembre no ejecutaron nada en Abaqus.** Los hechos de su documentación que añadieron los leyó un asistente en los manuales de 2025 y hay que repetirlos contra la versión instalada.
- **El escalonado de la energía por la malla es una hipótesis.** Un modelo mínimo es compatible con ella: Abaqus marca como agrietado el elemento de la punta. Es un indicador en un solo caso, no una medida. F1-T1 la comprueba.
- **La única referencia de Abaqus para la energía es condicionada.** Sale de `ALLSE`, que no incluye la energía artificial de los elementos de integración reducida. Falta leer cuánto cambia `ALLAE` entre los dos análisis.
- **Comprobar un DOI no es comprobar una afirmación.** Antes de citar en la memoria hay que leer la fuente.

## Primeros pasos

1. Leer este README y [00](00-contexto-y-alcance.md), y elegir el recorrido en [08](08-cronograma-hitos-y-riesgos.md).
2. **Hoy.** Proteger el commit `66ec51b` con una etiqueta local y confirmar la fecha de caducidad de la licencia.
3. **F0-T2 y F0-T6, mientras dura la licencia.** Los dos ejemplos con el tiempo por análisis, el barrido de F1-T1, `abaqus verify -user_std` y un ejemplo pequeño de los autores si se elige la vía Abaqus para F4-T1. Orden y calendario en [02b](02b-fase0-correcciones.md).
4. **F0-T1 y F0-T5.** Decidir si se recuperan los arreglos y en qué rama. Pull request a `main` con la documentación corregida. Hay un borrador en [09](09-issues-propuestos.md).
5. **F0-T3.** Preparar la discusión de los borradores 1, 2 y 7. El 1 corresponde a un pull request y depende de la decisión sobre los arreglos. La secuencia de los demás está en [09](09-issues-propuestos.md).
6. **F1-T2.** Empezar por la configuración y preparar las pruebas sin Abaqus. F1-T1 necesita el barrido de Abaqus y F1-T4 lo usa para contrastar el perfil. El estudio opcional F1-T8 sólo emplea Abaqus si pasa su filtro previo. F1-T10 valida las estrategias.

## Estado

- [ ] H0 · Base lista
- [ ] H1 · Función objetivo medida
- [ ] H2 · Optimizador configurable
- [ ] H3 · Decisión D1
- [ ] H4 · Generalización mínima
- [ ] H5 · Generalización objetivo
- [ ] H6 · Crecimiento mínimo
- [ ] H7 · Crecimiento objetivo
- [ ] H8 · Forma mínima
- [ ] H9 · Forma objetivo
- [ ] H10 · Memoria
