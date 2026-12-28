# 00. Contexto y alcance

[← Índice del plan](README.md) · Siguiente: [01 Fundamentos comunes →](01-fundamentos-comunes.md)

## 1. De dónde sale este plan

El 30 de noviembre de 2026 Manuel envió a su tutor, Israel G. García, el resumen de lo hecho en el TFM y una hoja de ruta de cuatro puntos. La respuesta de Israel fija el marco de trabajo:

- La hoja de ruta le parece bien.
- La discusión técnica se hace en **issues y pull requests** del repositorio, no por correo.
- Sobre la optimización por gradientes: ya la probó y los problemas fueron la **no convexidad**, la **no suavidad** y el **ruido**. Cree que el campo ha avanzado y que puede haber solución. Quiere las dos opciones disponibles.

A esto se añaden las instrucciones de Manuel para este plan:

- Mantener la optimización actual como alternativa de respaldo (*fallback*).
- Poder cambiar de una a otra con una bandera en un script de configuración al que se puedan ir añadiendo más opciones.
- Explicar la teoría y las fuentes de cada punto, con atención al trabajo del grupo de Israel en la Universidad de Sevilla.
- El último punto se apoya en *phase field*.
- El plan se queda en local.

### Hoja de ruta acordada

| Punto | Enunciado de la hoja de ruta | Documento del plan |
|---|---|---|
| 1 | Estudiar el cambio de la optimización bayesiana por una basada en gradientes o similar | [03 Fase 1](03-fase1-optimizacion.md) |
| 2 | Generalizar la librería para usarla con otras geometrías | [04 Fase 2](04-fase2-generalizacion.md) |
| 3 | Estudiar el avance de la grieta una vez generada, usando los recursos de Abaqus | [05 Fase 3](05-fase3-crecimiento-de-grieta.md) |
| 4 | Combinar las teorías vistas en tutoría (*phase field*) para predecir la forma de la grieta *(complemento opcional de forma diferido al final · Subesquema 2I de [02](02-arquitectura-y-configuracion.md))* | [06 Fase 4](06-fase4-phase-field.md) |

## 2. Qué hace hoy el código

FFMcracking aplica el Criterio Acoplado de la Mecánica de la Fractura Finita dentro de Abaqus. Para una grieta candidata **recta, definida por dos puntos**:

1. Resuelve el modelo sin grieta (una vez, con caché) y obtiene el factor del criterio tensional $t_{SC}$.
2. Resuelve el modelo con la grieta insertada por XFEM y obtiene el factor del criterio energético $t_{EC}$ a partir de la energía liberada, evaluada con el teorema de reciprocidad de Betti.
3. Devuelve $t_{CC}=\max(t_{SC},t_{EC})$.

El ejemplo 2 minimiza $t_{CC}$ sobre la longitud con una optimización bayesiana propia: 5 puntos aleatorios y 10 iteraciones, cada una con un análisis completo.

Los dos ejemplos comparten un archivo de entrada, `OpenHoleLongDEF-fmesh-00.inp`: media placa de 10 de ancho y 40 de alto, en tensión plana, con un taladro de radio 1 sobre el eje de simetría. El material es elástico lineal, con $E=70\,000$ y $\nu=0.33$. El espesor es 1 y la carga es un desplazamiento impuesto de 0.01 en el borde superior. Los scripts añaden $\sigma_c=70$ y $G_c=0.4$. **El archivo de entrada usa unidades consistentes sin declararlas.** El plan interpreta las longitudes en mm, las tensiones en MPa y las fuerzas en N. Con esa convención, $E=70\,000$ MPa, $\sigma_c=70$ MPa y $G_c=0.4$ N/mm.

```mermaid
flowchart LR
    U["example2.py<br/>define objetivo(L)"] --> O["modOptimization<br/>bayesian_optimization()"]
    O -->|"L candidata"| C["FFMcracking<br/>Compute_crit_factor_FFM()"]
    C --> A1["Job sin grieta<br/>(caché)"]
    C --> A2["Job con grieta XFEM"]
    A1 -->|"tensiones en el camino"| SC["t_SC"]
    A1 & A2 -->|"U, RF en nodos con CC"| EC["RE por Betti → t_EC"]
    SC & EC --> CC["t_CC = max"]
    CC -->|"[t_CC, t_SC, t_EC]"| O
    O --> V["modVisualization<br/>figuras"]
```

La teoría está desarrollada en [01 Fundamentos comunes](01-fundamentos-comunes.md) y la arquitectura objetivo en [02 Arquitectura y configuración](02-arquitectura-y-configuracion.md).

## 3. Estado del repositorio el 4 de diciembre de 2026, a las 19:40

### Ramas y trabajo integrado

| Elemento | Estado |
|---|---|
| `origin/main` (`f4c0ef5`) | Incluye la wiki bilingüe y `AGENTS.md` (PR #13, #15), la compatibilidad con Abaqus 2024 (PR #14), el módulo de visualización (PR #16), la regla de confirmar la rama y la exclusión de `planning/` de Git |
| `visualizacion` y `origin/visualizacion` (`6a1231c`) | Ya contenida en `main`. No tiene nada pendiente |
| `origin/5-calculate-advancing-cracks` | **Sin fusionar.** Trabajo de Israel: `FFM_Crack` con grieta actual y grieta añadida, y `generate_crack` con varios segmentos. Su diseño es la base de las fases 2 y 3. El código de la rama no se puede importar tal como está ([04](04-fase2-generalizacion.md), apartado 9.2) |

### Arreglos de robustez y estado del PR

El 4 de diciembre se publicó en `visualizacion` el commit `66ec51b` («Fix stress criterion, XFEM domain, uncracked cache and paths»). Esa tarde se revirtió y la rama volvió a `6a1231c`. La etiqueta local `rescate-66ec51b` conserva el commit. El 10 de diciembre se recuperaron los arreglos en `fix/core-robustness-f0-t1` y se abrió el [PR #22](https://github.com/israelgarcia86/FFMcracking/pull/22) hacia `main`, pendiente de revisión e integración.

Qué contenía:

| Cambio | Archivo |
|---|---|
| El criterio tensional exige `min(snn) > 0` y devuelve `inf` en otro caso | `src/FFMcracking.py` |
| El dominio XFEM incluye los elementos de todas las instancias | `src/FFMcracking.py` |
| La caché del modelo sin grieta se valida con un hash SHA-256 del `.inp` y del paso. El hash sólo se guarda si el `.sta` dice que el análisis terminó bien. Al reutilizar se comprueba que existen el ODB y el hash guardado y que éste coincide: el `.sta` no se vuelve a leer | `src/FFMcracking.py` |
| Rutas con `os.path.join` | `src/FFMcracking.py`, `example1.py`, `example2.py` |
| Pruebas unitarias sin Abaqus | `test/test_ffmcracking.py` |
| Documentación asociada | `AGENTS.md`, `README.md`, wiki en ambos idiomas |

Qué significa para el código actual. Los cuatro defectos siguen presentes:

| Defecto | Dónde | Efecto |
|---|---|---|
| El criterio tensional comprueba `max(snn) > 0` y divide por `min(snn)` | `evaluate_stress_criterion` | Un camino que entra en compresión da un factor negativo, y el criterio acoplado lo acepta |
| El dominio XFEM usa sólo los elementos de la última instancia | `generate_crack` | Dominio incompleto en modelos de varias instancias |
| El análisis sin grieta se reutiliza por nombre de archivo | `Compute_crit_factor_FFM` | Si cambia el `.inp` se reutilizan resultados antiguos. Hay que trabajar en una carpeta limpia |
| Las rutas se construyen concatenando cadenas | `FFMcracking.py` y los ejemplos | Exigen la barra final |

Tampoco hay pruebas automáticas: `test/` sólo contiene un README vacío.

Hay además un error que no avisa: los nodos de contorno se identifican sólo por su etiqueta, que se repite entre instancias. Con varias instancias, $RE$ puede salir mal sin ningún mensaje. No afecta a los ejemplos, que tienen una sola instancia. Se corrige en F0-T4 ([02b](02b-fase0-correcciones.md)).

Israel aprobó el enfoque del #17 y pidió tener en cuenta las instancias auxiliares de la geometría XFEM cuando el modelo ya tenga grietas. F0-T4 selecciona los nodos físicos de las regiones activas, F2-T2 registra las instancias auxiliares al definir la geometría y F3-T1 comprueba que las claves físicas se corresponden en ambos estados con grieta. [Comentario de Israel](https://github.com/israelgarcia86/FFMcracking/issues/17#issuecomment-7590945146).

Y un tercero que todavía no se ha visto porque los ejemplos no llegan a él: en los nodos con cargas aplicadas, el código lee `NFORC` con `.data`, que da error cuando el campo está guardado en doble precisión, como en los ODB de Abaqus 2024 que se leyeron. Se comprobó el 7 de diciembre ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)) y se corrige también en F0-T4.

El commit retirado documentaba además una segunda ejecución de los ejemplos en Abaqus 2024, hecha con su código. El ejemplo 1 reprodujo `3.9020`. El ejemplo 2 devolvió `3.7688` en `L = 2.179`, frente a `3.7411` en `L = 2.030` de la ejecución del 21 de noviembre: mismos datos, distinto resultado, por el arranque aleatorio del optimizador. Es el punto de partida de la Fase 1. Esos valores del 4 de diciembre ya no figuran en el `AGENTS.md` actual: su fuente es el commit retirado.

> **Decisión P1.** En F0-T1 se acuerda con Israel si se recuperan los arreglos del commit `66ec51b`. Si se rehacen por fases, F0-T4 adelanta el arreglo del dominio XFEM y el módulo de dobles en `test/`, F1-T4 incorpora el criterio tensional y F2-T1 incorpora los otros dos arreglos (caché y rutas). El plan permite empezar las tareas independientes mientras se decide. La recuperación y los límites de la validación del 4 de diciembre están en [02b](02b-fase0-correcciones.md).

### Issues abiertos y su relación con la hoja de ruta

| Issue | Título | Relación |
|---|---|---|
| #5 | Calculate advancing cracks | Fase 3. Incluye un script de Israel con una grieta XFEM de dos segmentos |
| #6 | Save the results of the different steps in an ODB | Fase 3, salida de resultados |
| #7 | Add an unlimited amount of variables to define the crack geometry in the optimization loop | Fases 1 y 2: optimización con varios parámetros |
| #9 | Add stop criterion to the Bayesian Optimization | Fase 1 |
| #10 | Improve code readability following PEP8 | Transversal; condiciona los nombres de los módulos nuevos |
| #12 | Incompatibility with new versions of Abaqus (`import *`) | Resuelto en PR #14; se puede cerrar |

El README anuncia además como funciones futuras la propagación, la optimización con varios parámetros, el guardado en ODB, las interfases bimateriales y los sólidos 3D.

### Trabajo futuro declarado en el artículo de referencia

El artículo que describe FFMcracking, [García y Mantič (2025)](10-referencias.md#garcia2025), plantea el criterio acoplado como un problema de optimización y justifica la elección de la optimización bayesiana por cuatro características de la función objetivo: coste de evaluación medio o alto, convexidad no asegurada, derivada no disponible y suavidad sólo a trozos. Sus conclusiones enumeran las líneas de desarrollo. Todas quedan recogidas en este plan:

| Línea citada en el artículo | Dónde se trata |
|---|---|
| Grietas de iniciación definidas por más parámetros | Fases 1 y 2 |
| Mixticidad en la energía disipada y tensiones tangenciales en el criterio tensional | Fase 2 |
| Continuación de la propagación | Fase 3 |
| Otros criterios, como los de la teoría de distancias críticas | Fase 2, ampliación |
| Paralelización, natural en la optimización bayesiana | Fase 1, ampliación |

La lista no incluye dos puntos de la hoja de ruta: cambiar el optimizador por uno de gradientes o similar, y usar *phase field* para proponer la trayectoria. Esos dos vienen de la hoja de ruta acordada con Israel, no del artículo.

El artículo también fija por qué el optimizador es propio: no limitar la versión de Abaqus con librerías externas. La regla de cero dependencias viene de ahí.

## 4. Restricciones que condicionan todo el plan

Vienen de `AGENTS.md` y de la guía de desarrollo de la wiki.

| Restricción | Consecuencia práctica |
|---|---|
| Compatibilidad con Python 2.7 (Abaqus 2020–2023) y 3.10 (Abaqus 2024+) | Sin f-strings, anotaciones de tipo ni `match`; `.format()` y división flotante explícita |
| Cero dependencias externas en `src/` | Cualquier algoritmo se escribe con la biblioteca estándar y `numpy`. Nada de SciPy |
| Gestión de recursos de Abaqus | Cerrar siempre ODB y MDB; limpiar archivos de jobs anteriores |
| Confirmar la rama antes de empezar: regla 5 de `AGENTS.md`, añadida el 4 de diciembre | Al inicio de cada conversación, un asistente pregunta en qué rama trabajar y en cuál publicar. No crea ni cambia ramas, no confirma y no publica hasta tener respuesta |
| Las pruebas las lanza el usuario | Ninguna tarea ejecuta pruebas, validaciones ni jobs de Abaqus por iniciativa propia. Cada tarea indica el comando que debe lanzar Manuel |
| Consultar antes de tocar lógica compartida | Los cambios que afecten a varios scripts se marcan en el plan como **requiere confirmación** |
| Soluciones generales | Nada de parches para un `.inp` o una malla concretos |
| Conservar documentación | Docstrings, comentarios y explicaciones existentes se mantienen |

Las herramientas auxiliares fuera de `src/` (por ejemplo los scripts de `planning/anexos/`) no están sujetas a la regla de dependencias, pero tampoco forman parte de la librería.

## 5. Alcance

### Dentro

- Las cuatro fases de la hoja de ruta, con su teoría, diseño, tareas y validación.
- El módulo de configuración con banderas y el mecanismo de respaldo del optimizador.
- La estrategia de validación sin Abaqus y con Abaqus.
- Los borradores de issues para discutir cada fase con Israel.
- El planteamiento académico del TFM (apartado 10) y la preparación de la memoria y la defensa ([11](11-memoria-y-defensa.md)).

### Fuera

- Implementar código. Este plan no modifica `src/`, `samples/`, `test/` ni la wiki.
- Abrir issues o pull requests. Los borradores quedan en [09 Issues propuestos](09-issues-propuestos.md).
- Fatiga, dinámica y plasticidad. Se mencionan para acotar, no se planifican.

### Niveles de ambición

Cada fase distingue tres niveles para poder recortar sin perder coherencia:

| Nivel | Significado |
|---|---|
| **Mínimo** | Lo necesario para que la fase aporte un resultado defendible en el TFM |
| **Objetivo** | Lo que el plan propone hacer |
| **Ampliación** | Trabajo opcional si sobra tiempo o si el resultado anterior lo pide |

## 6. Supuestos

Lo que el plan da por cierto sin haberlo podido comprobar. Si alguno falla, la tarea indicada lo detecta.

| # | Supuesto | Dónde se comprueba |
|---|---|---|
| S1 | Los arreglos de robustez del commit retirado `66ec51b` vuelven al código antes de la Fase 1 | F0-T1 |
| S2 | Manuel dispone de Abaqus 2024 con licencia docente de la US y acceso por VPN. **La licencia caduca hacia el 16 de diciembre de 2026**; después, sólo si se renueva | F0-T2 y F0-T6; riesgo RI17 |
| S3 | No se sabe si hay compilador Fortran enlazado con Abaqus | F4-T1; decide la vía de *phase field* |
| S4 | El trabajo es 2D. El 3D sólo como estudio de viabilidad | Fase 2, ampliación |
| S5 | El ruido numérico de $t_{EC}$ se debe sobre todo a la discretización de la grieta XFEM | F1-T1, que lo mide. Un modelo mínimo es compatible con ello; no lo demuestra ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)) |
| S6 | Las fechas del TFM no están fijadas en este plan | [08 Cronograma](08-cronograma-hitos-y-riesgos.md) |

## 7. Decisiones abiertas

Cada una tiene una propuesta razonada en el documento indicado y un borrador de issue.

| # | Decisión | Propuesta del plan | Dónde |
|---|---|---|---|
| D1 | Optimizador por defecto | La bandera arranca en `'bayesian'`. Pasa a la estrategia nueva cuando ésta cumpla los criterios de aceptación en Abaqus, con la bayesiana como respaldo | [03](03-fase1-optimizacion.md), [02](02-arquitectura-y-configuracion.md) |
| D2 | Nombre y forma del módulo de configuración | `src/modConfig.py` con banderas en mayúsculas y una clase `FFMConfig` que las valida | [02](02-arquitectura-y-configuracion.md) |
| D3 | Cómo se representa la punta de la grieta para la energía | Mantener XFEM y medir su ruido. En un modelo plano Abaqus no ofrece otro enriquecimiento de punta: la alternativa de referencia es resolver las candidatas con grietas insertadas en mallas conformes | [03](03-fase1-optimizacion.md) |
| D4 | Qué geometrías se abordan primero | Entalla en V y ángulo de inicio como objetivo; interfases como ampliación | [04](04-fase2-generalizacion.md) |
| D5 | Motor de crecimiento de grieta | Algoritmo incremental propio sobre FFMcracking; XFEM de Abaqus como comparación | [05](05-fase3-crecimiento-de-grieta.md) |
| D6 | Implementación de *phase field* | Depende de S3 | [06](06-fase4-phase-field.md) |
| D7 | Modelos con simetría frente a modelos completos | Admitir ambos y declarar el número de grietas que representa el modelo | [04](04-fase2-generalizacion.md) |

> **Sobre D1.** La frase de Israel, «lo dejaría abierta a las dos opciones, aunque la que sea por defecto sea la otra», admite dos lecturas. Manuel ha pedido que la actual quede como respaldo. La propuesta satisface ambas: mientras la estrategia nueva no esté validada, el valor por defecto no cambia y los ejemplos se comportan igual que hoy. Conviene confirmarlo con Israel en el issue de la Fase 1.

## 8. Forma de trabajo

```mermaid
flowchart LR
    P["Plan local<br/>(planning/)"] --> I["Issue por fase<br/>(borradores en 09)"]
    I --> D{"Discusión<br/>con Israel"}
    D -->|"acuerdo"| B["Rama por tarea"]
    B --> T["Pruebas que lanza Manuel"]
    T --> PR["Pull request"]
    PR --> R{"Revisión<br/>de Israel"}
    R -->|"cambios"| B
    R -->|"aprobado"| M["Fusión en main"]
    M --> W["Actualizar wiki, README,<br/>AGENTS.md y grafo"]
```

- **Un issue por fase** para la discusión de enfoque, y tareas pequeñas enlazadas a él. La Fase 3 usa el issue #5, que ya existe. No se abren todos a la vez: el orden está en [09](09-issues-propuestos.md).
- **Una rama y un pull request por tarea o grupo coherente de tareas.** Hasta ahora los pull requests se han autoaprobado porque no tocaban la lógica. A partir de la Fase 1 sí la tocan y esperan la revisión de Israel.
- **Cada pull request declara** qué se ha ejecutado y con qué resultado, siguiendo la plantilla del repositorio.
- **Documentación en el mismo pull request** que el código: wiki en español e inglés, README si cambia el uso, `AGENTS.md` si cambian las reglas o los valores de referencia, y `graphify update .`.

## 9. Cómo leer el resto

| Si quieres… | Lee |
|---|---|
| La visión de conjunto y el orden de las fases | [README](README.md) y [08 Cronograma](08-cronograma-hitos-y-riesgos.md) |
| Entender la teoría común y la notación | [01 Fundamentos](01-fundamentos-comunes.md) |
| Ver cómo encajan los módulos y la bandera del optimizador | [02 Arquitectura](02-arquitectura-y-configuracion.md) |
| Por dónde empezar y qué corregir antes | [02b Fase 0](02b-fase0-correcciones.md) |
| El detalle de una fase | Documentos 02b a 06 |
| Saber cómo se comprueba cada cosa | [07 Validación](07-validacion-y-pruebas.md) |
| Preparar la conversación con Israel | [09 Issues propuestos](09-issues-propuestos.md) |
| Las fuentes | [10 Referencias](10-referencias.md) |
| El enfoque como trabajo académico | El apartado 10 de este documento |
| Preparar la memoria y la defensa | [11 Memoria y defensa](11-memoria-y-defensa.md) |
| Qué se comprobó en Abaqus el 7 de diciembre | [Anexo B](anexos/B-comprobaciones-7-diciembre.md) |

## 10. Planteamiento académico del TFM

Este apartado ordena el plan como trabajo académico. **Todo él es una propuesta para acordar con Israel**: el problema, las preguntas, las hipótesis, los objetivos y lo que se presentará como aportación. La estructura de la memoria y la preparación de la defensa están en [11](11-memoria-y-defensa.md).

### 10.1 Problema de investigación

El criterio acoplado predice la carga y el tamaño de la grieta de iniciación en materiales frágiles. Su uso con elementos finitos, tal como está hoy en FFMcracking, tiene tres límites:

1. **Cada candidata cuesta un análisis**, y el mínimo se busca con un optimizador genérico, aleatorio y sin criterio de parada.
2. **La grieta candidata hay que darla**: recta, entre dos puntos, y con la longitud como única variable.
3. **El resultado termina en la iniciación.** No dice si la grieta sigue creciendo ni por dónde.

El problema del TFM es cómo convertir esa implementación en una herramienta que encuentre la grieta crítica con pocos análisis y con un error acotado, admita geometrías y grietas generales, continúe tras la iniciación y no necesite que se le dé la forma de la grieta.

### 10.2 Preguntas de investigación

| # | Pregunta | Fase |
|---|---|---|
| Q1 | ¿Cuántos análisis hacen falta para localizar el mínimo del criterio acoplado en una variable, con una cota del error, si se aprovecha que $t_{SC}$ se conoce entero con un solo análisis? ¿Qué resolución permite la grieta XFEM? | 1 |
| Q2 | Con el ruido real de la energía, ¿aporta algo el gradiente físico, $dRE/dl=G$, frente a un método de intervalo? | 1 |
| Q3 | ¿Reproduce la misma herramienta, sin cambiar la formulación, casos con concentradores singulares y con el ángulo de inicio como incógnita? | 2 |
| Q4 | Aplicado a una grieta que ya existe, ¿recupera el criterio acoplado el límite de Griffith y distingue un avance continuo de un salto? ¿En qué se diferencia de la propagación XFEM de Abaqus y de la regla de mínima energía del grupo? | 3 |
| Q5 | ¿Sirve la trayectoria que propone *phase field* como familia de candidatas para el criterio acoplado? ¿Cuánto dependen la trayectoria y la carga de la longitud de regularización? | 4 |

### 10.3 Hipótesis contrastables

Cada hipótesis tiene una prueba y una condición de rechazo. Rechazar una hipótesis también es un resultado de la memoria.

| # | Hipótesis | Cómo se contrasta | Se rechaza si |
|---|---|---|---|
| HI1 | En el problema de una variable, la estrategia `'crossing'` alcanza la misma calidad observada con menos análisis que la optimización bayesiana actual, de forma determinista, y da una cota del error en carga que se cumple en el tramo que cubre. No afirma por sí sola que el mínimo sea global | F1-T10, sobre el ejemplo 2, contando los análisis con grieta realmente lanzados, con el mismo intervalo y la misma política de caché. Se cuenta cuántos necesita cada estrategia para quedar a una distancia dada del menor $t_{CC}$ observado, sumando el barrido de F1-T1 y las propias búsquedas. Ese valor es una cota superior del mínimo continuo: sólo coincide con el cruce si no hay un valle a su izquierda, y entre dos puntos puede haber algo menor. La bayesiana actual no tiene tolerancia de parada: antes de ejecutar se fijan sus semillas y cómo se resumen su coste y las ejecuciones que no llegan a esa distancia. Cada cota se contrasta con candidatos de su propio tramo | A igual calidad no lanza menos análisis que la bayesiana; el resultado cambia entre ejecuciones; o, en el tramo que cubre una cota, aparece un valor medido por debajo del límite que esa cota da. Encontrar una carga menor que la del barrido es una mejora, no un fallo. Coincidir con el barrido no descarta un valle entre sus puntos: «mínimo global acotado» sólo se afirma si la cota por celdas se cierra a la tolerancia ([03](03-fase1-optimizacion.md), apartado 7). Frente a la ejecución histórica, de 15 peticiones en 11 longitudes distintas, la comparación se informa aparte |
| HI2 | La resolución con la que se puede localizar el mínimo la limita la discretización de la grieta XFEM, del orden de un elemento, y no el optimizador | Barrido fino de F1-T1, con pasos menores que la cuerda de un elemento. Se miden por separado dos cosas: cuánto sube $t_{EC}$ dentro de un elemento y cuánto salta al cruzar su borde, comparando $RE$ y $t_{EC}$ en puntos a los dos lados. Un solo barrido dice si hay saltos. Para atribuirlos a la malla se repite al menos una ventana con otro tamaño de elemento, cuando haya otra malla ([07](07-validacion-y-pruebas.md), apartado 7.2), con la tolerancia del optimizador por debajo de la resolución observada | $t_{EC}$ cambia de forma suave dentro de un elemento y al cruzar sus bordes: ni la subida ni el salto superan el umbral, que se fija antes del barrido. Propuesta de umbral: un 0.1 % en carga. El modelo de diente de sierra del [Anexo A](anexos/A-benchmark-semianalitico.md) da las dos magnitudes. Dentro de un diente de paso $d$, $t_{EC}$ sube $\tfrac12\ln(1+d/l)$: entre un 0.25 % y un 1.7 % para las cuerdas de 0.01 a 0.07 de la malla del ejemplo. En el borde, el salto es $\tfrac12\ln\dfrac{RE(l+d)}{RE(l)}$, en torno a $\dfrac{G}{G_{inc}}\dfrac{d}{2l}$: un 1.8 % junto al cruce con $d=0.05$. Para otros pasos vale la fórmula |
| HI3 | Con el ruido real, las estimaciones de $G$ disponibles en el modelo 2D no mejoran al método de intervalo | F1-T8, en dos pasos. El banco sin Abaqus sólo decide si merece la pena ensayar una estrategia con derivada: interpola la traza, alisa el ruido y no cuenta los análisis que cuesta obtener $G$. La hipótesis se resuelve en Abaqus: $G$ se contrasta con una referencia independiente ([03](03-fase1-optimizacion.md), apartado 5.3) y se cuentan todos los análisis de las dos estrategias, incluidos los de $G$, a igual precisión alcanzada | Se cumplen dos cosas a la vez, medidas en Abaqus: alguna estimación reproduce la pendiente medida y la referencia independiente dentro de la tolerancia, y una estrategia basada en ella alcanza la misma precisión en carga con menos análisis que `'crossing'`, contando los de $G$. Propuesta: error de la pendiente menor del 10 % y al menos dos análisis menos. Si sólo se cumple una, la hipótesis se mantiene y se informa cuál. Si sólo se ha hecho el banco, el ahorro queda sin contrastar y HI3 figura como no contrastada |
| HI4 | (a) El criterio acoplado sobre XFEM cumple en una entalla en V las leyes de escala del criterio: los exponentes de las dos ramas, el cociente $2\lambda$ tras el salto y una longitud de salto que no depende del tamaño de la pieza. Si se recuperan los datos de la fuente, reproduce además sus cargas. (b) Recupera el punto y el ángulo de inicio en el taladro, que se conocen por simetría | (a) F2-T7, caso 3, con la malla ya convergida. Los exponentes se miden en un intervalo de longitudes resuelto por la malla y corto frente a la pieza. El cociente, con una estimación de $G(l_c)$ hecha aparte, no derivando la ley que se acaba de ajustar. La longitud de salto, en al menos dos tamaños geométricamente semejantes. (b) F2-T4 | (a) Se aparta de lo teórico más que la tolerancia cualquiera de estas tres cosas: los exponentes de las dos ramas, el cociente tras el salto o la constancia de $l_c$ entre tamaños. Propuesta: un 5 %. Si se recuperan las cargas de la fuente, se compara el mismo observable con una tolerancia fijada antes del cálculo, y una diferencia mayor rechaza esa parte. Sin esa tabla queda sin contrastar la reproducción de las cargas, y sólo ella. (b) El punto o el ángulo no se recuperan dentro de `POSITION_TOLERANCE` y `ANGLE_TOLERANCE`. Propuesta para el ángulo: 2°. La de posición se fija aparte, en unidades de longitud del modelo |
| HI5 | Con el estado de referencia agrietado, el factor energético de un incremento impuesto tiende a la carga de Griffith al reducir el incremento, y el criterio clasifica igual cada episodio, continuo o salto, al cambiar el incremento mínimo. Vale en la ventana en que el criterio es aplicable con XFEM, $h\ll\Delta a\ll l_{ch}/(2\pi)$, con incrementos no menores que el paso mínimo, unas tres veces el tamaño de elemento ([05](05-fase3-crecimiento-de-grieta.md), apartado 4.2) | F3-T3 y F3-T5: grieta central y viga doble en voladizo, variando por separado el tamaño de elemento y el incremento. Se contrastan con Griffith la sucesión $t_{EC}(\Delta a)$ de incrementos impuestos y la rama continua de la viga. El mínimo del criterio en la grieta central es otro observable: cae en un avance finito, por debajo de Griffith, y se compara con su valor analítico ([05](05-fase3-crecimiento-de-grieta.md), apartado 10). Se compara la clasificación de episodios equivalentes, no el número de subpasos | Dentro de esa ventana, $t_{EC}(\Delta a)$ no tiende a $\sqrt{G_c/G}$ al reducir el incremento, el mínimo de la grieta central se aparta de su valor analítico, o la clasificación de un episodio cambia con el incremento mínimo. Propuesta: un 5 % en carga. Que el mínimo de la grieta central quede por debajo de Griffith no es un rechazo: es lo que predice el criterio. Si la malla no deja una ventana resuelta, la prueba no es concluyente. Por debajo del rango se espera que dependa, y no cuenta como rechazo |
| HI6 | (a) En un caso con trayectoria no evidente, la candidata extraída de *phase field* da una carga del criterio acoplado menor que la mejor candidata recta. (b) La carga de la familia extraída de *phase field* cambia menos que una tolerancia en un intervalo de la longitud de regularización fijado de antemano | (a) F4-T6. (b) F4-T7. Antes de ejecutar se fijan los extremos del intervalo y al menos tres valores de $\ell$, la malla que resuelve cada uno, una sola tolerancia y el valor respecto del que se mide el cambio. Se juzga con la familia de *phase field* sola: en la unión con las rectas, una recta puede fijar la carga en todas las ejecuciones. El cambio de la carga y el de la forma se informan por separado: una carga estable no demuestra que la trayectoria lo sea | (a) La candidata curva no baja la carga de la mejor recta por más que la resolución en carga. (b) La carga cambia más que la tolerancia en algún punto del intervalo fijado. Propuesta: un valor único entre el 2 y el 5 %, por fijar, como en F4-T7. Un subintervalo estable que se descubra después se informa como exploratorio, no como contraste |

Los umbrales numéricos son propuestas, como las tolerancias de [07](07-validacion-y-pruebas.md): se fijan con Israel antes de hacer la prueba, no después de ver el resultado. HI4 y HI6 tienen dos partes que se contrastan y se informan por separado: una puede aceptarse y la otra no. Rechazar la parte (a) de HI6 es un resultado válido: dice que, en ese caso, *phase field* no aporta una candidata mejor que las rectas. Una prueba hecha sin la resolución que necesita no acepta ni rechaza: la hipótesis figura como contrastada sin resolución suficiente (apartado 10.6).

### 10.4 Objetivos

**Objetivo general.** Ampliar FFMcracking para que prediga la iniciación y el primer crecimiento de grietas en sólidos frágiles con concentradores de tensión generales, con una búsqueda eficiente y verificable de la grieta crítica y sin tener que prescribir su forma.

**Objetivos específicos.**

| # | Objetivo | Fase | Hipótesis |
|---|---|---|---|
| OE1 | Caracterizar la función objetivo del criterio acoplado sobre XFEM: ruido, escalonado, resolución y posición del cruce | 1 | HI2 |
| OE2 | Diseñar, implementar y validar una estrategia de optimización que use la estructura del criterio, seleccionable por configuración y con la bayesiana actual como respaldo | 1 | HI1, HI3 |
| OE3 | Generalizar la definición de la grieta y de los criterios, y validarla con al menos un concentrador singular | 2 | HI4 |
| OE4 | Formular e implementar el criterio acoplado incremental sobre una grieta existente, con diagnóstico de estabilidad, y compararlo con la propagación de Abaqus y con la regla de mínima energía | 3 | HI5 |
| OE5 | Proponer y evaluar un acoplamiento secuencial entre *phase field* y el criterio acoplado para predecir la trayectoria, con su estudio de sensibilidad | 4 | HI6 |
| OE6 | Dejar el código verificado y los resultados reproducibles: pruebas sin Abaqus, valores de referencia, documentación en los dos idiomas y paquete de reproducibilidad | Todas | — |

El nivel Mínimo no cubre por sí solo todos los objetivos. OE4 incluye comparaciones que son de nivel Objetivo, y la evidencia de HI3 y de HI6 también lo es. El apartado 10.6 dice qué permite concluir cada prueba y en qué hito cae.

### 10.5 Aportaciones previstas

**Punto de partida.** [García y Mantič (2025)](10-referencias.md#garcia2025) describen FFMcracking: el corte XFEM no cohesivo, la energía liberada por reciprocidad de Betti y la optimización bayesiana de un parámetro. Nada de eso es aportación de este TFM. Tampoco lo son la formulación del criterio acoplado, el principio de mínima energía con condición de tensión del grupo ni los modelos de *phase field*.

| # | Tipo | Aportación | Frente al punto de partida y al estado del arte | Fase |
|---|---|---|---|---|
| AP1 | Metodológica | Estrategia `'crossing'`: raíz de $\ln t_{SC}-\ln t_{EC}$ con poda exacta por $t_{SC}$, comprobación del valle energético, margen de ruido, cotas del error por tramo y por celda, y presupuesto de análisis | La literatura localiza el cruce con fórmulas asintóticas, con barridos de longitudes, o con tres análisis, el intacto y dos incrementos, ajustados a una ley de escala ([Martin y Carrère, 2023](10-referencias.md#martin2023)). El código AbaFracCC ([Jiménez-Alfaro y coautores, 2026](10-referencias.md#jimenezalfaro2026)), leído en su repositorio público, construye un modelo de malla conforme por cada longitud, 60 en su ejemplo, cada uno con su costura, y lanza un análisis por modelo; su README lo describe como liberación sucesiva de nodos. El artículo de FFMcracking usa optimización bayesiana sobre XFEM. La idea del cruce no es nueva. La aportación es diseñar, implementar y evaluar en FFMcracking esta combinación de cruce, poda, tratamiento del ruido y cotas. No se ha encontrado esa combinación en los trabajos revisados; no se afirma prioridad general | 1 |
| AP2 | Metodológica | Criterio acoplado incremental sobre una grieta existente, resuelto sobre XFEM en un código comercial, con clasificación de cada avance y comparación de dos reglas de salto | El artículo cita la continuación de la propagación como trabajo futuro. El grupo resuelve el PMTE-SC con muelles y subrutinas de usuario | 3 |
| AP3 | Metodológica | Acoplamiento secuencial: *phase field* propone una familia de trayectorias y el criterio acoplado decide la carga y la longitud sobre sus prefijos, con el corte XFEM sin cohesión de FFMcracking. La trayectoria por tensiones principales se implementa como base de comparación: no es la aportación | Hay antecedentes, leídos por un asistente el 8 de diciembre. [Li y coautores (2019)](10-referencias.md#li2019) calculan un daño continuo no local, toman como candidatas las trayectorias de tensiones principales y aplican el criterio acoplado eliminando elementos: trayectoria por tensiones principales más criterio acoplado ya está publicado. [Jiménez-Alfaro y coautores (2022)](10-referencias.md#jimenezalfaro2022) comparan los dos enfoques y, en sus conclusiones, sugieren usar antes *phase field* cuando el camino no se conoce; no lo implementan. [Doitrand y Molnár (2026)](10-referencias.md#doitrand2026) introducen una zona de proceso regularizada en el criterio acoplado. Lo propio de este trabajo es implementar y comparar el procedimiento concreto: tomar los prefijos de la trayectoria de *phase field*, evaluarlos con el corte XFEM junto a las rectas y medir su sensibilidad. No se ha encontrado publicado; eso no prueba que no exista | 4 |
| AP4 | Validación numérica | Medida del ruido, del escalonado y de la resolución de la energía liberada con la grieta XFEM | No se ha encontrado una medida publicada para esta forma de usar XFEM | 1 |
| AP5 | Validación numérica | Modelo semianalítico de la placa con taladro como banco de optimizadores. Su factor acoplado está contrastado con Abaqus en tres longitudes; sus dos ramas por separado, sólo en una | El artículo compara el ejemplo con una curva teórica; aquí el modelo se usa además para probar algoritmos sin Abaqus | 1 |
| AP6 | Validación numérica y frente a ensayos publicados | Catálogo de casos: entalla en V, ángulo de inicio, límite de Griffith, viga doble en voladizo, comparación con XFEM-VCCT, placas de PMMA del grupo | El artículo presenta el caso de la placa con taladro | 2, 3 |
| AP7 | Validación numérica | Sensibilidad de la trayectoria y de la carga a la longitud de regularización, a la malla y al umbral de extracción | Consecuencia de AP3 | 4 |
| AP8 | Ingeniería de software | Módulo de configuración con banderas validadas, despachador con respaldo, caché y traza reproducible | El optimizador está hoy fijado en el ejemplo, sin semilla ni registro | 1 |
| AP9 | Ingeniería de software | Corrección de defectos que falsean el resultado y pruebas unitarias sin Abaqus: criterio tensional con compresión, dominio XFEM, caché, nodos por instancia, lectura de `NFORC` | El repositorio no tiene pruebas automáticas | 0 |
| AP10 | Ingeniería de software | Grieta de varios tramos, familias de grietas y criterios intercambiables | Hoy, una grieta recta de dos puntos y un solo criterio | 2 |
| AP11 | Ingeniería de software | Documentación en los dos idiomas, guías de los ejemplos y paquete de reproducibilidad | Incluye lo que Manuel integró antes de este plan, dentro del mismo TFM: wiki, `AGENTS.md`, compatibilidad con Abaqus 2024 y módulo de visualización. No formaba parte del código del artículo | Todas |

Tres cautelas sobre la novedad:

- **Las afirmaciones «no se ha encontrado» son de una búsqueda no exhaustiva.** Valen para AP1, AP3 y AP4: lo que se presenta como propio es una implementación y su evaluación, no una prioridad. Hay que confirmarlas con Israel antes de escribirlas en la memoria. Es el riesgo RI16 de [08](08-cronograma-hitos-y-riesgos.md).
- **El TFM no incluye ensayos propios.** La validación experimental es frente a ensayos publicados, y una diferencia con un ensayo no es por sí sola un error del código ([07](07-validacion-y-pruebas.md)). En las placas de PMMA del grupo lo que se reproduce es la predicción lineal de la tesis de origen, no una validación independiente ([04](04-fase2-generalizacion.md), apartado 11).
- **Si una hipótesis se rechaza, la aportación cambia de forma, no desaparece.** Por ejemplo, si HI3 se rechaza, la aportación de la Fase 1 incluye una estrategia con gradiente.

### 10.6 Qué permite concluir cada prueba

No hacer una tarea no rechaza la hipótesis que dependía de ella. El estado de cada hipótesis, o de cada una de sus partes, lo da su prueba y no el cierre del hito: un hito puede seguir abierto por otro motivo con la prueba ya hecha.

Las conclusiones de la memoria usan cuatro etiquetas para cada hipótesis: **aceptada**, **rechazada**, **contrastada sin resolución suficiente** y **no contrastada**. La tercera es para una prueba que se hizo y no decide, porque la malla, el ruido o el presupuesto no dejaron resolver lo que se medía. No es lo mismo que no haberla hecho. Y tres para cada objetivo: cubierto, cubierto en parte y no abordado.

| Objetivo | Hipótesis | Evidencia y tarea | Hito en el que cae | Nivel | Si esa prueba no se hace |
|---|---|---|---|---|---|
| OE1 | HI2 | Barrido fino de F1-T1 | H1 | Mínimo | HI2 no contrastada |
| OE2 | HI1 | Comparación de estrategias de F1-T10 | H3 | Mínimo | HI1 no contrastada. Con F1-T10 hecha, HI1 se informa aunque la decisión D1 siga abierta |
| OE2 | HI3 | Estudio del gradiente, F1-T8, con su parte en Abaqus | H3, si se aborda | Objetivo | HI3 no contrastada. No es lo mismo que rechazada |
| OE3 | HI4 (a) | Leyes de escala en la entalla en V, F2-T7, caso 3 | H4 | Mínimo | HI4 (a) no contrastada |
| OE3 | HI4 (b) | Recuperación del inicio y del ángulo, F2-T4 | H4 | Mínimo | HI4 (b) no contrastada |
| OE4 | HI5 | Bucle en dirección fija, incrementos impuestos frente a Griffith y viga doble en voladizo, F3-T3 y F3-T5 | H6 | Mínimo | HI5 no contrastada |
| OE4 | — | Comparación con la propagación de Abaqus y con la regla de mínima energía, F3-T6 y F3-T4 | H7 | Objetivo | OE4 cubierto en parte: falta la comparación |
| OE5 | — | Trayectoria por tensiones principales, y punto de inicio y dirección inicial de *phase field* evaluados con el criterio: F4-T2 y la parte de nivel Mínimo de F4-T4 y F4-T5 | H8 | Mínimo | OE5 no abordado |
| OE5 | HI6 (a) | Caso con trayectoria curva, F4-T6 | H9 | Objetivo | HI6 (a) no contrastada y OE5 cubierto en parte. Mostrar la dirección inicial no demuestra la trayectoria completa |
| OE5 | HI6 (b) | Sensibilidad a la longitud de regularización, F4-T7 | H9 | Objetivo | HI6 (b) no contrastada. Con F4-T6 hecha, la parte (a) se informa igualmente |
| OE6 | — | Pruebas, valores de referencia y paquete de reproducibilidad | Todos | Mínimo | — |

Para la pregunta Q5 se informan por separado el cambio de la forma y el de la carga.
