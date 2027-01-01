# 02b. Fase 0 — Correcciones y puesta a punto

[← Índice del plan](README.md) · Anterior: [02 Arquitectura y configuración](02-arquitectura-y-configuracion.md) · Siguiente: [03 Fase 1 →](03-fase1-optimizacion.md)

La Fase 0 corrige cuatro defectos identificados, comprueba la extracción de trabajo en los modelos cubiertos y aprovecha la licencia de Abaqus mientras dura. Al principio era un paso corto dentro del [cronograma](08-cronograma-hitos-y-riesgos.md). Pasa a ser una fase propia por lo que se supo el 4 de diciembre por la tarde:

- Otra sesión de trabajo corrigió y validó en Abaqus los cuatro defectos conocidos. Tras retirarlos el 4 de diciembre, se recuperaron en `fix/core-robustness-f0-t1`. El [PR #22](https://github.com/israelgarcia86/FFMcracking/pull/22) hacia `main` está abierto y corresponde al #18.
- Esa sesión dejó señalado un quinto error, que el plan situaba en la Fase 2 y que conviene adelantar porque no avisa: con varias instancias, la energía liberada puede salir mal sin ningún mensaje.
- La licencia educativa de Abaqus caduca hacia el 16 de diciembre. Varias tareas del plan necesitan Abaqus y conviene adelantarlas.

Fuentes de este documento: el resumen de esa sesión que facilitó Manuel, el mensaje del commit `66ec51b` leído en la copia local, el código de `src/FFMcracking.py` en `main` y [`AGENTS.md`](../AGENTS.md).

## 1. Qué pasó el 4 de diciembre

| Hora | Hecho |
|---|---|
| Hasta las 17:17 | Otra sesión corrige los defectos y los valida en Abaqus 2024 sobre copias limpias de los ejemplos. Resultados en el apartado 4.4 |
| 17:17 | Confirma y publica en `visualizacion` el commit `66ec51b`, «Fix stress criterion, XFEM domain, uncracked cache and paths». Incluye 15 pruebas unitarias y documentación en los dos idiomas de la wiki |
| 19:25 | A petición de Manuel, lo revierte con el commit `f51f64b` |
| 19:30 | También a petición de Manuel, devuelve `visualizacion` y `origin/visualizacion` a `6a1231c` con un `--force-with-lease`. Los dos commits dejan de estar en GitHub |
| 19:38 | Añade la regla 5 de `AGENTS.md`: confirmar la rama antes de empezar. Commit `1f8a017` en `main`, publicado |

Dos consecuencias:

1. **Los arreglos se retiraron por decisión de Manuel, no por un fallo.** Su validación en Abaqus fue correcta.
2. **La validación sigue valiendo para el `main` de hoy.** Entre `6a1231c` y `1f8a017` sólo cambia `AGENTS.md`; `src/` y los ejemplos son idénticos. Traer el commit a `main` no cambia el código sobre el que se validó.

### Lo que esa sesión dejó pendiente, y dónde lo recoge el plan

| # | Pendiente | Dónde |
|---|---|---|
| 1 | Decidir si se reaplican las correcciones | [F0-T1](#4-f0-t1-recuperar-los-arreglos-de-robustez) |
| 1b | Identificar los nodos de contorno por instancia y etiqueta | [F0-T4](#5-f0-t4-nodos-de-contorno-por-instancia-y-etiqueta). Antes estaba en F2-T1 |
| 2 | Filtrar los factores `inf` en el optimizador | Sólo en parte. El optimizador actual no se modifica: el envoltorio de la Fase 1 (F1-T2, con el perfil de tensiones de F1-T4) recorta antes el intervalo a la zona donde $t_{SC}$ es finito y, si aun así llega un `inf`, marca el resultado como no convergido. Las estrategias nuevas no los usan en sus modelos. Un filtrado real dentro de una bayesiana correspondería a la ampliación futura `'bayesian_composite'` (F1-T9). Diseño en [02, «Valores no finitos y respaldo»](02-arquitectura-y-configuracion.md#valores-no-finitos-y-respaldo). Ver también el apartado 4.5 |
| 3 | Revocar el token de GitHub que aparece en la URL del remoto | [F0-T2](#7-f0-t2-entorno-y-ejecución-base), paso 1 |
| 4 | `graphify update .` | [F0-T5](#6-f0-t5-correcciones-de-documentación) y la definición de terminado de [08](08-cronograma-hitos-y-riesgos.md) |
| 5 | `planning/` y `graphify-out/cache/last_query_stamp` sin confirmar | `planning/` es este plan, local a propósito. El segundo lo modifican las consultas a graphify: no hace falta confirmarlo |
| 6 | Las figuras de las pruebas se borraron | [F0-T2](#7-f0-t2-entorno-y-ejecución-base): se regeneran al ejecutar los ejemplos |
| 7 | La licencia caduca en unos 12 días | [F0-T6](#3-urgente-la-ventana-de-licencia-f0-t6) |
| 8 | `doc/README.md` está vacío | [F0-T5](#6-f0-t5-correcciones-de-documentación) |

## 2. Resumen de la fase

| Tarea | Qué | Abaqus | Confirmación | Urgencia |
|---|---|---|---|---|
| F0-T1 | Integrar los arreglos de robustez recuperados del commit `66ec51b` | Comprobaciones del 10 de diciembre registradas en el PR #22 | Revisión de Israel pendiente | Integración del PR #22 |
| F0-T2 | Entorno, tiempos y ejecución base | Sí | No | Antes de que caduque la licencia |
| F0-T3 | Abrir la discusión con Israel | No | — | Esta semana |
| **F0-T4** | **Nodos de contorno por instancia y etiqueta, y lectura de `NFORC`** | Para los modelos de validación | Enfoque confirmado por Israel en el #17 | Antes de usar $RE$ en modelos con varias instancias o cargas aplicadas, y como base de F3-T1 |
| **F0-T5** | **Correcciones de documentación** | No | No, salvo `AGENTS.md` | Con F0-T1 |
| **F0-T6** | **Campaña de cálculo mientras dura la licencia** | Sí | No | **Máxima** |

En negrita, las tareas nuevas.

```mermaid
flowchart TD
    P0["Proteger el commit 66ec51b<br/>con una rama o etiqueta local"] --> T1["F0-T1<br/>Recuperar los arreglos"]
    T1 --> T5["F0-T5<br/>Documentación"]
    T1 -.->|"o en F0-T4 si P1"| T4["F0-T4<br/>Nodos por instancia"]
    T2["F0-T2<br/>Entorno y ejecución base"] --> T6["F0-T6<br/>Campaña de cálculo"]
    T6 --> F11["F1-T1 adelantada<br/>barrido de la función objetivo"]
    T6 --> F41["F4-T1 adelantada<br/>abaqus verify -user_std"]
    T4 --> V4["Validación de F0-T4<br/>en Abaqus si hay licencia"]
    T3["F0-T3<br/>Issues y decisiones"] --> T4
    T1 --> H0(["H0 · Base lista"])
    T2 --> H0
    T3 --> H0
    T5 --> H0
    T6 --> H0
    T4 -.->|"necesaria antes de H4"| C1["F2-T1<br/>Núcleo robusto"]
```

F0-T4 no bloquea la Fase 1: los dos ejemplos tienen una sola instancia y sólo desplazamientos impuestos. Sí tiene que estar hecha antes del primer modelo con varias instancias o con cargas aplicadas, que llega con la Fase 2.

## 3. Urgente: la ventana de licencia (F0-T6)

### 3.1 La situación

Según la sesión del 4 de diciembre, la licencia educativa de Abaqus que usa Manuel caduca unos doce días después: **hacia el 16 de diciembre de 2026**. Hay que confirmar la fecha exacta. Mientras no haya renovación, todo lo que necesite el solver tiene que hacerse antes.

El supuesto S2 de [00](00-contexto-y-alcance.md) daba la licencia por disponible durante todo el TFM. Este documento lo sustituye por el riesgo RI17 de [08](08-cronograma-hitos-y-riesgos.md#6-registro-de-riesgos).

### 3.2 Qué necesita Abaqus y qué no

| Trabajo | Abaqus | Cuándo hacerlo |
|---|---|---|
| Ejemplos 1 y 2, tiempos y figuras (F0-T2) | Sí | En la ventana |
| Barrido de la función objetivo (F1-T1, unos 60 análisis) | Sí | **En la ventana.** Funciona con el código actual: ver 3.3 |
| `abaqus verify -user_std` y ejemplo pequeño (F4-T1) | Sí | En la ventana. Decide la vía de *phase field* y prueba el entorno si se elige Abaqus |
| Modelo de validación de F0-T4 | Sí | En la ventana si el código está listo. Si no, cabe en la edición de aprendizaje: ver 3.5 |
| Validación de `'crossing'` en Abaqus (F1-T10) | Sí | Después: requiere F1-T2 a T6 |
| Programar `modConfig`, el despachador, `'crossing'` y el banco sin Abaqus | No | En cualquier momento |
| Pruebas unitarias | No, si se lanzan con un Python 3 con `numpy` | En cualquier momento. Por eso [07](07-validacion-y-pruebas.md) exige que pasen también fuera de Abaqus |

### 3.3 Por qué F1-T1 puede adelantarse

F1-T1 usa un guion local que llama a los auxiliares de la función central en el mismo orden. Guarda los tres factores, $RE$ con signo, $DE$, longitud medida y abscisas; lee las energías de historia y pide salidas XFEM adicionales para un subconjunto del barrido. En dos longitudes contrasta los tres factores con los de la función central. La ficha de [F1-T1](03-fase1-optimizacion.md) detalla las salidas y las comprobaciones. Los cuatro defectos se evitan en este montaje.

- El camino del ejemplo, hacia la derecha desde el borde del taladro, está traccionado: el criterio tensional da lo mismo con y sin el arreglo.
- El modelo tiene una sola instancia y desplazamientos impuestos. Las etiquetas identifican sus nodos y la rama de fuerzas aplicadas no interviene.
- La caché por nombre de archivo es fiable si el barrido se lanza en una carpeta limpia y el `.inp` no cambia.
- Las rutas funcionan si se pasan con la barra final, como en los ejemplos.

Sus datos son la base de las tolerancias de la Fase 1, del estudio del gradiente y de la validación de la parte energética del modelo semianalítico. Tenerlos antes de perder la licencia permite seguir trabajando sin Abaqus con la repetición de trazas de [07](07-validacion-y-pruebas.md).

### 3.4 Calendario de la ventana

Orientativo. Las duraciones dependen del tiempo por análisis, que se mide el primer día.

```mermaid
gantt
    title Ventana de licencia, orientativo
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    section Sin Abaqus
    Proteger 66ec51b y confirmar la fecha de caducidad :a0, 2026-12-05, 1d
    Script del barrido F1-T1 y modelos de F0-T4 :a1, 2026-12-05, 3d
    section Con Abaqus
    F0-T2 ejemplos, tiempos, figuras y verify :b1, 2026-12-07, 2d
    F1-T1 barrido global :b2, after b1, 2d
    F1-T1 barrido fino :b3, after b2, 2d
    F0-T4 validación si el código está listo :b4, 2026-12-13, 2d
    section Cierre
    Exportar trazas y archivar resultados :c1, 2026-12-14, 2d
    Caducidad estimada :milestone, m1, 2026-12-16, 0d
```

Orden de prioridad si no da tiempo a todo:

1. F0-T2: ejemplos 1 y 2 y tiempo por análisis.
2. F1-T1, barrido global de unas 40 longitudes.
3. `abaqus verify -user_std` (y un ejemplo pequeño de los autores si se elige la vía Abaqus).
4. F1-T1, barrido fino de unas 20 longitudes.
5. Validación de F0-T4.

### 3.5 Si la licencia no se renueva a tiempo

| Opción | Qué permite | Límite |
|---|---|---|
| Pedir la renovación a través de Israel o del departamento | Seguir como hasta ahora | Depende de plazos ajenos. Hay que pedirla ya |
| Usar los equipos del grupo | Lanzar los análisis largos | Hay que acordarlo con Israel |
| [Abaqus Learning Edition](10-referencias.md#abaqusle), gratuita para uso educativo | Modelos de hasta 1000 nodos: el de F0-T4, pruebas de la caché y de las rutas | No sirve para los ejemplos, de unos 160 000 elementos. Hay que comprobar que admite XFEM |
| Trabajar sólo sin Abaqus | Fase 1 con el banco y las trazas de F1-T1 | Las validaciones N3 y N4 de [07](07-validacion-y-pruebas.md) quedan pendientes |

### 3.6 Qué hay que guardar

Leer un ODB exige Abaqus. Todo lo que se vaya a usar después se exporta a texto:

- Por cada longitud de F1-T1, guardar la traza versionada con los tres factores, $RE$ con signo, $DE$, longitud medida, tiempo y energías de historia de los dos estados (ALLSE y ALLAE cuando proceda). El perfil con abscisas y las salidas XFEM adicionales del subconjunto fino van en archivos asociados. [Esquema de 02](02-arquitectura-y-configuracion.md#caché-y-traza).
- Las figuras de `modVisualization` de los ejemplos 1 y 2.
- La nota de entorno de F0-T2.
- Los ODB de los casos clave, por si vuelve la licencia: el ejemplo 1, el mejor del ejemplo 2 y dos o tres longitudes de F1-T1 a ambos lados del cruce.

Los archivos pesados se guardan fuera del repositorio.

### F0-T6. Campaña de cálculo mientras dura la licencia

| | |
|---|---|
| **Para qué** | Obtener ahora todos los datos de Abaqus de los que depende el trabajo de las próximas semanas |
| **Pasos** | 1. Confirmar la fecha exacta de caducidad y pedir la renovación. 2. Preparar sin licencia el script de F1-T1 y los modelos de F0-T4. 3. Ejecutar en el orden del apartado 3.4. 4. Exportar a texto lo del apartado 3.6. 5. Anotar qué quedó sin hacer |
| **Entregable** | Carpeta de resultados con las trazas, las figuras y la nota de entorno |
| **Aceptación** | Están al menos los puntos 1 y 2 del orden de prioridad |
| **Abaqus** | Sí |
| **Confirmación** | No |

## 4. F0-T1. Recuperar los arreglos de robustez

### 4.1 Los cuatro defectos y su corrección

#### Criterio tensional con compresión

El criterio tensional puntual exige que la tensión normal supere la resistencia en **todos** los puntos del camino:

$$t\,\sigma_{nn}(x)\ge\sigma_c\quad\forall x\in[0,l]\qquad\Longrightarrow\qquad t_{SC}(l)=\frac{\sigma_c}{\min_{[0,l]}\sigma_{nn}} .$$

Si algún punto tiene $\sigma_{nn}\le0$, ningún factor positivo cumple la condición en ese punto y $t_{SC}=+\infty$.

| | Antes | Después |
|---|---|---|
| Condición | `max(snn) > 0` | `min(snn) > 0` |
| Camino que empieza traccionado y entra en compresión | Divide por un mínimo negativo. Por ejemplo, $70/(-10)=-7$. El criterio acoplado toma el máximo de ese negativo y $t_{EC}$: la restricción tensional desaparece y el factor queda gobernado sólo por la energía. El optimizador puede elegir una grieta que la tensión no admite | `inf` |
| Camino traccionado | El mismo valor | El mismo valor |

#### Dominio XFEM en ensamblajes con varias instancias

`generate_crack` recorre las instancias y acumula sus elementos, pero construye el dominio con los de la última, `e1`. La lista acumulada no se puede pasar tal cual: `regionToolset.Region` rechaza una lista de Python con `TypeError: elements; found tuple, expecting MeshSequence`.

La corrección concatena los `MeshElementArray` de cada instancia con el operador `+`, que devuelve otra secuencia de malla, y pasa el resultado a `Region`. Con una sola instancia el dominio es el mismo de antes.

Lección para el código nuevo: las regiones de Abaqus se construyen con secuencias de malla, no con listas de Python.

#### Caché del análisis sin grieta

Hoy el ODB `-without` se reutiliza si existe un archivo con ese nombre. Si se edita el `.inp` o el paso, se usan resultados antiguos sin aviso. La corrección añade tres funciones:

| Función | Qué hace |
|---|---|
| `uncracked_job_key` | Huella SHA-256 del contenido del `.inp` y del nombre del paso |
| `is_uncracked_job_valid` | Comprueba que existen el ODB y la clave guardada y que la clave coincide. Al reutilizarlos no vuelve a leer el `.sta` ni comprueba el contenido del ODB |
| `job_completed` | Busca la frase de éxito en cualquier lugar del `.sta` antes de escribir la clave de un análisis recién ejecutado |

Si la huella no coincide, se borran los archivos `-without` y se resuelve de nuevo. La huella sólo se escribe cuando el análisis termina. Los ODB anteriores al cambio no tienen huella y se recalculan una vez.

En la ejecución por lotes, `job.status` no informó de `COMPLETED` tras `waitForCompletion()`. El commit busca la frase de éxito en el `.sta`. La clave acredita las entradas cubiertas por la huella. F2-T1 comprobará además la terminación de cada análisis y que el ODB se abre y contiene el paso, el frame y los campos requeridos. [Anexo C](anexos/C-revisiones-8-diciembre.md).

Límite conocido: no se calcula la huella de los archivos incluidos con `*INCLUDE`. Pasa a F2-T1.

#### Rutas

Las rutas se construyen con `os.path.join` y la carpeta de salida con `os.makedirs`, en lugar de concatenar cadenas y recortar la última barra. `remove_files` une la ruta y no intenta borrar carpetas. Los ejemplos pasan `os.getcwd()` y `os.path.join(inpFilePath, 'compFiles')`. Así funcionan con y sin barra final.

### 4.2 Una corrección de documentación incluida en el commit

La trampa 3 de `AGENTS.md` y la página de XFEM de la wiki en inglés recomiendan `precision=DOUBLE_PLUS_PACK`. Esa opción pertenece a `explicitPrecision`, que la documentación describe para Abaqus/Explicit. No se ha encontrado en ella una frase que diga que Abaqus/Standard calcula siempre en doble precisión, así que el plan no lo afirma.

En los dos análisis se pide `nodalOutputPrecision=FULL`. `U` y `RF` se leen con `dataDouble`. La revisión de `66ec51b` retiraba la recomendación de Explicit, pero su `AGENTS.md` y las dos páginas XFEM afirman que Standard siempre resuelve en doble. F0-T5 revisa las tres páginas, se recupere o se rehaga el cambio. La precisión almacenada y cómo se accede a cada campo sí se pueden comprobar.

Dos matices, comprobados en Abaqus 2024 el 7 de diciembre ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)):

- `NFORC1` y `NFORC2` se leen con `.data` cuando se encuentra una contribución de un nodo con carga. Ese acceso falla sobre un valor doble, como los observados en los ODB de referencia. El apartado 5.6 detalla la cobertura.
- `explicitPrecision` vale hoy `DOUBLE` en el análisis sin grieta y `SINGLE` en el análisis con grieta. No tiene efecto: los dos ODB guardan los campos en doble precisión. Igualarlo es limpieza, en F2-T1.

### 4.3 Pruebas unitarias

El commit añade `test/test_ffmcracking.py`: 15 pruebas que sustituyen los módulos de Abaqus por dobles propios. Diez fallan con el código actual. Se lanzan con:

```text
abaqus python -m unittest discover -s test -v
```

Lección para el código nuevo: la primera versión usaba `unittest.mock`, que según esa sesión no estaba disponible en el Python de Abaqus. Hay además un motivo que no depende de esa observación: no forma parte de la biblioteca estándar de Python 2.7, el de Abaqus 2023 y anteriores. Las pruebas usan dobles escritos a mano. [07](07-validacion-y-pruebas.md) lo recoge como requisito.

### 4.4 Validación hecha el 4 de diciembre

Abaqus 2024, por lotes, sobre copias limpias de los ejemplos:

| Caso | Resultado | Qué comprueba |
|---|---|---|
| Ejemplo 1 | `3.9020145683789984` | Igual a la referencia |
| Ejemplo 1, segunda vez | Reutiliza el análisis sin grieta | La caché funciona |
| Ejemplo 1 con `U2 = 0.02` | Se invalida la caché y el factor es `1.9510072841894992`, la mitad | La huella detecta el cambio. Proporcionalidad |
| Ejemplo 2 | 15 evaluaciones con un solo análisis sin grieta. `3.768753961923839` en `L = 2.1788` | El flujo completo con la visualización |
| Modelo de dos instancias | El `.inp` generado enriquece 40 + 40 elementos, un conjunto por instancia | El dominio XFEM |

El modelo de dos instancias y las figuras se borraron. Para F0-T4 se prepara un modelo nuevo.

### 4.5 Lo que el arreglo no resuelve

| Límite | Efecto | Dónde se trata |
|---|---|---|
| Nodos de contorno identificados sólo por la etiqueta | $RE$ puede salir mal con varias instancias, sin aviso | F0-T4 |
| `NFORC` leído con `.data` | Falla al leer una contribución doble seleccionada. Un nodo de referencia sin contribuciones elementales puede perder su fuerza sin ese aviso | F0-T4, apartado 5.6 |
| El optimizador bayesiano recibe `inf` tal cual | Si un camino entra en compresión, el valor infinito entra en el ajuste. No ocurre en los ejemplos: su camino está traccionado | La Fase 1 lo acota sin modificar el optimizador actual (F1-T2 y F1-T4); un filtrado interno correspondería a la ampliación futura F1-T9. Hasta entonces, limitar el intervalo de búsqueda a la zona traccionada, como propone [02](02-arquitectura-y-configuracion.md#valores-no-finitos-y-respaldo) |
| Archivos de `*INCLUDE` fuera de la huella | Un cambio en ellos no invalida la caché | F2-T1 |
| La huella no incluye lo que el propio código añade al modelo | Si una versión posterior pide más salidas, como `S` o las energías, un ODB antiguo sin ellas sigue pareciendo válido y la lectura falla | F2-T1: la huella incluye la lista de salidas pedidas y la precisión |
| Rutas relativas | Tras el primer `chdir`, la importación, otro cambio de carpeta o la lectura posterior pueden volver a componer una ruta relativa desde el directorio equivocado | F2-T1 resuelve ambas rutas al entrar, recupera el directorio incluso si hay error y contrasta dos llamadas consecutivas |
| Un análisis que no termina bien | Si el análisis sin grieta falla, no se escribe la huella, pero su ODB se abre igualmente. El análisis con grieta no se comprueba nunca. Un ODB a medias se lee como si estuviera completo | F2-T1 |
| El dominio XFEM son todas las instancias | Puede incluir elementos o materiales incompatibles | F2-T1 selecciona un dominio básico de elementos compatibles. F2-T2 permite delimitarlo por instancia o conjunto |
| El criterio tensional y el material aceptan datos inválidos | Con el arreglo un perfil sólo de $+\infty$ da factor cero. Un $+\infty$ mezclado con valores finitos puede pasar, un mínimo NaN da infinito y tipos incompatibles pueden lanzar una excepción. Un VisError convertido en ceros parece compresión. Con resistencia normal nula ya falla la construcción del material | F2-T1 valida las propiedades activas antes de calcular cantidades derivadas y la longitud, cobertura, tamaño y finitud del perfil antes del criterio. Conserva el contexto de la lectura fallida |
| El nombre del modelo quita cuatro caracteres al archivo | Puede truncar el nombre o hacer coincidir dos trabajos | F2-T1 usa `os.path.splitext` |

Las seis últimas filas salen de la revisión del 8 de diciembre, que leyó el commit retirado línea a línea. Ninguna invalida la validación del día 4: los ejemplos no pasan por esos casos. Se anotan en el borrador del pull request como límites conocidos.

Para un camino con alguna tensión normal no positiva, el valor físico del criterio puntual es $+\infty$. El código actual puede devolver un número negativo y dejar que la energía gobierne una candidata inadmisible. Pasar infinito al optimizador heredado tampoco garantiza un aviso ni un ajuste válido. Los fallos de lectura o de material se comunican como errores de evaluación.

### 4.6 Pasos

**Estado al 13 de diciembre.** La etiqueta local `rescate-66ec51b` conserva el commit original. El [PR #22](https://github.com/israelgarcia86/FFMcracking/pull/22) documenta la recuperación y las comprobaciones del 10 de diciembre. Quedan la revisión y la integración en `main`. La validación de F0-T4 con dos instancias necesita el arreglo del dominio incluido en ese PR o su equivalente si se decide rehacerlo.

1. Proteger el commit con una etiqueta local. Hecho con `rescate-66ec51b`.
2. Confirmar la rama de trabajo y la de publicación, según la regla 5 de `AGENTS.md`.
3. Crear la rama desde `main` y traer el commit con `git cherry-pick 66ec51b`. Puede haber conflicto en `AGENTS.md`, que el commit modifica en sus apartados 6, 10 y 12 y `main` en el 2.
4. Lanzar las pruebas unitarias con Abaqus y con un Python 3 corriente.
5. Repetir los ejemplos 1 y 2 en copias limpias bajo `samples/` que conserven la ruta a `src/` (con la misma lista de longitudes o estado RNG en el 2) y comprobar la proporcionalidad N4 en ambas ramas con carga doble. Antes de que `F1-T3` añada el argumento `details=`, leer las dos ramas desempaquetando la lista `[t_CC, t_SC, t_EC]` y obtener $RE$ y $DE$ mediante un pequeño guion auxiliar sobre `evaluate_RE` y `evaluate_DE` (como en `F1-T1`; la referencia de energía de `07` en el ejemplo 1 está condicionada a `ALLAE`). Comparar ambos factores, $RE$ y $DE$ con la referencia y las tolerancias fijadas de antemano.
6. Pull request a `main` con la plantilla del repositorio. Hay un borrador en [09](09-issues-propuestos.md).
7. Esperar la revisión de Israel: a diferencia de los pull requests anteriores, éste cambia la lógica.
8. `graphify update .`

Si se decide no recuperarlo (P1), `F0-T4` adelanta el arreglo del dominio XFEM y el módulo de dobles en `test/`, `F1-T4` asume el criterio tensional y los otros dos arreglos (caché y rutas) pasan a los primeros pasos de `F2-T1`. Las lecciones de este apartado siguen valiendo.

| | |
|---|---|
| **Para qué** | Recuperar los cuatro arreglos y documentar los casos que sus pruebas cubren |
| **Pasos** | Los del apartado 4.6 |
| **Entregable** | `main` con el criterio tensional corregido, el dominio XFEM completo, la caché validada, las rutas portables, las pruebas unitarias y la nota de precisión revisada en F0-T5 |
| **Aceptación** | Pruebas unitarias N1 superadas. Regresión N3 en copias limpias (ejemplo 1 reproduce `3.9020145683789984` y sus ramas/energías obtenidas mediante el desempaquetado y auxiliar sobre `evaluate_RE`/`evaluate_DE`, con `ALLSE` condicionada a `ALLAE`; ejemplo 2 reproduce con longitudes registradas) y proporcionalidad N4 en ambas ramas con carga doble. Pull request aprobado y fusionado |
| **Abaqus** | Sí: ejemplos 1 y 2 (copias limpias) y carga doble N4 |
| **Confirmación** | **Sí**: rama elegida por Manuel y revisión de Israel |

## 5. F0-T4. Nodos de contorno por instancia y etiqueta

El [10 de diciembre, Israel aprobó el enfoque del #17](https://github.com/israelgarcia86/FFMcracking/issues/17#issuecomment-7590945146). Señaló que, al iniciar una grieta en presencia de otras o al simular crecimiento, hay que excluir las instancias auxiliares que definen la geometría XFEM de la extracción de trabajo. Sugirió identificarlas por un prefijo como `crack`. El diseño del apartado 5.4 adopta la exclusión por identidad y función. La observación de Israel es preventiva. Su comentario no aporta una comprobación en Abaqus de qué datos de esa instancia llegan al ODB.

### 5.1 Por qué importa

FFMcracking calcula la energía liberada con la reciprocidad de Betti sobre los nodos con condiciones de contorno ([01](01-fundamentos-comunes.md)):

$$RE=\frac12\sum_{i\in\text{CC}}\left(\mathbf{u}^{(2)}_i\cdot\mathbf{F}^{(1)}_i-\mathbf{u}^{(1)}_i\cdot\mathbf{F}^{(2)}_i\right).$$

Cada término combina el desplazamiento y la fuerza **del mismo nodo** en los dos estados. Si se mezclan valores de nodos distintos, la suma deja de ser la energía liberada.

En Abaqus, la etiqueta de un nodo sólo es única dentro de su instancia. Dos instancias de la misma pieza tienen exactamente las mismas etiquetas, y dos piezas malladas por separado empiezan las dos en 1. Un nodo queda identificado por el par (instancia, etiqueta).

### 5.2 Qué hace hoy el código

| Función | Qué hace | Dónde está el problema |
|---|---|---|
| `extractNodesForce`, `extractNodesDesp` | Guardan la etiqueta de cada nodo de las regiones con cargas o condiciones de contorno | Pierden la instancia |
| Las dos anteriores | Buscan la región por nombre entre superficies y conjuntos del ensamblaje | Ignoran el estado efectivo en el paso. Una región sin nombre utilizable falla. Un nombre desconocido puede reutilizar la región anterior y omitir la nueva porque sus etiquetas ya están en la lista. Una carga de volumen puede tener región y sigue requiriendo trabajo de volumen |
| `union` | Une las dos listas sin repetir etiquetas | Dos nodos de instancias distintas con la misma etiqueta quedan en una sola entrada |
| `extractDespForcefromNodes` | Recorre **todos** los valores de `U`, `RF`, `NFORC1` y `NFORC2` del ODB y se queda con los que tienen una etiqueta de la lista | Un nodo de otra instancia con la misma etiqueta sobrescribe `U` y `RF`, o suma su `NFORC` |

Cada `list.index` y cada `in` recorren la lista. Se piden y recorren las colecciones `NFORC` incluso sin nodos cargados. El acceso a `.data` ocurre sólo cuando coincide una etiqueta. Los ceros iniciales pueden ocultar un nodo que jamás se encontró.

`Compute_crit_factor_FFM` obtiene las listas de contorno antes de insertar la grieta candidata y usa las mismas listas en los dos ODB. `generate_crack` crea una pieza alámbrica `Crack` y una instancia `Crack-Instance`, cuyas aristas definen `crackLocation` en el ensamblaje. Tomar las instancias antes de insertar esa geometría deja fuera a la recién creada del dominio enriquecido. Si ya hay otras geometrías auxiliares en el modelo, esa regla temporal no distingue su función. El selector del dominio se trata en [F2-T1 y F2-T2](04-fase2-generalizacion.md#10-plan-paso-a-paso).

### 5.3 Cuándo falla

| Modelo | Efecto de identificar únicamente por etiqueta |
|---|---|
| Una instancia, como los dos ejemplos | La etiqueta identifica al nodo. Una carga aplicada todavía puede fallar en la lectura del campo |
| Varias instancias sin etiquetas repetidas | No hay colisión en esa numeración |
| Varias instancias con etiquetas repetidas | La extracción puede mezclar nodos y falsear $RE$. También puede coincidir por casualidad con el resultado correcto |

El tercer caso llega con la Fase 2: interfases, laminados, adhesivos y fibra–matriz se modelan con frecuencia como varias piezas.

### 5.4 Diseño

**Opción A, clave compuesta.** Contrato propuesto para la extracción de trabajo en el paso `nameStep`.

- `extractNodesForce(modelObject, nameStep)` y `extractNodesDesp(modelObject, nameStep)` devuelven claves únicas `(instancia, etiqueta)`. La unión conserva el orden de las claves. Incluir condiciones creadas en `Initial` y propagadas o modificadas que sigan activas. Excluir las suprimidas, las futuras y las desactivadas. El acceso al estado efectivo en la API de cada versión está por comprobar.
- Resolver tuplas de región importadas y objetos de CAE por propietario, tipo y nombre, con sus nodos y, en su caso, puntos de referencia. Rechazar regiones desconocidas, ambiguas o vacías y cargas de volumen, aun con región explícita. El mensaje identifica el objeto, su tipo y el paso.
- `extractDespForcefromNodes(frame, nodosDesp, nodosForce, nodosUnion, odb=None)` devuelve fuerzas y desplazamientos en el orden de la unión (contrato mínimo de doble N1: atributos `nodeLabel`, `instance`, `precision`, `data`, `dataDouble`). Emparejar `instanceName` del modelo con el nombre real en el ODB obtenido de `odb.rootAssembly.instances` (o del objeto de instancia si `odb` no se pasa). Usar la coincidencia exacta y aceptar variantes de caja sólo si la correspondencia es única. Antes de leer `value.instance.name` comprobar que exista la instancia. La representación ODB de los nodos de ensamblaje está por comprobar. Una instancia ausente o ambigua lanza `ValueError`.
- Para ambos frames, exigir `U` en las claves necesarias, `RF` donde se use la reacción y contribuciones `NFORC1/2` donde se reconstruya la fuerza elemental. Comprobar la precisión declarada de cada valor y elegir `dataDouble` o `data`. Una precisión desconocida, clave ausente o contribución imposible de reconstruir lanza `ValueError` identificando campo, nodo y estado.
- Construir las claves admitidas sólo a partir de cargas y condiciones de contorno activas del modelo físico y usar la misma lista ordenada para los dos estados. En cada ODB, resolver por separado la correspondencia de esas claves. Un valor de campo que queda fuera de ellas se ignora antes de leer sus datos, aunque repita una etiqueta. La comprobación de presencia se aplica a los nodos físicos esperados. Una instancia auxiliar puede faltar en el ODB.
- Cuando el generador conozca una instancia auxiliar de `crackLocation`, pasar su identidad exacta dentro del modelo al resolver las regiones. Si una carga o condición activa apunta a esa geometría, señalar la condición y el paso con un error explícito para evitar descartar trabajo en silencio. Conservar las piezas físicas con nombres como `Crack-Plate`. En F2-T2 se registrarán las instancias auxiliares que crea cada estado y se definirá cómo identificar las preexistentes en modelos importados mediante metadatos verificables de Abaqus o una declaración explícita del modelo. Las grietas y los nodos físicos de la malla enriquecida conservan su papel en el cálculo. Los nodos duplicados en un contorno cortado se tratan como caso distinto en la tabla de puntos de referencia y restricciones de este apartado.


**Opción B, subconjuntos del ODB.** Pedir los valores sólo en los conjuntos de nodos del ODB con `getSubset(region=...)`, en lugar de recorrer el modelo entero y filtrar. Evita mezclar nodos ajenos y es más rápido. Sigue necesitando la clave compuesta para emparejar los nodos de los dos estados. Exige traducir cada región del modelo a su conjunto del ODB, también en mayúsculas, y comprobar qué ocurre con las superficies.

**Propuesta:** A primero, porque es el cambio mínimo y conserva el flujo. B como mejora de rendimiento si F0-T2 muestra que la extracción pesa.

**Puntos de referencia y restricciones.** El balance actual sólo incluye el trabajo de fuerzas en $x$ e $y$. Los siguientes casos requieren tratamiento específico.

| Caso | Qué falta | Efecto |
|---|---|---|
| Un momento, o un giro impuesto, en un punto de referencia acoplado | El trabajo del giro con el momento exterior total (aplicado y/o de reacción según el grado de libertad), $\tfrac12\left(\theta_2M_1-\theta_1M_2\right)$. Con el mismo momento $M$ en los dos estados vale $M(\theta_2-\theta_1)/2$, que no es nulo aunque el punto no se traslade | $RE$ incompleto, sin aviso |
| Una fuerza aplicada en un punto de referencia | El código obtiene la fuerza de los nodos cargados sumando `NFORC`, y ese nodo no pertenece a ningún elemento | La fuerza saldría nula y el trabajo de la carga se perdería. La documentación define `NFORC` como fuerzas en los nodos de un elemento, lo que apoya la deducción; no se ha probado |
| Un nodo cargado que además está ligado por una restricción, como un acoplamiento o una unión rígida entre superficies | La suma de `NFORC` cambiada de signo incluye entonces la fuerza de la restricción, no sólo la carga | $RE$ erróneo, sin aviso. Por comprobar en Abaqus |
| Un contorno con carga o con desplazamiento impuesto que la grieta candidata corta | En los elementos cortados Abaqus añade nodos duplicados; no se sabe cómo aparecen sus fuerzas en `NFORC` y `RF` | Por comprobar en Abaqus. Hasta entonces, la grieta no debe llegar a un contorno con condiciones |

F0-T4 detecta y rechaza de inmediato puntos de referencia en las regiones de cargas y condiciones (incluso si sólo aparecen en `referencePoints`), fuerzas y momentos en esos puntos, así como traslaciones y giros impuestos por su mediación. Además realiza comprobaciones mínimas en Abaqus para los dos casos no probados de la tabla anterior (nodo cargado ligado por `modelObject.constraints` y grieta que corta un contorno activo produciendo entradas duplicadas `(instancia, etiqueta)` en `U`/`RF`), fijando su detección y rechazo explícito si se confirman sin soporte. Para admitir puntos de referencia en F2-T1 habrá que medir una sola vez el trabajo exterior total, incluida la rotación cuando corresponda, y comprobarlo en un caso independiente. `UR3` y `RM3` son las salidas escalares de giro y momento de reacción. El momento aplicado también entra cuando corresponde.

### 5.5 Cómo se valida

Pruebas con dobles y dos modelos en Abaqus, con dos requisitos.

- **Comparar $RE$, no sólo el factor.** Si en el caso manda la tensión, un $RE$ equivocado cambia $t_{EC}$ sin cambiar $t_{CC}=\max(t_{SC},t_{EC})$. Se comparan $RE$, $t_{SC}$ y $t_{EC}$ por separado.
- **Control negativo.** Comparar los dos extractores sobre los mismos frames válidos. La única diferencia será la identidad por etiqueta o por el par de instancia y etiqueta. Exigir un fallo numérico del primero con alguna permutación. Un job fallido o una placa sin el corte previsto invalida la comparación.

**Prueba unitaria.** Dobles de dos instancias cuyos nodos de contorno, los que aportan trabajo, comparten etiqueta y tienen valores distintos en el estado con grieta. Se lanza con los dos órdenes. Con el código actual falla en al menos uno; con la corrección, los dos dan la suma correcta.

**Modelo en Abaqus.** Dos copias de la placa como dos instancias de la misma pieza, separadas en el espacio y sin contacto, cada una con sus condiciones de contorno. La grieta sólo corta la copia A.

| Instancia | Grieta | Contribución correcta a $RE$ |
|---|---|---|
| A | Sí, la del ejemplo 1 | La del modelo de una instancia |
| B | No | Nula: B no cambia entre los dos estados |

Preparar ambos estados con el dominio XFEM corregido. Verificar el corte en A y que B conserva su respuesta. En los mismos frames exigir $RE_A\simeq RE_{\rm ref}\gt0$, $RE_B\simeq0$ y coincidencia de las ramas con el caso de una sola copia y la misma malla. Para la contribución cercana a cero se fija una tolerancia absoluta en unidades de energía.

Pasar los mismos registros a los dos extractores. Anotar el orden real en cada campo. Si el antiguo acierta al conservar A, invertir los registros en los dobles o situar el corte en la otra copia y verificarlo antes de repetir. Si se difiere F0-T1, el modelo de control debe prescribir o verificar un dominio que enriquezca la copia cortada. El resultado previo del extractor sobre esos frames es el control.


Hay una asimetría que la prueba unitaria debe cubrir por separado. `U` y `RF` se **sobrescriben** con el último valor leído; `NFORC` se **acumula**. Con cargas aplicadas, dos nodos con la misma etiqueta suman sus fuerzas en lugar de pisarse.

Con una malla gruesa, para que el modelo completo tenga menos de 1000 nodos, cabe en la edición de aprendizaje si la licencia ha caducado. La referencia es entonces el modelo de una instancia con la misma malla gruesa.

### 5.6 La lectura de `NFORC` en los nodos con carga

`extractDespForcefromNodes` trata distinto los nodos con desplazamiento impuesto y los nodos con carga aplicada. En los primeros toma la reacción `RF`. En los segundos resta la suma de `NFORC1` y `NFORC2` de los elementos que comparten el nodo. Los dos ejemplos sólo tienen desplazamientos impuestos, así que la segunda rama no se ha ejecutado nunca.

El 7 de diciembre se comprobó en Abaqus 2024, sobre los ODB del ejemplo 1 y sobre modelos mínimos ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)):

| Qué | Resultado | Consecuencia |
|---|---|---|
| Precisión de `NFORC` con `nodalOutputPrecision=FULL` | Doble, igual que `U`, `RF` y `S` | No hay pérdida de precisión que corregir |
| Lectura con `.data`, como hace hoy el código | `OdbError: Data is double precision. Use dataDouble()` | Falla al acceder a una contribución doble seleccionada. La ausencia de contribuciones en un punto de referencia puede pasar inadvertida |
| Significado de la suma de `NFORC` en un nodo, cambiada de signo | Es la fuerza exterior total sobre el nodo: la carga aplicada, también si viene de una presión repartida, más la reacción si la hay | La idea del código es correcta en los nodos que sólo tienen carga |
| Nodo con carga y con desplazamiento impuesto | El código suma `RF` y la suma de `NFORC` cambiada de signo, que ya la incluye: la reacción se cuenta dos veces | Error en $RE$ si ese desplazamiento impuesto no es nulo. En un apoyo o una simetría el término se multiplica por un desplazamiento nulo y no se nota |

Corrección propuesta, en el mismo cambio que la clave compuesta:

1. Elegir `dataDouble` o `data` según la precisión de `U`, `RF`, `NFORC1` y `NFORC2` y comprobar que el frame cubra las claves esperadas.
2. En los nodos con carga, tomar como fuerza exterior sólo la suma de `NFORC` cambiada de signo, sin añadirle `RF`.
3. No leer `NFORC` si no hay ningún nodo con carga.
4. En un doble de nodo compartido, usar $u_1=u_2=1$, carga aplicada $P=5$ y reacciones $R_1=3$, $R_2=1$. El trabajo correcto es $(8-6)/2=1$. Al añadir las reacciones una segunda vez se obtiene $(11-7)/2=2$.

Una alternativa para las cargas concentradas es la salida `TF`, que la documentación define como la suma de la reacción y de las cargas puntuales del nodo, y que el código ya pide. No sirve para una presión repartida, que no es una carga puntual: ahí sigue haciendo falta `NFORC`. Queda como opción a comparar en F2-T1.

F0-T4 incorpora un modelo real con fuerza puntual y apoyos homogéneos. Sea $U_i$ la energía almacenada total del estado $i$, incluida `ALLAE` si procede (o usar integración completa sin esa contribución). Con fuerza prescrita se espera $RE=U_2-U_1$; con desplazamiento prescrito, $RE=U_1-U_2$. F2-T1 añade presión y control mixto. En este último, para una carga exterior conservativa fija $\mathbf P$, comparar con $RE=\Pi_1-\Pi_2=U_1-U_2+\mathbf P^\mathsf{T}(\mathbf u_2-\mathbf u_1)$, incluyendo el trabajo de las cargas repartidas por su integral cuando proceda.

### 5.7 Ficha de la tarea

| | |
|---|---|
| **Para qué** | Que la energía liberada sea correcta en modelos con varias instancias o con cargas aplicadas, que la Fase 2 necesita |
| **Pasos** | 1. Registrar el acuerdo de Israel y su observación sobre las instancias auxiliares (#17). 2. Implementar el contrato de 5.4 y sus rechazos inmediatos de puntos de referencia, además de la detección de `modelObject.constraints` sobre nodos cargados y de claves duplicadas por corte de contorno si se confirman sin soporte. Si F0-T1 se difiere, preparar aquí los dobles de extracción. 3. Crear y archivar los archivos `.inp` de prueba necesarios para confirmar las correcciones (modelo de dos instancias con etiquetas repetidas, modelo con fuerza puntual y apoyos homogéneos, y los dos `.inp` mínimos de nodo cargado con restricción y grieta cortando contorno activo) y comprobar además una condición propagada desde `Initial`, otra modificada y otra desactivada, un punto de referencia, una región desconocida y una carga de volumen con región. 4. Ensayar los dos órdenes, el nodo con trabajo duplicado y los dos niveles de precisión. Añadir dobles con una geometría auxiliar que comparte etiqueta, una pieza física cargada llamada `Crack-Plate`, un ODB donde la geometría auxiliar no aparece y una condición mal asignada a la instancia auxiliar conocida. 5. Contrastar con los ejemplos y los dos modelos `.inp` de 5.5–5.6 |
| **Entregable** | Cambio en `FFMcracking.py`, prueba unitaria y archivos `.inp` de los modelos de validación |
| **Aceptación** | En copias limpias bajo `samples/`, conservar $t_{SC},t_{EC},RE,DE$ (obtenidos antes de `details=` desempaquetando la lista devuelta y con auxiliar sobre `evaluate_RE`/`evaluate_DE`, con `ALLSE` condicionada a `ALLAE`) y el factor acoplado del ejemplo 1 con tolerancias fijadas de antemano. Para el ejemplo 2 comparar la misma lista de longitudes o restablecer el mismo estado aleatorio. En dos copias, propuesta de tolerancia relativa $10^{-6}$ respecto de la referencia no nula y absoluta $10^{-6}RE_{\rm ref}$ para B. Ambos órdenes pasan con la clave compuesta y el extractor anterior falla numéricamente en al menos un orden sobre los mismos datos. La fuerza puntual reproduce la diferencia de energía con su signo. Los casos excluidos (y, si se confirman sin soporte, restricción y corte de contorno) dan un diagnóstico específico |
| **Abaqus** | Sí, para los ejemplos, el modelo de dos copias, el caso de fuerza puntual y las dos comprobaciones mínimas de restricción y contorno cortado |
| **Confirmación** | Israel aprobó el enfoque del #17. La implementación, las regresiones y la revisión del futuro PR siguen pendientes |

En los dobles, los campos de trabajo y $RE$ deben coincidir con la referencia al añadir o quitar los valores ajenos, en ambos órdenes. El nodo físico de `Crack-Plate` debe aportar su trabajo y una condición asignada a una instancia auxiliar conocida debe fallar con diagnóstico. En el modelo de dos copias se registrará si Abaqus incluye en el ODB la instancia auxiliar de la candidata o publica valores nodales suyos. La comprobación de una referencia ya agrietada se hace en F3-T1.

## 6. F0-T5. Correcciones de documentación

| Qué | Dónde | Estado |
|---|---|---|
| La precisión de Standard y `DOUBLE_PLUS_PACK` | Trampa 3 de `AGENTS.md` y páginas XFEM de la wiki en los dos idiomas | Revisar las tres incluso si se recupera `66ec51b`. Indicar el alcance de `explicitPrecision`, la precisión almacenada y cómo se lee cada campo |
| Los defectos descritos como pendientes | `AGENTS.md` apartado 6, README y wiki | Corregido en `66ec51b` |
| Los valores de referencia del 4 de diciembre | `AGENTS.md` apartado 12 | Estaban en `66ec51b` |
| Nodos de contorno por instancia y lectura de `NFORC` | `AGENTS.md` apartado 6, como trampas nuevas hasta que F0-T4 se fusione | Pendiente |
| La ventana de licencia | Apartado 10 de `AGENTS.md`, junto a la VPN | Pendiente. Es un dato del entorno de Manuel: decidir con Israel si va al repositorio |
| `doc/README.md` vacío | `doc/` | Pendiente. Propuesta: un índice breve que enlace la wiki, el artículo de [García y Mantič (2025)](10-referencias.md#garcia2025) y la tesis de Israel, o borrar la carpeta. Lo decide Israel |
| Grafo de código | `graphify-out/` | `graphify update .` tras cada cambio en `src/` |

| | |
|---|---|
| **Para qué** | Que la documentación no recomiende nada incorrecto ni describa como pendiente lo que ya está hecho |
| **Pasos** | Los de la tabla anterior, en el mismo pull request que el código que documentan |
| **Entregable** | `AGENTS.md`, README y wiki en los dos idiomas coherentes con `main` |
| **Aceptación** | Las tres páginas describen la precisión de salida y su lectura. No recomiendan `DOUBLE_PLUS_PACK` para Standard ni afirman que su aritmética interna sea siempre doble. Los defectos corregidos no aparecen como pendientes |
| **Abaqus** | No |
| **Confirmación** | Sólo para los cambios en las reglas de `AGENTS.md` |

## 7. F0-T2. Entorno y ejecución base

| | |
|---|---|
| **Para qué** | Tener medidas con las que dimensionar el resto del plan |
| **Pasos** | 1. Revisar la configuración de git: la URL del remoto no debe llevar credenciales. Revocar el token que aparece en ella y usar el gestor de credenciales. 2. Lanzar las pruebas unitarias, si F0-T1 ya está. 3. Ejecutar copias limpias bajo `samples/`, registrar las longitudes del ejemplo 2 y comprobar que existen las dos imágenes de contorno por ejemplo y la curva de optimización del segundo. 4. Anotar versión de Abaqus, núcleos y **tiempo de un análisis** sin grieta y con grieta. 5. Anotar los límites de la licencia: fecha de caducidad, análisis simultáneos y necesidad de VPN. 6. Adelantar F4-T1: `abaqus verify -user_std` (y, si se opta por la vía Abaqus, ejecutar un ejemplo pequeño de los autores mientras dure la licencia) |
| **Entregable** | Nota de entorno con los tiempos y figuras de los dos ejemplos |
| **Aceptación** | El ejemplo 1 reproduce las dos ramas, las energías (desempaquetando `t_SC`, `t_EC` de la lista devuelta y `RE`, `DE` mediante un auxiliar sobre `evaluate_RE`/`evaluate_DE`, con `ALLSE` condicionada a `ALLAE`) y el factor acoplado `3.9020`. El ejemplo 2 se puede repetir con las longitudes registradas. Están las figuras previstas y se conoce el tiempo por análisis y la fecha de caducidad |
| **Abaqus** | Sí |
| **Confirmación** | No |

Con el tiempo por análisis, los presupuestos del plan se convierten en horas: unos 60 análisis en F1-T1, del orden de 100 en un crecimiento de diez pasos.

## 8. F0-T3. Abrir la discusión con Israel

| | |
|---|---|
| **Para qué** | Acordar el enfoque antes de programar, como pidió Israel |
| **Pasos** | Seguir las respuestas en el [registro de 09](09-issues-propuestos.md). El PR #22 y las consultas #17 y #19 se abrieron el 10 de diciembre. Las propuestas de Fase 2 (#20), crecimiento (comentario en #5) y trayectoria (#21) también están publicadas. Registrar las respuestas y las opciones provisionales por tema, y consultar con Israel la renovación de licencia o las máquinas del grupo |
| **Entregable** | Issues abiertos y decisiones anotadas |
| **Aceptación** | Registrar D2 (configuración), cómo se pospone D1 (mantener `'bayesian'` hasta la comparación de F1-T10/H3), qué cambios compartidos en la función central han sido autorizados y el plan de licencia. Los cambios compartidos esperan esa autorización; el trabajo independiente sigue con los valores por defecto. D5 se consulta al preparar crecimiento en H2 |
| **Abaqus** | No |

## 9. Criterio de salida

El hito H0 de [08](08-cronograma-hitos-y-riesgos.md) se cumple con:

- [ ] Commit `66ec51b` recuperado en `main` con sus pruebas.
- [ ] Documentación coherente con `main` (F0-T5).
- [ ] Nota de entorno con tiempos, figuras de los ejemplos y fecha de caducidad de la licencia.
- [ ] Barrido global de F1-T1 hecho y exportado.
- [ ] Borradores iniciales 1, 2 y 7 tramitados según F0-T3, con respuestas y aprobaciones pendientes identificadas.

Dos salidas parciales, que se anotan como tales y no como H0 cumplido:

| Situación | Qué se anota | Consecuencia |
|---|---|---|
| Se decide rehacer los arreglos en lugar de recuperarlos | H0 parcial | Los arreglos pasan a F2-T1 y el del criterio tensional a F1-T4 (P1); F0-T4 adelanta el arreglo del dominio XFEM y el módulo de dobles en `test/` |
| La licencia caduca antes del barrido | H0 parcial | Se aplica P10. La Fase 1 sigue con el banco sin Abaqus y F1-T1 queda pendiente |

F0-T4 no forma parte de H0: tiene que estar fusionada antes de H4.

## 10. Riesgos propios de la fase

Están en el registro de [08](08-cronograma-hitos-y-riesgos.md#6-registro-de-riesgos):

| # | Riesgo | Mitigación |
|---|---|---|
| RI17 | La licencia de Abaqus caduca antes de terminar el trabajo que la necesita | Campaña F0-T6. Pedir la renovación ya. Exportar a texto. Edición de aprendizaje para modelos pequeños |
| RI18 | Pérdida del commit original `66ec51b` | Cerrado en esta copia por la etiqueta local `rescate-66ec51b` |
| RI19 | $RE$ incorrecto sin aviso en modelos con varias instancias | F0-T4 antes del primer modelo con varias instancias. Hasta entonces, trampa en `AGENTS.md` |
| RI20 | La lectura de contribuciones `NFORC` dobles en nodos cargados da error | F0-T4 corrige el acceso y contrasta una fuerza puntual. F2-T1 añade presión y control mixto |

## Fuentes

- Mensaje del commit `66ec51b`, en la copia local: `git show 66ec51b`.
- Resumen de la sesión del 4 de diciembre facilitado por Manuel.
- `src/FFMcracking.py` en `main` (`1f8a017`): `extractNodesForce`, `extractNodesDesp`, `union`, `extractDespForcefromNodes`, `generate_crack` y `Compute_crit_factor_FFM`.
- Reciprocidad de Betti y criterio tensional: [01 Fundamentos comunes](01-fundamentos-comunes.md).
- Comprobaciones en Abaqus 2024 del 7 de diciembre: [Anexo B](anexos/B-comprobaciones-7-diciembre.md).
- Edición de aprendizaje de Abaqus: [Dassault Systèmes](10-referencias.md#abaqusle).
