# Anexo C. Revisiones del 8 de diciembre de 2026

[← Índice del plan](../README.md) · Anterior: [Anexo B](B-comprobaciones-7-diciembre.md) · Lista de correcciones: [`correcciones-planning.md`](../correcciones-planning.md)

El [Anexo B](B-comprobaciones-7-diciembre.md) registra las correcciones 1 a 28. Después, dos revisiones añadieron al mismo archivo las correcciones 29 a 47: una «segunda revisión», con las 29 a 37, y una «tercera pasada» de GPT-6 Astra, con las 38 a 47. A continuación, por encargo de Manuel, el plan pasó por rondas de revisión hasta dejar resueltos todos los errores técnicos, lagunas bloqueantes y matices de consistencia entre documentos. La sección C.3 registra la segunda ronda y la C.4 la tercera ronda.

Este anexo recoge las dos cosas: cómo se comprobó y aplicó cada corrección de la 29 a la 47, y qué dio cada ronda.

Las rondas del 8 de diciembre se apoyaron en lecturas del código y de las fuentes, y en resultados archivados del banco semianalítico y sintético. Las mediciones previas en Abaqus corresponden al 7 de diciembre y están descritas en el [Anexo B](B-comprobaciones-7-diciembre.md).

## C.1 Correcciones 29 a 47

Las 19 resistieron la comprobación. Ninguna era un consejo vacío. Seis corrigen afirmaciones que el propio plan hacía de más: las 38, 39, 41, 43, 45 y 47.

| # | Corrección | Qué dio la comprobación | Cómo se aplicó | Dónde |
|---|---|---|---|---|
| 29 | No hay arranque del análisis sin grieta | Cierta. Hoy sólo se crea dentro de `Compute_crit_factor_FFM`, que a continuación lanza el análisis con grieta | Función `ensure_uncracked_job`. Requiere confirmación de Israel | [02](../02-arquitectura-y-configuracion.md); [03](../03-fase1-optimizacion.md), F1-T4 |
| 30 | Dos valores de $t_{SC}$ para la misma longitud | Cierta. La estrategia usaría el perfil y la función objetivo volvería a muestrear con 100 puntos | Una sola fuente: argumento `stress_profile` | [02](../02-arquitectura-y-configuracion.md); [03](../03-fase1-optimizacion.md), apartado 7.3 y F1-T4 |
| 31 | La configuración no llega al núcleo | Cierta | Argumento `config`, flecha en el diagrama y fila en el mapa de impacto | [02](../02-arquitectura-y-configuracion.md) |
| 32 | Contrato de la visualización | Cierta. El plan ya preveía ampliarla en las fases 3 y 4; faltaba la 2 | Tabla de lo que hay fijo en el código y qué fase lo amplía | [02](../02-arquitectura-y-configuracion.md); [04](../04-fase2-generalizacion.md), F2-T4; [05](../05-fase3-crecimiento-de-grieta.md); [06](../06-fase4-phase-field.md) |
| 33 | Colisiones de jobs, carpeta de trabajo e importaciones repetidas | Cierta. La línea que cita para la importación no es ésa, pero el hecho sí | Apartado «Jobs y archivos de trabajo» | [02](../02-arquitectura-y-configuracion.md); [04](../04-fase2-generalizacion.md), apartado 8; [05](../05-fase3-crecimiento-de-grieta.md), apartado 8 y F3-T1 |
| 34 | Contratos de configuración y de caché | Ciertos y menores. Lo de `MAX_EVALUATIONS` ya estaba medio explicado | Clave con cifras significativas, también en el prototipo; forma de los límites; `GROWTH_MAX_LOAD`; banderas de extracción | [02](../02-arquitectura-y-configuracion.md); [05](../05-fase3-crecimiento-de-grieta.md); [06](../06-fase4-phase-field.md); prototipo |
| 35 | `PSILSM` describe el frente inicial | Cierta para la comparación con la propagación de Abaqus. En F1-T1 la grieta no se propaga: el frente inicial es el frente | Aviso, y longitud informada como intervalo | [05](../05-fase3-crecimiento-de-grieta.md), apartado 7.1; [03](../03-fase1-optimizacion.md), F1-T1 |
| 36 | Advertencias concretas del dosier R9 | Están en el dosier. Son lecturas de código sin ejecutar. El término de reacción no es un defecto de la subrutina: explica por qué hace falta | Tabla de advertencias por confirmar | [06](../06-fase4-phase-field.md), apartado 8.2 y F4-T3 |
| 37 | Robustez geométrica | Cierta la división por cero, que da valores no numéricos y no un error. El tamaño de hoja fijo de 1.0 está en la rama de Israel; en `main` es la longitud de la grieta | Validación de tramos y hoja a partir de la caja envolvente | [04](../04-fase2-generalizacion.md), apartado 8 y F2-T2 |
| **38** | El cruce no es el mínimo medido | Cierta. La referencia tiene que ser el menor valor observado en todo el barrido | Hipótesis HI1, valores de referencia, F1-T1 y F1-T10 | [00](../00-contexto-y-alcance.md); [03](../03-fase1-optimizacion.md); [07](../07-validacion-y-pruebas.md); [09](../09-issues-propuestos.md) |
| **39** | Ahorro del algoritmo y ahorro de la caché | Cierta. La ejecución de referencia hizo 15 peticiones en 11 longitudes | Comparación en igualdad de condiciones y contadores separados en la traza | [00](../00-contexto-y-alcance.md); [02](../02-arquitectura-y-configuracion.md); [03](../03-fase1-optimizacion.md); [07](../07-validacion-y-pruebas.md) |
| 40 | El factor no es invariante al espesor con cualquier carga | Cierta. Con una fuerza total fija y el doble de espesor, el factor se duplica | Invariante por tipo de carga | [04](../04-fase2-generalizacion.md), apartado 6.1 y F2-T1; [07](../07-validacion-y-pruebas.md), apartado 7.1 |
| **41** | `ALLSE` no incluye la energía artificial | Cierta. El ejemplo usa elementos de integración reducida y `ALLAE` no se leyó | La referencia $RE(3.5)=0.130498$ pasa a ser condicionada | [07](../07-validacion-y-pruebas.md), apartado 7.1; anexos [A](A-benchmark-semianalitico.md) y [B](B-comprobaciones-7-diciembre.md) |
| 42 | Paso y frame de las lecturas | Cierta. Betti fija el paso y el último frame; las lecturas sobre un camino usan lo que muestre el visor. La petición de salida del código no incluye `S` | Estado explícito, petición de `S` y caso de prueba con dos pasos | [04](../04-fase2-generalizacion.md), apartado 8 y F2-T1; [03](../03-fase1-optimizacion.md), F1-T4; [07](../07-validacion-y-pruebas.md) |
| **43** | Un indicador XFEM no es una longitud medida | Cierta. Además, el valor de relleno de `PSILSM` es finito y engaña a una interpolación | Texto rebajado y máscara antes de interpolar | Anexos [A](A-benchmark-semianalitico.md) y [B](B-comprobaciones-7-diciembre.md); [03](../03-fase1-optimizacion.md), F1-T1; [05](../05-fase3-crecimiento-de-grieta.md) |
| 44 | Trabajo en un punto de referencia | Cierta. Y hay un caso más básico: una fuerza en un punto de referencia no tiene `NFORC`, así que saldría nula | Detectar los dos casos y rechazarlos en F0-T4 | [02b](../02b-fase0-correcciones.md), apartado 5.4; [04](../04-fase2-generalizacion.md), apartado 8; [07](../07-validacion-y-pruebas.md); [09](../09-issues-propuestos.md) |
| **45** | Índice de convergencia de una secuencia que diverge | Cierta. Con 11, 9 y 8 el orden es $-1$ y la fórmula con valor absoluto da $+1$ | Guarda en el protocolo | [07](../07-validacion-y-pruebas.md), apartado 7.2 |
| 46 | Verificación frente a validación | Cierta | Tipos de referencia y cuatro anotaciones por tabla | [07](../07-validacion-y-pruebas.md), apartado 8; [11](../11-memoria-y-defensa.md) |
| **47** | Hipótesis rechazada frente a no contrastada | Cierta. Una frase de 00 decía que el nivel Mínimo cumplía los objetivos, y no es así para OE4 ni para OE5 | Matriz del apartado 10.6 | [00](../00-contexto-y-alcance.md); [08](../08-cronograma-hitos-y-riesgos.md); [11](../11-memoria-y-defensa.md) |

En negrita, las que corrigen algo que el plan afirmaba de más.

Lo que queda pendiente de estas 19 no es de redacción: es leer en los ODB del ejemplo 1 cuánto cambia la energía artificial `ALLAE`. Se puede hacer sin resolver nada, pero es una lectura con las herramientas de Abaqus y la tiene que lanzar o autorizar Manuel.

## C.2 Ronda 1

Seis revisores en paralelo, tres con cada modelo. Trabajaron sobre una copia del plan tomada antes de aplicar las correcciones 29 a 47, y no podían modificar nada. Cuatro revisaron documentos y dos fueron a las fuentes.

| Revisor | Modelo | Qué revisó | Resultado |
|---|---|---|---|
| Fase 1 | GPT-6.2 Astra | 01, 02, 03, el Anexo A y el prototipo de `'crossing'` | 30 hallazgos |
| Fases 0 y 2 | Gemini 4 Neon | 02b y 04, frente a `src/` y al commit retirado | 23 hallazgos |
| Fases 3 y 4 | GPT-6.2 Astra | 05 y 06 | 27 hallazgos |
| Validación y gestión | Gemini 4 Neon | README, 00, 07, 08, 09 y 11, y la coherencia entre documentos | 27 hallazgos |
| Hechos de Abaqus | GPT-6.2 Astra | Quince preguntas a la documentación de 2025 | 4 confirmadas y 11 en parte |
| Fuentes | Gemini 4 Neon | Nueve valores o afirmaciones tomados de la literatura | 3 confirmadas, 5 en parte y 1 refutada |

Ninguno de los 107 hallazgos sobre los documentos era un consejo vacío. Antes de aplicar cada uno se contrastó: con el código, con el commit retirado, ejecutando el prototipo, rehaciendo la cuenta o leyendo la fuente. Todos se aceptaron, casi todos como venían. Los que se aplicaron de otra forma están en el apartado C.2.3.

### C.2.1 Lo que se comprobó de primera mano

| Qué | Cómo | Resultado |
|---|---|---|
| Tres fallos del prototipo de `'crossing'` | Ejecutándolo con los casos del revisor | Los tres se reproducen. Con la raíz exacta en el extremo superior y una tolerancia menor que la resolución de la máquina, no terminaba. Con el mejor punto a la izquierda del tramo inicial, la cota salía negativa: −8.3 %. Con la energía infinita en todos los puntos, devolvía como resultado una carga infinita, con la etiqueta «sin cruce», después de 19 evaluaciones |
| El commit retirado `66ec51b` | Leído línea a línea con `git show` | Cambia de carpeta dos veces y une las rutas sin hacerlas antes absolutas. No comprueba que el análisis con grieta haya terminado. Abre el ODB sin grieta aunque no se haya escrito su huella. Quita cuatro caracteres al nombre del archivo |
| La corrección de ancho finito del Anexo A | Tabla VII de [Newman (1971)](../10-referencias.md#newman1971) y ecuación 62 de [Newman y Raju (1984)](../10-referencias.md#newman1984), leídas en los informes | Con $2R/W=0.25$, la secante sola queda entre un 2.7 % y un 4.3 % por debajo de la tabla. Con los dos factores, a menos del 1 % dentro del rango que dan sus autores, $(R+a)/b\lt0.5$. En la placa del ejemplo el factor que faltaba vale 1.0062 en $K_I$ |
| Las placas de PMMA | Tesis de [Leite (2021)](../10-referencias.md#leite2021tesis): tablas 4.6, 4.17, 4.21 y 4.22 y sus conclusiones | Los tamaños son diámetros. La carga de 20 307 N que citaba el plan era de una probeta, no la media de su serie. La tesis dice que el criterio lineal con propiedades de ensayos normalizados no ajusta bien las cargas de rotura |
| El código de *phase field* | El archivo que distribuyen sus autores, leído con número de línea | Las cuatro advertencias del dosier R9 se confirman. Sus cuatro modelos de ejemplo usan elementos de deformación plana |
| Una grieta o dos en el taladro | Argumento propio en los dos límites: grieta muy corta y grieta muy larga | Los límites dan una comprobación de coherencia. La comparación para los casos publicados y la extrapolación a la placa finita se precisan en C.3 |
| Cifras nuevas de los revisores | Rehechas a mano o con un script | La subida dentro de un diente, 1.2 %, y el sesgo frente a la curva suave, 1.8 %. En la viga doble en voladizo, 9.8 % y 21 %. El factor $\sqrt{5-4\rho}$ del ruido de la extrapolación. El contraejemplo del primer incremento admisible. Ocho ángulos para pasar de 90° a 5°. El factor 4.2 entre el índice de convergencia y el cambio entre mallas. La derivada de la función de cruce |
| El tutorial de la red NEWFRAC | Leído en su repositorio | Usa AT1, no AT2 |
| El recuento de DOI | Script sobre los nueve dosieres | Son 292 distintos, no 294. Todos están verificados |
| La fórmula de Heywood | Sólo en una fuente secundaria en la web | Da 3.03 para el ancho del ejemplo. El libro que la recoge no se ha leído |

### C.2.2 Qué cambió

| Tema | Antes | Después | Dónde |
|---|---|---|---|
| Modelo semianalítico | Mínimo de 3.760 en $l=2.05$ | 3.753 en $l=2.02$, con la corrección de ancho de dos factores. Cociente tras el salto 1.46; carga de Griffith 3.105 | [Anexo A](A-benchmark-semianalitico.md) y todas las cifras del plan |
| Prototipo de `'crossing'` | Tres fallos y casos que no comprobaban lo que decían | Rehecho: guarda de progreso, cotas por tramo, criterio completo en la rama sin cruce, etiqueta según el punto ganador, sin candidato cuando no hay ninguno finito. Su tabla de resultados tiene 43 filas | `prototipo_crossing.py`; [03](../03-fase1-optimizacion.md), apartado 7 |
| Cota del error | Dos cotas tensionales, que no cubren lo que queda a la izquierda | Una tercera, por celdas, que cubre todo el intervalo si la energía liberada no decrece. Cerrarla es opcional: bandera `CROSSING_CERTIFY` | [03](../03-fase1-optimizacion.md), apartado 7.2; [02](../02-arquitectura-y-configuracion.md) |
| Resultado de una búsqueda | Un indicador de convergencia | Motivo de parada, fase, tolerancias alcanzadas, punto ganador y si procede el respaldo | [02](../02-arquitectura-y-configuracion.md), apartado 4 |
| Traza | Texto con valores infinitos | JSON estricto, con eventos y escritura atómica | [02](../02-arquitectura-y-configuracion.md) |
| Tras el salto | «La grieta sigue creciendo» | Tres cosas separadas: impulso, equilibrio y estabilidad. Vale para el primer incremento admisible | [01](../01-fundamentos-comunes.md), apartado 7 |
| Límites del arreglo retirado | Cuatro | Diez | [02b](../02b-fase0-correcciones.md), apartado 4.5 |
| Una grieta o dos | El par simétrico como hipótesis sin comparar | El par simétrico es el de menor carga en el taladro a tracción | [04](../04-fase2-generalizacion.md), apartado 4.3 |
| Carga no proporcional | Sin el término térmico de Betti | Con él, y con el intervalo admisible en tensión | [04](../04-fase2-generalizacion.md), apartado 6.3 |
| Catálogo de la Fase 2 | El caso 5 pedía una grieta previa; el 6 se daba como validación con ensayos | El 5 es una grieta interior que nace en el sólido intacto. El 6 reproduce las predicciones de la tesis y no es una validación independiente | [04](../04-fase2-generalizacion.md), apartado 11 |
| Bucle de crecimiento | Se subía la carga al menor valor observado | Dos umbrales y tres salidas: hay un incremento admisible, la grieta está detenida o no se puede decir | [05](../05-fase3-crecimiento-de-grieta.md), apartado 6 |
| Fase 4, nivel Mínimo | Mezclado con el Objetivo en dos tareas | F4-T4 y F4-T5 tienen una parte de cada nivel | [06](../06-fase4-phase-field.md), apartado 9; [08](../08-cronograma-hitos-y-riesgos.md) |
| Código de *phase field* | Advertencias por confirmar | Confirmadas leyendo el código, con sus líneas. Sigue sin ejecutarse | [06](../06-fase4-phase-field.md), apartado 8.2 |
| Valores de referencia | Una tabla | Dos: lo que debe repetirse y lo que sólo se observó una vez | [07](../07-validacion-y-pruebas.md), apartado 3 |
| Invariantes | Algunos no detectaban nada, o no eran invariantes | Reescritos: la proporcionalidad y la simetría miran también la energía; la aditividad es exacta | [07](../07-validacion-y-pruebas.md), apartado 7.1 |
| Convergencia de malla | Criterio sobre el cambio entre mallas | Sobre el índice de convergencia; la longitud crítica queda fuera del índice | [07](../07-validacion-y-pruebas.md), apartado 7.2 |
| Gestión | Diagrama con dependencias que no coincidían con las fases; decisiones sin opción por defecto; 21 riesgos | Diagrama rehecho, opción por defecto en cada decisión y 29 riesgos | [08](../08-cronograma-hitos-y-riesgos.md) |
| Borradores para Israel | Tres decisiones sin preguntar y una preguntada dos veces | Todas las decisiones tienen su pregunta. Los límites del arreglo retirado están en el borrador del pull request | [09](../09-issues-propuestos.md) |
| Planteamiento académico | La aportación de la Fase 4 no citaba sus antecedentes; hipótesis sin umbral | Antecedentes citados y umbrales propuestos | [00](../00-contexto-y-alcance.md), apartado 10 |
| Memoria y defensa | Ocho tareas de nivel Mínimo sin capítulo; 13 preguntas | Se amplió el mapa de tareas y capítulos y se prepararon 18 preguntas. La segunda ronda revisó qué respuestas pueden sostenerse si se recorta alguna tarea | [11](../11-memoria-y-defensa.md) |

### C.2.3 Lo que se aplicó de otra forma

| Hallazgo | Qué proponía el revisor | Qué se hizo y por qué |
|---|---|---|
| Término térmico en la reciprocidad de Betti | Sumarlo | Va restando según la deducción. El sólido libre que sólo se dilata sirve como control de valor nulo |
| Umbrales de las hipótesis HI2 a HI6 | Cifras fijas | Las mismas cifras, como propuestas para acordar con Israel. HI4 y HI6 conservan su identificador, con dos partes cada una, para no renumerar el plan |
| Frontera entre Mínimo y Objetivo en la Fase 4 | Dos opciones | La segunda: dividir F4-T4 y F4-T5 por nivel. La primera subía el nivel Mínimo |
| Diagrama de dependencias | Siete desajustes | Se aplicaron contra los diagramas de fase vigentes, que ya habían cambiado. F2-T6 depende de F2-T2 y no de F2-T1 |
| Validación de la Fase 3 | Añadir F3-T9 al hito H6 | Además, se dice qué casos son de nivel Mínimo. La viga doble en voladizo lo es: es el único caso estable con solución cerrada |
| Aportación AP11 | Aclarar si lo anterior al plan es del TFM | Lo es: lo integró Manuel antes de este plan |
| Identificadores del Anexo B | Renombrarlos | DOC1 a DOC11 |
| Mallas del tutorial de NEWFRAC | Decía que usa triángulos | No se afirma: en el código que se leyó las celdas son cuadriláteros |
| Punta inicial dentro de un elemento | Dos artículos que apoyan el redondeo al borde | No se citan: no se han podido leer. La hipótesis sigue siéndolo hasta F1-T1 |
| Porcentajes de una grieta frente a dos | 3 % y 5.3 % | Se citan como leídos por un asistente. El sentido se comprobó aparte |

### C.2.4 Hechos de la documentación de Abaqus

Los leyó un asistente en los manuales de 2025, en la copia que aloja Virginia Tech. No se han contrastado con la versión instalada. Completan la tabla B.3 del [Anexo B](B-comprobaciones-7-diciembre.md).

| Hecho | Fuente | Dónde se usa |
|---|---|---|
| `XYDataFromPath` admite el paso, el frame y la variable como argumentos. Si no se dan, usa los que muestre el visor. Necesita un visor, y no devuelve los puntos del camino que quedan fuera de la malla | [XYData](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-xydatapyc.htm), [datos sobre un camino](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-t-pathdataextract.htm) | [03](../03-fase1-optimizacion.md), F1-T4; [04](../04-fase2-generalizacion.md), F2-T1 y F2-T3 |
| Un ODB recién abierto se muestra en el último frame del último paso | [Forma sin deformar](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-c-undconcept.htm) | [04](../04-fase2-generalizacion.md), apartado 8 |
| `ALLSE` es la energía de deformación recuperable. `ALLAE`, la artificial, incluye el control de los modos de reloj de arena y no está dentro de `ALLSE`. No hay un umbral de aceptación documentado | [Energías](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-wholeandpartialmodelvariables.htm) | [07](../07-validacion-y-pruebas.md), apartado 7.1 |
| Los elementos de primer orden con integración reducida usan por defecto el control por rigidez, salvo con materiales hiperelásticos | [Controles de sección](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEELMRefMap/simaelm-c-sectioncontrol.htm) | [07](../07-validacion-y-pruebas.md), apartado 7.1 |
| `PSILSM` describe el frente inicial. `STATUSXFEM` va de 0 a 1 por elemento. `ENRRTXFEM` sólo existe con el enfoque VCCT. `CRKDISP` es la apertura de las caras, para grietas que pueden propagarse en elementos continuos de primer orden. No hay un valor de relleno documentado | [Salidas de XFEM](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm) | [03](../03-fase1-optimizacion.md), F1-T1 y F1-T8; [04](../04-fase2-generalizacion.md), apartado 6.2; [05](../05-fase3-crecimiento-de-grieta.md) |
| La grieta estacionaria con funciones de punta sólo se admite en elementos tridimensionales. Una grieta que avanza cruza elementos enteros. Un elemento enriquecido no puede ser cortado por más de una grieta | [Limitaciones de XFEM](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm) | [03](../03-fase1-optimizacion.md), apartado 5; [04](../04-fase2-generalizacion.md), F2-T6; decisión D3 |
| El giro y el momento de reacción de un nodo son campos escalares aparte, `UR3` y `RM3`. `NFORC` pertenece a los elementos: un nodo que no es de ninguno no lo tiene. `TF` es la suma de la reacción y de las cargas puntuales | [Variables nodales](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-nodalvariables.htm) | [02b](../02b-fase0-correcciones.md), apartados 5.4 y 5.6 |
| No hay garantía de que los nombres de instancia pasen a mayúsculas en el ODB, ni de cómo se nombra la instancia de un nodo del ensamblaje | [Lectura de un ODB](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECMDRefMap/simacmd-c-odbintroreadmodelpyc.htm) | [02b](../02b-fase0-correcciones.md), apartado 5.4 |
| El tamaño de la hoja de un boceto fija la escala del dibujo. No es un límite de la geometría | [Rejilla del boceto](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-c-skegrid.htm) | [04](../04-fase2-generalizacion.md), apartado 8 |
| La salida preseleccionada de un paso estático incluye `S`, `E`, `U`, `RF` y `CF`, y no `NFORC`. Las peticiones añadidas se suman a ella | [Salida preseleccionada](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-dboutput-preselect.htm) | [04](../04-fase2-generalizacion.md), F2-T1 |
| `waitForCompletion` no devuelve nada ni lanza un error si el análisis falla. Una sesión sin interfaz no puede seguir los jobs. Que exista el `.sta` no prueba que el análisis terminara | [Job](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-jobpyc.htm), [esperar a un job](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECMDRefMap/simacmd-c-intaclwait.htm) | [02b](../02b-fase0-correcciones.md), apartado 4.1; [04](../04-fase2-generalizacion.md), F2-T1 |
| `session.openOdb` abre en sólo lectura y registra el ODB en la sesión | [Abrir un ODB](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-odbopenodbcommandpyc.htm) | [04](../04-fase2-generalizacion.md), F2-T1 |
| Las fuerzas y las energías son totales para el espesor del modelo. Una carga concentrada es una fuerza total | [Elementos planos](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEELMRefMap/simaelm-r-2delem.htm) | [01](../01-fundamentos-comunes.md), apartado 4; [04](../04-fase2-generalizacion.md), apartado 6.1 |

### C.2.5 Lo que queda por cotejar o por medir

- Cuánto cambia la energía artificial `ALLAE` entre los dos ODB del ejemplo 1. Es una lectura con las herramientas de Abaqus: la lanza o la autoriza Manuel.
- Los hechos del apartado C.2.4, contra la versión instalada.
- Los porcentajes de una grieta frente a dos en el taladro, en el artículo de Sapora y coautores.
- Los datos de PMMA y la notación de Leguillon (2002), la geometría de la probeta de Yosibash y coautores y los datos del caso de Ambati y coautores: los leyó un asistente.
- La fórmula de Heywood, en el libro.
- Todo lo que ya figuraba en el apartado B.8 del [Anexo B](B-comprobaciones-7-diciembre.md), salvo el recuento de DOI.

El estado de cada fuente está en la lista de la tarea M-T1 de [11](../11-memoria-y-defensa.md).

## C.3 Segunda ronda

Los siete revisores de la segunda ronda sumaron 155 observaciones sobre los documentos y los scripts (con coincidencias entre informes) y 14 comprobaciones de fuentes primarias. Copilot ejecutó el triaje (en un registro auxiliar de la sesión local fuera de `planning/`), reescribió el prototipo, el modelo semianalítico, la medida de malla y el guion de pruebas sintéticas, y aplicó sus cambios en `01`, `02`, `03` y el Anexo A. La continuación completó la aplicación en los documentos restantes (`00`, `02b`, `04`, `05`, `06`, `07`, `08`, `09`, `11`, `README`, Anexo B y `R1`), sincronizó el archivo generador local con [10 Referencias](../10-referencias.md) y verificó los enlaces y tablas del conjunto.

### C.3.1 Cobertura de los informes

| Informe | Revisión | Observaciones |
|---|---|---:|
| Recorrido de las tareas | Viabilidad, dependencias y contratos entre fases | 16 |
| Fases 0 y 2 | Precisión, trabajo de contorno, geometría y catálogo | 37 |
| Fases 3 y 4 | Bucle de crecimiento, validación y extracción de trayectorias | 16 |
| Gestión | Hipótesis, hitos, borradores, validación y memoria | 40 |
| Scripts | Casos límite del prototipo, el benchmark y el boceto de configuración | 24 |
| Fase 1 | Cotas, parada, caché y consistencia del optimizador | 22 |
| Fuentes | Afirmaciones técnicas y nivel de lectura de la fuente | 14 |

Las primeras seis revisiones sumaron 155 observaciones, incluidas coincidencias entre informes. Las 14 de fuentes se clasificaron como confirmadas (6), parciales (7) o sin acceso al texto necesario (1: Weissgraeber y coautores, 2016; tampoco hubo acceso al texto completo de Rosendahl y coautores, 2017 ni al PDF primario de Ambati y coautores, 2015). Los resultados numéricos de los scripts y las 13 200 combinaciones y 6 000 casos aleatorios citados en el Anexo A provienen de las salidas ejecutadas y guardadas por Copilot; la consolidación documental se apoyó además en el recálculo de las separaciones de `UMATg.f` en tensión plana y en la verificación documental de las fuentes y del repositorio.

### C.3.2 Correcciones integradas

| Tema | Resultado en el plan | Dónde |
|---|---|---|
| Búsqueda por cruce | Salida uniforme en cada motivo de parada. Se distingue el resultado seleccionado, el mínimo observado y la brecha que corresponde a la candidata devuelta. Los costes de búsqueda y certificación se presentan por separado | [02](../02-arquitectura-y-configuracion.md), [03](../03-fase1-optimizacion.md), [Anexo A](A-benchmark-semianalitico.md) |
| Condiciones de contorno y energía | Se explicitan identificación por instancia, paso efectivo y precisión de los campos, así como qué casos requieren rechazo o una verificación específica. F1-T3 especifica la energía con signo y F2-T1 la contrasta en casos generales | [02b](../02b-fase0-correcciones.md), [04](../04-fase2-generalizacion.md), [07](../07-validacion-y-pruebas.md) |
| Longitud y resolución | La longitud dentro del material y la salida por el borde forman parte del contrato de la trayectoria. La resolución se liga a la cuerda en el intervalo de búsqueda y al tamaño normal a la banda de daño para *phase field* | [03](../03-fase1-optimizacion.md), [04](../04-fase2-generalizacion.md), [06](../06-fase4-phase-field.md) |
| Crecimiento y trayectorias | Se completa la clasificación de las salidas del bucle de crecimiento y el uso de la regla de salto. La fase de trayectoria define las entregas del nivel Mínimo y del Objetivo y la comprobación previa de la formulación en tensión plana | [05](../05-fase3-crecimiento-de-grieta.md), [06](../06-fase4-phase-field.md) |
| Validación y gestión | Los criterios de aceptación y las hipótesis indican la prueba que los decide. El cronograma, los borradores y la memoria recogen las dependencias y las decisiones abiertas | [00](../00-contexto-y-alcance.md), [07](../07-validacion-y-pruebas.md), [08](../08-cronograma-hitos-y-riesgos.md), [09](../09-issues-propuestos.md), [11](../11-memoria-y-defensa.md) |

La comparación de una y dos grietas del apartado C.2 se apoya en casos publicados para el taladro a tracción. Los límites asintóticos dan una comprobación de coherencia. F2-T6 sigue siendo la prueba para la placa finita con desplazamiento impuesto. En la discusión energética, la dilatación libre con trabajo de contorno nulo sirve como control de energía nula. Para contrastar el signo hace falta un caso con energía liberada distinta de cero y un balance independiente.

### C.3.3 Evidencia bibliográfica y pendientes

- El informe de fuentes localizó las fórmulas de Heywood en las ecuaciones 4.9–4.10 de la segunda edición de Pilkey. La ecuación exacta y el intervalo del ajuste atribuido a Howland quedan por cotejar en la tercera edición. [Referencias](../10-referencias.md#pilkey1997).
- Seweryn y Łukaszewicz documentan las probetas de PMMA para la entalla en V con carga mixta reproducidas por Yosibash y coautores. El catálogo distingue las cifras de carga y ángulo de las dimensiones pendientes de cotejo en la fuente experimental. [Referencias](../10-referencias.md#seweryn2002).
- El enfoque de continuidad de Nuismer da el mismo ángulo que máxima tensión circunferencial en modo II puro. El caso de grieta acodada de Hussain y coautores aporta otra referencia energética. Su valor numérico conserva el nivel de lectura indicado en la bibliografía. [Referencias](../10-referencias.md#hussain1974).
- El código público de AbaFracCC usa un modelo mallado y un análisis por longitud. [Script del ejemplo](https://github.com/sjimenezalfaro/AbaFracCC/blob/main/FEMProc/steel0D1F.py). El trabajo de Li y coautores ya combina daño no local, trayectorias derivadas de las tensiones principales y evaluación del criterio acoplado. La aportación propuesta en este TFM es implementar y comparar los prefijos de una trayectoria de *phase field* mediante el corte XFEM sin cohesión. [Referencias](../10-referencias.md#jimenezalfaro2026), [Li y coautores](../10-referencias.md#li2019).

La lectura de la diferencia de `ALLAE` en los ODB de referencia, el barrido F1-T1 y las comprobaciones en la versión instalada de Abaqus siguen identificados como trabajo experimental. M-T1 conserva los cotejos bibliográficos abiertos, entre ellos las dimensiones y parámetros que no se han recuperado directamente de las fuentes y las fórmulas que sólo se han visto reproducidas.

## C.4 Tercera ronda

Cuatro revisores en paralelo revisaron el plan consolidado tras la segunda ronda frente a `src/`, los scripts de `planning/anexos/` y las decisiones transversales.

| Revisor | Alcance | Hallazgos (`S1` / `S2` / `S3` / `S4`) |
|---|---|---|
| Núcleo (`R3-Nucleo`) | `01`, `02`, `03`, Anexo A frente a scripts y `src/` | 8 (2 `S1`, 1 `S2`, 3 `S3`, 2 `S4`) |
| Fases 0 y 2 (`R3-Fases0y2`) | `02b`, `04` frente a `src/`, ejemplos y `02`/`07` | 8 (1 `S1`, 2 `S2`, 4 `S3`, 1 `S4`) |
| Fases 3 y 4 (`R3-Fases3y4`) | `05`, `06` frente a `02`, `04`, `07`, `08` y Anexo A | 9 (1 `S1`, 1 `S2`, 5 `S3`, 2 `S4`) |
| Gestión y coherencia (`R3-GestionyCruzada`) | `README`, `00`, `07`, `08`, `09`, `10`, `11`, anexos B y C | 8 (0 `S1`, 0 `S2`, 7 `S3`, 1 `S4`) |

Descontando un solape en el hito H7, sumaron **32 hallazgos únicos** (4 `S1`, 4 `S2`, 18 `S3` y 6 `S4`). Todos se verificaron y se aplicaron:

| Área | Qué se corrigió | Dónde |
|---|---|---|
| Presupuesto de respaldo en `'nested'` | Se aclara que `'bayesian'` conserva su cuota propia en 1D de primer nivel, pero dentro de `'nested'` respeta el tope global `MAX_EVALUATIONS` | [02](../02-arquitectura-y-configuracion.md), [03](../03-fase1-optimizacion.md) |
| Desempate e `on_best` | La regla de favorecer $b$ se restringe a perfiles 1D no decrecientes (`stress_profile.non_decreasing`), preservando la sincronización de `crack.odb` bajo `'average'` | [02](../02-arquitectura-y-configuracion.md) |
| Lectura de perfiles, cuerdas y trazas | Tolerancia de extremos ($\sim 10^{-5}\,l_{\max}$) frente al redondeo de `TRUE_DISTANCE`, resolución de cuerdas que se solapan con `[l_min, l_max]`, subclase `NegativeEnergyError` para distinguir `"negative_energy"` de `"failed"`, definición completa de `'indeterminado'`, `ALLSE`+`ALLAE` en F1-T1 y campos de `OptimizationResult` en Mermaid | [02](../02-arquitectura-y-configuracion.md), [03](../03-fase1-optimizacion.md), [Anexo A](A-benchmark-semianalitico.md) |
| Fase 0 y acoplamiento `F2-T2`/`F2-T3`/`F2-T4` | Comprobaciones mínimas en F0-T4 para restricciones sobre nodos cargados y corte de contorno activo; desempaquetado y auxiliar sobre `evaluate_RE`/`evaluate_DE` antes de `details=`; secuencia acoplada `F2-T2 (1/2) -> F2-T3 -> F2-T2 (2/2)`; gancho `family`/`stress_evaluator` + `param_types` en `minimize_cc` para `'nested'`; política explícita `reject_compressed=False` en `modCriteria`; aristas de diagramas de `04` y `08` (`B2 --> C1`) | [02b](../02b-fase0-correcciones.md), [04](../04-fase2-generalizacion.md), [08](../08-cronograma-hitos-y-riesgos.md) |
| Fases 3 y 4 | Tercera salida de `U` en el diagrama de crecimiento cuando $t_G\lt t^\star$ sin rama decreciente resuelta; `None` por defecto en `GROWTH_MIN_INCREMENT` y `GROWTH_MAX_INCREMENT`; `'quadratic'` incluido junto a `'point'` en la comprobación de monotonicidad; `HI6(b)` en F4-T7 evaluada por $t_c$ (con trayectoria e inclinación aparte); $\sigma_c$ señalada como dato faltante para Ambati en F4-T6; `KDriFor` antes de F4-T6/F4-T7 y arista `T6 -.-> T9` | [02](../02-arquitectura-y-configuracion.md), [05](../05-fase3-crecimiento-de-grieta.md), [06](../06-fase4-phase-field.md), [07](../07-validacion-y-pruebas.md) |
| Gestión, hitos y borradores | Siete respuestas de `H1`, inclusión de `F3-T5 (Objetivo)` en `H7` y separación de `G4a -.-> G4b`, cuarta etiqueta de hipótesis en `H10` y `11`, validación N3/N4 en el borrador 1 de `09`, precisión en el borrador 4 (`t_G < t*`) y en el borrador 7 (control mixto diferido a `F2-T1`), y dependencias de `matplotlib` en el `README` | [08](../08-cronograma-hitos-y-riesgos.md), [09](../09-issues-propuestos.md), [11](../11-memoria-y-defensa.md), [README](../README.md) |

## C.5 Cuarta ronda (confirmación)

Dos revisores en paralelo verificaron la integración completa de los cambios de la tercera ronda sin ampliar el alcance:

| Revisor | Alcance | Hallazgos (`S1` / `S2` / `S3` / `S4`) |
|---|---|---|
| Núcleo y Fases 0–2 (`R4-NucleoFases0y2`) | `02`, `02b`, `03`, `04`, Anexo A frente a `src/` y scripts auxiliares | 2 (0 `S1`, 0 `S2`, 0 `S3`, 2 `S4`) |
| Fases 3–4 y Gestión (`R4-Fases3y4Gestion`) | `05`, `06`, `07`, `08`, `09`, `11`, `README`, Anexo C | 2 (0 `S1`, 0 `S2`, 2 `S3`, 0 `S4`) |

No quedó ningún hallazgo bloqueante (`S1` o `S2` = 0). Las dos inconsistencias menores (`S3`) detectadas se corrigieron de inmediato, junto con la nota de `P1` en `00`:

| Hallazgo | Qué se corrigió | Dónde |
|---|---|---|
| Recuento de arreglos diferidos bajo `P1` | Se ajusta «los otros tres» a «los otros dos (caché y rutas)», puesto que `F0-T4` adelanta el dominio XFEM y `F1-T4` asume el criterio tensional | [08](../08-cronograma-hitos-y-riesgos.md), [00](../00-contexto-y-alcance.md) |
| Recuento de grupos sintéticos en `prototipo_crossing.py` | Se actualiza «doce grupos de casos sintéticos» a «trece grupos» (tras añadir el grupo `N` en la segunda ronda) | [07](../07-validacion-y-pruebas.md) |

También se pulieron las dos nimiedades editoriales (`S4`) observadas en esta ronda: el enlace `#93-optimización-con-varios-parámetros` en [02](../02-arquitectura-y-configuracion.md) y la redacción homogénea de lista/`ALLSE` en [02b](../02b-fase0-correcciones.md).


