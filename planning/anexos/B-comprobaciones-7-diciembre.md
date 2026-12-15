# Anexo B. Comprobaciones del 7 de diciembre de 2026

[← Índice del plan](../README.md) · Usado en: [02b Fase 0](../02b-fase0-correcciones.md), [04 Fase 2](../04-fase2-generalizacion.md), [05 Fase 3](../05-fase3-crecimiento-de-grieta.md), [07 Validación](../07-validacion-y-pruebas.md), [Anexo A](A-benchmark-semianalitico.md)

El 7 de diciembre Manuel añadió a esta carpeta [`correcciones-planning.md`](../correcciones-planning.md), con 28 correcciones al plan. Antes de aplicarlas se comprobó cada una. Este anexo recoge qué se comprobó, cómo y con qué resultado, y dónde quedó aplicada cada corrección.

Resumen: 22 correcciones se aplicaron como estaban escritas o con ajustes menores. Seis se aplicaron con cambios de fondo, porque la comprobación dio un resultado distinto del que suponían: las 12, 13, 14, 18, 19 y 24. Ninguna se descartó.

Las correcciones 29 a 47 llegaron después. Su registro, y el de las rondas de revisión posteriores, está en el [Anexo C](C-revisiones-8-diciembre.md). Dos de ellas rebajan lo que este anexo decía de los resultados 1d y 3e; el texto de abajo ya está corregido.

Este anexo es el registro de un día. Las cifras del modelo semianalítico y del prototipo que aparecen aquí son las del 7 de diciembre. El día 8 volvieron a cambiar: las vigentes están en el [Anexo A](A-benchmark-semianalitico.md) y el motivo en el [Anexo C](C-revisiones-8-diciembre.md).

## B.1 Cómo leerlo

Cada afirmación lleva una marca que dice de dónde sale:

| Marca | Significado |
|---|---|
| **Abaqus** | Ejecutado en Abaqus 2024 el 7 de diciembre. Los scripts y su salida están en `anexos/comprobaciones_abaqus/` |
| **Código** | Leído en `src/`, en el archivo de entrada del ejemplo o en la rama de Israel |
| **Cálculo** | Calculado con los scripts de `anexos/` o deducido a mano |
| **Documentación** | Leído en la documentación de Abaqus 2025, en la copia que aloja Virginia Tech, por un asistente de búsqueda. No está contrastado con la versión instalada, salvo donde aparece también la marca Abaqus |
| **Literatura** | Leído en la fuente que se indica. El apartado B.4 dice qué parte de cada fuente se leyó |

## B.2 Comprobaciones en Abaqus 2024

Manuel las autorizó expresamente: la regla 2 de `AGENTS.md` impide lanzar Abaqus por iniciativa propia. Entorno: Abaqus 2024, con Python 3.10.5 y `numpy` 1.22.4, y la licencia educativa por VPN.

No se ejecutó ningún ejemplo ni se resolvió el modelo del repositorio. Se trabajó sobre copias de los dos ODB del ejemplo 1 que ya existían en `samples/sample1_OpenHoleCrackFixed/compFiles`, del 14 de noviembre. Las copias y los archivos de los análisis se borraron al terminar. `src/` y `samples/` no se modificaron.

| # | Qué | Cómo | Licencia |
|---|---|---|---|
| 1 | Precisión de las salidas de los ODB y lectura de `ALLSE` | `abaqus python check1_precision.py` | No consume |
| 2 | Extracción de tensiones y energía disipada con los ODB en sólo lectura | `abaqus cae noGUI=check23_cae.py`. Llama a `extractStressesBetween2points`, `evaluate_stress_criterion` y `evaluate_DE` de `src/FFMcracking.py`, sin modificarlas | Sí |
| 3 | Modelo mínimo de dos piezas: daño MAXPS, `NFORC` y estado de los elementos XFEM | El mismo script. Tres análisis | Sí |

**El modelo mínimo.** Dos placas cuadradas de lado 10, sin contacto entre ellas, cada una con 100 elementos `CPS4R` de lado 1 y con un material distinto.

- La pieza A tiene la base fija, un desplazamiento impuesto en el borde superior y una grieta XFEM de $(0, 5.03)$ a $(3.2, 5.03)$, creada con las mismas llamadas que `generate_crack`. El dominio enriquecido es sólo la pieza A.
- La pieza B tiene la base fija y una presión de tracción de 10 en el borde superior. En una esquina de ese borde tiene además una fuerza concentrada horizontal de 5 y un desplazamiento vertical impuesto de 0.002.

Los tres análisis sólo cambian en qué materiales llevan el daño MAXPS: los dos, sólo el de A o sólo el de B.

### Resultados

| # | Resultado | Consecuencia | Dónde se usa |
|---|---|---|---|
| 1a | Con `nodalOutputPrecision=FULL`, los dos ODB del ejemplo 1 guardan `U`, `RF`, `TF`, `NFORC1`, `NFORC2` y `S` en doble precisión | En `NFORC` no hay pérdida de precisión que corregir | [02b](../02b-fase0-correcciones.md), apartado 5.6 |
| 1b | Leer con `.data` los valores de campo en doble precisión de esos ODB da `OdbError: Data is double precision. Use dataDouble()` | La lectura de `NFORC` falla al alcanzar uno de esos valores. Los ejemplos de desplazamiento impuesto no recorren esa rama. El acceso se elige según la precisión almacenada (DOC3) | F0-T4 |
| 1c | El indicador de precisión del análisis vale `SINGLE_PRECISION` en los dos ODB, aunque uno se lanzó con `explicitPrecision=DOUBLE` y el otro con `SINGLE` | `explicitPrecision` no afecta a Abaqus/Standard. Igualarlo es limpieza | [02b](../02b-fase0-correcciones.md), apartado 4.2; F2-T1 |
| 1d | `ALLSE` al final del paso: `0.8646920919418335` sin grieta y `0.7341938018798828` con la grieta de 3.5 | $RE(3.5)=0.130498$ y $t_{EC}(3.5)=3.2754$. Es la primera referencia de Abaqus para la energía, y es condicionada: `ALLSE` no incluye la energía artificial de los elementos de integración reducida, `ALLAE`, que no se leyó | [Anexo A](A-benchmark-semianalitico.md), [07](../07-validacion-y-pruebas.md) |
| 2a | Con el ODB en sólo lectura, la extracción de tensiones devuelve el mismo perfil, punto a punto, que con permiso de escritura: 100 puntos, con tensión normal entre 17.939 y 51.276 | En estos ODB coincidieron el perfil, el factor tensional y la energía disipada leídos en ambos modos (2a–2c) | F2-T1 |
| 2b | El factor tensional es `3.9020145683789984`, idéntico al valor de referencia del ejemplo 1 | En esta longitud coincide con el factor acoplado. El margen del 19 % usa la estimación energética condicionada de 1d | [07](../07-validacion-y-pruebas.md), [Anexo A](A-benchmark-semianalitico.md) |
| 2c | `evaluate_DE` devuelve `1.3999981880187988` en los dos modos. El valor exacto es 1.4 | La longitud medida sobre el camino lleva un error relativo de $10^{-6}$ | F2-T2 |
| 2d | Con permiso de escritura aparece el archivo `.lck` mientras el ODB está abierto. En sólo lectura no aparece | La sólo lectura evita bloqueos si un análisis falla con el ODB abierto | F2-T1 |
| 3a | Con MAXPS también en el material exterior al dominio enriquecido, el análisis termina con avisos: «MAXPS OR MAXPE DAMAGE CRITERION … CAN BE USED ONLY WITH ENRICHED ELEMENTS» | En este modelo mínimo, retirar MAXPS de ese material eliminó los avisos y conservó `ALLSE`, la suma de `RF2` y los desplazamientos comparados | F2-T1 |
| 3b | Con el material enriquecido sin daño, el análisis no arranca: «THE DAMAGE MODEL HAS TO BE SPECIFIED FOR ENRICHED ELEMENT» | El daño es obligatorio en todos los materiales del dominio enriquecido | F2-T1 |
| 3c | En los nodos que sólo tienen carga, la suma de `NFORC` cambiada de signo vale 95, lo que les corresponde de la presión. En los que sólo tienen apoyo, coincide con la suma de `RF` | Confirma el sentido y la suma en los nodos de este modelo. El nodo con presión y reacción se analiza en 3d | [02b](../02b-fase0-correcciones.md), apartado 5.6 |
| 3d | En el nodo con carga y desplazamiento impuesto, la suma de `NFORC` cambiada de signo vale $(5.000,\ 2.381)$: la fuerza concentrada y, en vertical, la reacción más su parte de la presión. El código sumaría además `RF` en vertical y obtendría $-0.238$ | La reacción se cuenta dos veces. Sólo importa si el desplazamiento impuesto en ese nodo no es nulo | F0-T4 |
| 3e | `STATUSXFEM` vale 1 en los cuatro elementos que toca la grieta, incluido el que contiene la punta, y 0 en los demás. `PSILSM` sí sitúa la punta en $x=3.2$ | Abaqus **marca** como totalmente agrietado el elemento que contiene la punta. Es un indicador de estado en una sola posición de la punta: no se comparó la energía ni la apertura de dos longitudes dentro del mismo elemento. Es compatible con la hipótesis del escalonado; no la demuestra | [Anexo A](A-benchmark-semianalitico.md), [03](../03-fase1-optimizacion.md), F1-T1 |

### Cómo repetirlas

Desde `planning/anexos/comprobaciones_abaqus/`, con copias de los dos ODB del ejemplo 1 llamadas `intacto.odb` y `grieta.odb`:

```text
abaqus python check1_precision.py
abaqus cae noGUI=check23_cae.py
```

El primero escribe `resultado1.txt` y el segundo `resultado23.txt`. Al terminar hay que borrar las copias y los archivos de los tres análisis. Un aviso para scripts de este tipo: las importaciones con asterisco de Abaqus definen miles de nombres, entre ellos `LOG`, y pisan cualquier variable propia definida antes. Van siempre primero.

Un detalle de la misma salida que importa para F1-T1. En los nodos donde un campo de nivel no está definido, Abaqus escribe un valor de relleno de $-3.4\cdot10^{38}$. `PSILSM` vale $-0.2$ en $x=3$, $0.8$ en $x=4$ y ese relleno en $x=5$. Como el relleno es un número finito, interpolar sin enmascararlo inventa un segundo cruce por cero entre $x=4$ y $x=5$.

## B.3 Documentación de Abaqus

Los identificadores de esta tabla empiezan por DOC para no confundirlos con las decisiones D1 a D7 de [00](../00-contexto-y-alcance.md).

| # | Hecho | Fuente | ¿Comprobado en Abaqus? |
|---|---|---|---|
| DOC1 | `NFORC` son las fuerzas en los nodos de un elemento «que representan la acción del elemento sobre el resto del modelo». La salida `FREEBODY` es su suma en el nodo con el sentido cambiado. De ahí se deduce que, en equilibrio estático, esa suma cambiada de signo es la fuerza exterior sobre el nodo | [Variables de elemento](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-wholeelementvariables.htm), [símbolos de sólido libre](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-t-symfreebody.htm) | Sí: 3c y 3d |
| DOC2 | Con salida de precisión completa, Abaqus/Standard escribe en doble precisión la salida de campo nodal y la de elemento. La salida de historia sólo existe en precisión simple | [Procedimiento de ejecución](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXCRefMap/simaexc-c-analysisproc.htm) | Sí para la salida de campo: 1a. La documentación de Abaqus/CAE es ambigua sobre la salida de elemento; la comprobación la resuelve |
| DOC3 | `FieldValue.data` lanza una excepción si los datos están en doble precisión, y `dataDouble` si están en simple | [FieldValue](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-fieldvaluepyc.htm) | Sí: 1b |
| DOC4 | `explicitPrecision` selecciona la versión de doble precisión de Abaqus/Explicit | [ModelJob](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-modeljobpyc.htm) | Sí: 1c. No se encontró una frase que diga que Abaqus/Standard calcula siempre en doble precisión |
| DOC5 | `odbAccess.openOdb` abre por defecto con permiso de escritura. `session.openOdb`, en sólo lectura | [Comandos de Odb](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-odbopenodbcommandpyc.htm) | Coherente con 2d |
| DOC6 | El archivo `.lck` se escribe siempre que un ODB se abre con permiso de escritura | [Archivos generados](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-c-dbsconcfilesgenerated.htm) | Sí: 2d |
| DOC7 | La salida de historia preseleccionada de un paso estático incluye `ALLSE` | [Salida preseleccionada](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-dboutput-preselect.htm) | Sí: 1d |
| DOC8 | En las grietas que pueden propagarse, XFEM no usa funciones de punta: la grieta atraviesa elementos completos y sólo se considera el salto de desplazamiento | [Teoría de XFEM](../10-referencias.md#abaqusxfem) | Coherente con 3e. El tratamiento de una punta inicial situada dentro de un elemento no está documentado |
| DOC9 | `XFEMCrack` permite el crecimiento por defecto. El código no lo cambia: su grieta es del tipo que puede propagarse, aunque el umbral de daño lo impida | [XFEMCrack](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-xfemcrackpyc.htm) | Sí, en el código: el archivo de entrada con grieta del ejemplo contiene `*Enrichment, type=PROPAGATION CRACK` |
| DOC10 | Las integrales de contorno con XFEM sólo están disponibles con elementos tridimensionales | [Integrales de contorno](../10-referencias.md#abaquscontour) | No |
| DOC11 | Los criterios MAXPS y MAXPE son para la región enriquecida. La documentación no dice qué ocurre fuera de ella | [MAXPS y MAXPE](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-t-prpmechanicaldamagemaxpsmaxpe.htm) | Sí: 3a y 3b |

Sobre `numpy`. NumPy registra sus tipos escalares en el módulo `numbers` desde la versión 1.9.0: el registro está en el código fuente de esa versión y no en el de la 1.8.2. Abaqus 2024 trae la 1.22.4, comprobado. Según fuentes no oficiales, Abaqus 2020 a 2023 traen la 1.15 y Abaqus 2019 y anteriores la 1.6. No se encontró una fuente del fabricante.

## B.4 Literatura

| Fuente | Qué se quería comprobar | Qué se leyó | Resultado |
|---|---|---|---|
| [Newman (1971)](../10-referencias.md#newman1971) | El factor de intensidad de tensiones de dos grietas en un taladro | La tabla I del informe original, columna de tracción uniaxial. La leyeron por separado el asistente de búsqueda y quien redacta el plan | 19 valores. El ajuste escrito de memoria se aparta de ellos entre $+1.0$ % y $-2.1$ %. El modelo usa ahora la tabla |
| [Tada, Paris e Irwin (2000)](../10-referencias.md#tada2000) | Si el ajuste es la fórmula impresa en el manual | Nada: no se pudo acceder al texto | Sin comprobar. El plan ya no depende de ello |
| [Bowie (1956)](../10-referencias.md#bowie1956) | — | No se abrió | Se cita a través de Newman, que sitúa su propio valor alrededor de un 2 % por encima en su caso de convergencia |
| [Schijve (1983)](../10-referencias.md#schijve1983) | Valores de Bowie y de Newman | La tabla 1, en la versión publicada como informe de Delft | Señala como dudoso, por bajo, el valor de Newman en $a/R=0.01$. Sólo afecta a grietas más cortas que el intervalo de búsqueda |
| [Roache (1994)](../10-referencias.md#roache1994) | El factor de seguridad del índice de convergencia | Sólo el resumen: el texto no fue accesible | El factor 3 se le atribuye a través de Roache (1997) |
| [Roache (1997)](../10-referencias.md#roache1997) | Los factores de seguridad | Las páginas 134 a 136 | 1.25 con tres o más mallas y orden medido; 3 con dos mallas |
| [Celik y coautores (2008)](../10-referencias.md#celik2008) | El orden con razones de refinamiento distintas, la extrapolación, el índice y el tamaño representativo | La versión de política editorial que aloja ASME, no el artículo final | Las ecuaciones del apartado 7.2 de [07](../07-validacion-y-pruebas.md) |
| [Bourdin, Francfort y Marigo (2008)](../10-referencias.md#bourdin2008) | La tenacidad numérica | Las páginas 102 y 103, con la ecuación 8.12 | $G_c\,(1+h/(4\varepsilon))$, con $\varepsilon=\ell/2$ en AT2. Es una estimación |
| [Tanné y coautores (2018)](../10-referencias.md#tanne2018) | La tenacidad numérica y las resistencias | Las páginas 82 a 84 y la tabla 1 | $G_c\,(1+h/(c_w\ell))$ con la convención del plan (que absorbe un factor $4$ respecto a $c_w=\int_0^1\sqrt{w}\,ds$ del artículo), para elementos lineales. Las resistencias llevan $E'$ |
| Wang (1996), *Introduction to Fracture Mechanics*, DSTO-GD-0103, ejemplo 2.1 | La viga doble en voladizo | Una [reproducción en la web](https://engineeringlibrary.org/reference/fracture-mechanics-energy-concepts-for-crack-growth) | $G=3Eh^3\delta^2/(16a^4)$ con $\delta$ la apertura total y $h$ el canto de cada brazo |
| [Griffith (1921)](../10-referencias.md#griffith1921) | La grieta central | Las páginas 169 y 170 | Coherente con $G=\pi\sigma^2a/E'$ y con la tasa incremental de la [Fase 3](../05-fase3-crecimiento-de-grieta.md) |

Salvo la tabla de Newman, estas lecturas las hizo un asistente de búsqueda. El cotejo por el autor de la memoria se registra en M-T1. [11, registro de fuentes](../11-memoria-y-defensa.md)

**Lectura posterior.** Un asistente consultó el artículo de Sapora y coautores. En su placa con taladro el par simétrico inicia a menor carga que la grieta única. La diferencia máxima ronda el 3 % con el criterio puntual y el 5.3 % con el promediado en $R/l_{ch}\approx 0.16$, usando factores de intensidad de Tada, Paris e Irwin (1985). Los ensayos se interpretaron en deformación plana. La comparación para la placa finita del ejemplo con desplazamiento impuesto sigue pendiente de F2-T6. [Sapora y coautores (2018)](../10-referencias.md#sapora2018)

## B.5 Código y cálculos propios

| Qué | Cómo | Resultado | Dónde se usa |
|---|---|---|---|
| La malla del ejemplo | `anexos/malla_ejemplo.py` sobre el archivo de entrada | Sólo hay un nodo sobre $y=0$. El tamaño mediano junto a la línea de la grieta va de 0.025 a 0.05. El máximo de 0.077 publicado entonces se calculó como raíz del área. A.8 recoge la medida posterior en dirección normal a la grieta | [Anexo A](A-benchmark-semianalitico.md), apartado A.8; [06](../06-fase4-phase-field.md) |
| Las medianas de la corrección 18 | Reproducidas: 0.021, 0.025, 0.046, 0.038 y 0.027 son la mediana de $\lvert\Delta x\rvert$ de todas las aristas de la banda, también las casi verticales | Están sesgadas a la baja. Y la punta en el cruce está en $x\in[3.0, 3.2]$, no en $[2, 3]$ | Apartado A.8 |
| La integral del reescalado de Kirsch | Forma cerrada | 9.9495 y $c_w=1.00508$. La corrección proponía 9.945 y 1.00553 | [Anexo A](A-benchmark-semianalitico.md), apartado A.3 |
| El cierre del intervalo en `'crossing'` | Prototipo, caso I | Tras una raíz exacta con redondeo desfavorable, la versión anterior no terminaba. La guarda `max(a, b − tol)` de la corrección no lo evita. Salir del bucle tras el paso de cierre, sí | [03](../03-fase1-optimizacion.md), apartado 7; apartado A.7 |
| Diente de sierra frente a escalera | Prototipo, casos C, y `benchmark_semianalitico.py` | El diente de sierra baja el mínimo entre un 0.4 % y un 0.6 %. Sin margen de ruido, `'crossing'` lo persigue y gasta 20 o 22 análisis; con margen se detiene en 7 | Apartados A.4 y A.7 |
| La rama de Israel | Lectura de `src/FFMcracking.py` en `origin/5-calculate-advancing-cracks` y ejecución aislada de la definición de `FFM_Crack` | Bajo Python 3, las importaciones locales con asterisco impiden compilar el módulo. La definición de la clase, evaluada por separado, da `NameError`. Dos funciones usan `tips_coordinates` y un método presenta una errata | [04](../04-fase2-generalizacion.md), apartado 9.2 |
| La raíz con carga no proporcional | Álgebra | La carga crítica es el menor factor no negativo que satisface a la vez tensión y energía. Con $C\ge DE$ la energía ya es admisible en cero. Con $C\lt DE$, una raíz energética positiva requiere un término mecánico que permita alcanzar el umbral | [04](../04-fase2-generalizacion.md), apartado 6.3 |
| El suelo del criterio tensional junto a la punta | Álgebra | Hace falta $h\ll l_{ch}/(2\pi)$: 0.91 en el ejemplo y 0.053 mm en el caso de la circona | [05](../05-fase3-crecimiento-de-grieta.md), apartado 4.2 |
| El ruido de la extrapolación de $G$ | Álgebra | Se multiplica por $\sqrt5$ si los dos errores son independientes y del mismo tamaño; la cota es 3 veces. Pueden estar correlacionados | [05](../05-fase3-crecimiento-de-grieta.md), apartado 6.2 |

## B.6 Registro de las 28 correcciones

| # | Corrección | Qué dio la comprobación | Cómo se aplicó | Dónde |
|---|---|---|---|---|
| 1 | F0-T4 duplicada en los borradores 3 y 7 | Cierta | Como estaba: el borrador 3 remite al 7 | [09](../09-issues-propuestos.md) |
| 2 | F2-T2 entre Mínimo y Objetivo | Cierta | Con su primera opción: F2-T2 y F2-T3 pasan a Mínimo | [04](../04-fase2-generalizacion.md), apartados 1 y 2; [08](../08-cronograma-hitos-y-riesgos.md) |
| 3 | La alternativa de P1 en el diagrama de dependencias | Cierta. Estaba en el texto y no en el diagrama | Etiquetas en las dos flechas y una nota de lectura | [08](../08-cronograma-hitos-y-riesgos.md), apartado 2 |
| 4 | Matriz de cobertura incompleta | Cierta | Filas de F3-T5, F3-T9 y F4-T1 | [07](../07-validacion-y-pruebas.md), apartado 9 |
| 5 | Redacción de los «294 DOI» | Cierta | Como estaba. El 8 de diciembre se rehízo el recuento: son 292 | [README](../README.md), [10](../10-referencias.md) |
| 6 | Ruta de la traza en `minimize_cc` | Cierta | Argumento `trace_path` | [02](../02-arquitectura-y-configuracion.md) |
| 7 | Diseño de `FFMConfig` | Cierta en tres de sus cuatro puntos. El de los escalares de NumPy no hace falta desde NumPy 1.9 | Lista de banderas como unión de las tablas; respaldo igual a la estrategia; `PATH_POINTS`, `CROSSING_SWEEP_POINTS` y `CROSSING_NOISE_MARGIN` como banderas. Lo de NumPy queda explicado, sin código | [02](../02-arquitectura-y-configuracion.md) |
| 8 | Contrato con `CrackResults` y con `random` | Cierta el 7 dic. La segunda ronda unificó la selección del ganador en `minimize_cc` con devolución de llamada | Apartado «Visualización» y estado del generador aleatorio | [02](../02-arquitectura-y-configuracion.md), [07](../07-validacion-y-pruebas.md), [Anexo C](C-revisiones-8-diciembre.md) |
| 9 | Dos salvedades matemáticas | Ciertas | Como estaban | [01](../01-fundamentos-comunes.md), apartados 6 y 7 |
| 10 | Diente de sierra frente a escalera | Cierta. Además, el diente de sierra sesga el mínimo hacia abajo | Los dos modelos, en el prototipo y en la figura | [Anexo A](A-benchmark-semianalitico.md) |
| 11 | Se prometía una detección de varios cruces que no existe | Cierta | Con su segunda opción: no se promete, y se informa la cota desde el barrido | [03](../03-fase1-optimizacion.md), apartado 7 |
| **12** | Guardas del pseudocódigo de `'crossing'` | Ciertas cuatro de cinco. La guarda `max(a, b − tol)` no evita el bucle sin fin | Las cinco, y además la salida del bucle tras el paso de cierre | [03](../03-fase1-optimizacion.md), apartado 7; prototipo |
| **13** | Afines del Anexo A | Ciertas la comprobación de pendiente y la aclaración sobre la mejora esperada. Los números de la integral de Kirsch eran erróneos. El ajuste de $F$ se desviaba, pero no donde decía | Comprobación de pendiente; integral con sus valores correctos; tabla de Newman en lugar del ajuste | [Anexo A](A-benchmark-semianalitico.md); [03](../03-fase1-optimizacion.md), apartado 8 |
| **14** | Precisión y semántica de `NFORC` | Hay un defecto, pero es otro: no se pierde precisión, la lectura da error. Con presiones funciona. El nodo compartido sí falla | Reescrita. Lectura corregida en F0-T4 y validación con cargas en F2-T1 (la regla del signo de $RE$ pasó en la segunda ronda a F1-T3) | [02b](../02b-fase0-correcciones.md), apartado 5.6; [04](../04-fase2-generalizacion.md); [09](../09-issues-propuestos.md) |
| 15 | Rediseño de `evaluate_DE` | Cierta el 7 dic. La segunda ronda precisó integrar sobre la longitud en material obtenida del camino de tensiones | Como estaba entonces, luego refinado en C.3 | [04](../04-fase2-generalizacion.md), F2-T2; [05](../05-fase3-crecimiento-de-grieta.md), F3-T1; [Anexo C](C-revisiones-8-diciembre.md) |
| 16 | Fallos reales de la rama de Israel | Ciertos | Como estaba | [04](../04-fase2-generalizacion.md), apartado 9.2; [05](../05-fase3-crecimiento-de-grieta.md); [08](../08-cronograma-hitos-y-riesgos.md), P5 |
| 17 | Otras medidas de robustez | Ciertas la sólo lectura, la comprobación de `tauc` y la petición de `ALLSE`. `explicitPrecision` y el filtro de MAXPS son limpieza. La necesidad de limpiar `Path-1` no se pudo comprobar | Todas, cada una con el peso que le dio la comprobación | [04](../04-fase2-generalizacion.md), F2-T1 y F2-T5 |
| **18** | Medidas reales de la malla | Cierta la idea. Las medianas estaban sesgadas a la baja y la zona del cruce mal situada | Con las medidas de `malla_ejemplo.py` | [06](../06-fase4-phase-field.md), apartado 4.6; apartado A.8 |
| **19** | Raíz física con carga no proporcional | Cierta, con otra regla: no es «la menor raíz positiva» | Regla completa | [04](../04-fase2-generalizacion.md), apartado 6.3 |
| 20 | Tensiones junto a la punta XFEM | Cierta | Regla de exclusión, paso mínimo y condición sobre la malla | [05](../05-fase3-crecimiento-de-grieta.md), apartados 4.2 y 6.2 |
| 21 | Criterio tautológico de F3-T6 | Cierta | Como estaba | [05](../05-fase3-crecimiento-de-grieta.md) |
| 22 | Ruido de la extrapolación de $G$ y límite de la regla de mínima energía | Ciertas | Como estaban, con la bandera `GROWTH_MAX_INCREMENT` | [05](../05-fase3-crecimiento-de-grieta.md), apartados 6.2, 6.3 y 10 |
| 23 | Fórmulas y vacíos de la Fase 4 | Ciertas | Como estaban | [06](../06-fase4-phase-field.md), apartados 4.6, 4.9 y 7 |
| **24** | Índice de convergencia de malla | Cierta la idea. El factor 1.25 y la fórmula con razones distintas no son de Roache (1994) | Con sus fuentes: Roache (1997) y Celik y coautores (2008) | [07](../07-validacion-y-pruebas.md), apartado 7.2 |
| 25 | Encuadre académico | Contenido nuevo, no una corrección | Apartado nuevo, como propuesta a acordar con Israel | [00](../00-contexto-y-alcance.md), apartado 10 |
| 26 | Desarrollo del hito de la memoria | Contenido nuevo | Documento nuevo | [11](../11-memoria-y-defensa.md) |
| 27 | Cotejo de fuentes primarias | Cierta. El apartado B.4 es un primer caso | Tarea M-T1 | [11](../11-memoria-y-defensa.md); [07](../07-validacion-y-pruebas.md), apartado 8 |
| 28 | Paquete de reproducibilidad | Contenido nuevo | Tarea M-T2 | [11](../11-memoria-y-defensa.md); [07](../07-validacion-y-pruebas.md), apartado 10 |

En negrita, las seis que se aplicaron con cambios de fondo.

El archivo de correcciones dejaba fuera de alcance la gestión de licencias, el estado de ramas y commits y las estimaciones de tiempo. Esas partes del plan no se han tocado, salvo las frases que decían que no se había ejecutado nada en Abaqus.

## B.7 Revisión independiente de la aplicación

Con las correcciones ya aplicadas, un segundo asistente revisó el resultado sin poder modificar nada: cobertura de las 28, afirmaciones frente a la salida de Abaqus, coherencia de las cifras y corrección del contenido técnico nuevo. No encontró omisiones ni cifras antiguas. Encontró ocho puntos, todos atendidos:

| # | Qué encontró | Qué se hizo | Dónde |
|---|---|---|---|
| 1 | El paquete de reproducibilidad prometía regenerar todas las figuras con las trazas, y una traza no contiene campos | El paquete incluye los datos de campo exportados del ODB que use cada figura | [11](../11-memoria-y-defensa.md), [07](../07-validacion-y-pruebas.md) |
| 2 | El prototipo recortaba el intervalo antes de comprobar que $t_{SC}$ no decrece, al revés que el pseudocódigo | Prototipo corregido y caso de prueba nuevo | `prototipo_crossing.py`, apartado A.7 |
| 3 | La malla sólo se había medido junto a la línea de la grieta, y la banda de daño de *phase field* es mucho más ancha | El 7 de diciembre se midieron franjas de 1.8 y 4.3 a cada lado. La estimación de 0.4 mm de aquel día empleaba la raíz del área. La estimación direccional vigente está en A.8 | [06](../06-fase4-phase-field.md), apartado 4.6; [Anexo A](A-benchmark-semianalitico.md), apartado A.8 |
| 4 | El factor $\sqrt5$ del ruido de $G$ necesita hipótesis: errores independientes y de igual tamaño | Hipótesis explícitas, cota de 3 veces y tolerancia fijada con el error observado | [05](../05-fase3-crecimiento-de-grieta.md) |
| 5 | En la tarea F2-T1 faltaba cerrar también la base de datos del modelo | Añadido, con su criterio de aceptación | [04](../04-fase2-generalizacion.md) |
| 6 | En dos sitios faltaba decir que la suma de `NFORC` va cambiada de signo | Corregido | [07](../07-validacion-y-pruebas.md), [04](../04-fase2-generalizacion.md) |
| 7 | Dos casos límite de la carga no proporcional: tensión mecánica nula en un punto, y $C=DE$ | Separados | [04](../04-fase2-generalizacion.md), apartado 6.3 |
| 8 | Las condiciones de rechazo de HI1 y HI4 cubrían sólo parte de sus predicciones | Primera revisión del 7 de diciembre. La segunda distingue la mejora sobre el barrido de la certificación global y pide contrastar por separado tamaño, exponentes y cargas de la entalla | [00](../00-contexto-y-alcance.md), apartado 10.3 |

## B.8 Lo que sigue sin comprobar

- Si el ajuste cerrado de $F$ es la fórmula impresa en el manual de Tada. El plan ya no lo usa.
- Qué hace Abaqus con la punta de la grieta en la malla real del ejemplo. Lo mide F1-T1.
- $RE$ por reciprocidad de Betti en $L=3.5$. Se conoce el de `ALLSE`; el del código no se imprime y no se ha recalculado. Lo hace F1-T1.
- Si dejar `Path-1` y `CSYS-1` en la sesión llega a causar un fallo.
- Las versiones de `numpy` que trae cada Abaqus anterior a 2024, con una fuente del fabricante.
- El texto completo de Roache (1994) y el artículo final de Celik y coautores (2008).
- Los hechos de la documentación que no llevan la marca Abaqus.
- Cuánto cambia la energía artificial `ALLAE` entre los dos ODB del ejemplo 1. Está guardada en ellos y se puede leer sin resolver nada. De ello depende que la referencia $RE(3.5)=0.130498$ deje de ser condicionada.
- Si la longitud efectiva de la grieta se redondea de verdad al borde del elemento: hace falta comparar la energía y la apertura de varias puntas dentro de un mismo elemento.

La lista vigente, con lo que añadieron las revisiones del día 8, está al final del [Anexo C](C-revisiones-8-diciembre.md).
