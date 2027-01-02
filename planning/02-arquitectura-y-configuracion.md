# 02. Arquitectura y configuración

[← Índice del plan](README.md) · Anterior: [01 Fundamentos comunes](01-fundamentos-comunes.md) · Siguiente: [02b Fase 0 →](02b-fase0-correcciones.md)

Este documento fija el diseño transversal que comparten las cuatro fases: el módulo de configuración con banderas, el mecanismo de selección y respaldo del optimizador, los contratos de datos y las reglas de compatibilidad. Los bocetos de código son propuestas para discutir, no implementación.

## 1. Arquitectura actual y arquitectura objetivo

Esta sección separa en dos grandes bloques independientes **el código que existe hoy** ([1.1 `[ACTUAL]`](#11-actual-arquitectura-actual--cómo-funciona-hoy-ffmcracking)) y **la ampliación propuesta para el TFM** ([1.2 `[OBJETIVO]`](#12-objetivo-arquitectura-objetivo--ampliación-del-tfm-fases-1-a-4)).

| Bloque | Estado | Qué cubre | Estructura |
|---|---|---|---|
| **1.1 `[ACTUAL]`** | Implementado hoy en `main` | `example1.py`, `example2.py`, `modOptimization.py`, `FFMcracking.py`, `modVisualization.py` | Esquema general (5 bloques) + Subesquemas **1A–1D** |
| **1.2 `[OBJETIVO]`** | Propuesta del TFM (Fases 1 a 4) | `modConfig.py`, `minimize_cc` + `'crossing'`/`'bayesian'`, `modCrackGeometry.py`, `modCriteria.py`, `modGrowth.py`, `modPhaseField.py`, `ffm-trace.json` | Esquema general (10 bloques) + Subesquemas **2A–2I** |
| **1.3 Resumen** | Comparativa de módulos | Tabla de qué módulo existe hoy y cuál se añade en cada fase | Tabla resumen |

Cada esquema general y cada subesquema va precedido de su explicación **paso a paso bloque a bloque** (un punto numerado por cada bloque del diagrama, incluidos los bloques de decisión), y los subesquemas aparecen en el mismo orden en que se recorren en su esquema principal. Para mantener los diagramas limpios y legibles, las cajas muestran únicamente el identificador y el nombre del módulo o paso; todo el detalle vive en el texto previo, indicando en cada bloque **qué entra**, **qué se define o calcula**, **qué sale** y **qué ocurre en detalle**.

---

## 1.1 [ACTUAL] Arquitectura actual — Cómo funciona hoy FFMcracking

> [!NOTE]
> **Qué describe este apartado.** Aquí se documenta **únicamente el comportamiento real del código que ya existe hoy en `main`**, tomando como hilo conductor el **Ejemplo 2** (`samples/sample2_OpenHoleBasicOptimLenght/example2.py`) porque engloba al Ejemplo 1. Todo lo nuevo del TFM aparece separado más abajo en el apartado **1.2 `[OBJETIVO]`**.

> **Relación entre el Ejemplo 1 y el Ejemplo 2.** El **Ejemplo 1** evalúa **una sola vez** una grieta fija de longitud $L = 3.5$ desde el borde del taladro (obteniendo $t_{CC} \approx 3.9020$). El **Ejemplo 2** llama a esa **misma evaluación** dentro de un bucle de optimización para encontrar qué longitud de grieta $l_c \in [0.1, 5.0]$ produce el menor factor de carga $t_{CC}$.

**Datos del problema de ejemplo:** media placa 2D elástica lineal con un taladro de radio $R = 1.0$ (`OpenHoleLongDEF-fmesh-00.inp`), espesor $1$, desplazamiento impuesto de referencia $U_2 = 0.01$ en el borde superior (`Set-3`), resistencia a tracción $\sigma_c = 70.0$, tenacidad $G_{c1} = 0.4$ (sin cortante: $\tau_c = 0.0$, $G_{c2} = 0.0$) y rango de búsqueda $L \in [0.1, 5.0]$. Las unidades son consistentes dentro del modelo (mm, MPa y N en la interpretación del plan).

### Esquema general [ACTUAL]

#### Paso a paso bloque a bloque (Actual · bloques 1 a 5)

1. **`1. samples/example2.py` (detalle en Subesquema 1A)**
   - **Entra:** el archivo de malla `OpenHoleLongDEF-fmesh-00.inp`, las propiedades del material ($\sigma_c = 70.0$, $G_{c1} = 0.4$), el paso `Loading` y el intervalo $L \in [0.1, 5.0]$.
   - **Se define / calcula:** instancia `FFM_Material`, `FFM_InputModel`, `CrackResults` y la función `objective(L)`, que convierte una longitud `L` en un segmento horizontal desde `(1.0, 0.0, 0.0)` hasta `(1.0 + L, 0.0, 0.0)` (`FFM_Crack`).
   - **Sale:** la llamada `bayesian_optimization(objective, bounds=(0.1, 5.0), n_iterations=10)` hacia `src/modOptimization.py` y las órdenes `save_if_best` / `show` hacia `src/modVisualization.py`.
   - **Qué ocurre en detalle:** es el único archivo que edita el usuario final (en el Subesquema 1A se detalla la estructura mínima común al Ejemplo 1 y al Ejemplo 2). Primero comprueba que el directorio de trabajo permita localizar `src/__init__.py` para importar los módulos compartidos. Al crear `FFM_Material`, además de guardar $\sigma_c$ y $G_{c1}$, calcula dos umbrales inalcanzables (`maxsigma = 5000e10 * sigmac` y `maxd = 1.0e10 * Gc1 / sigmac`) para que Abaqus no active daño cohesivo: así la grieta XFEM funciona únicamente como un corte elástico sin fricción y toda la física del criterio acoplado se evalúa fuera en posproceso.

2. **`2. src/modOptimization.py` (detalle en Subesquema 1B)**
   - **Entra:** la función `objective`, los límites `(0.1, 5.0)` y `n_iterations=10` (`n_initial=5` por defecto).
   - **Se define / calcula:** sortea 5 longitudes aleatorias iniciales y ejecuta 10 iteraciones ajustando dos Procesos Gaussianos (uno para $t_{SC}$ y otro para $t_{EC}$) para elegir en cada paso la longitud con mayor *Expected Improvement* (15 evaluaciones en total).
   - **Sale:** en cada evaluación, una longitud candidata `L` hacia `src/FFMcracking.py` (vía `objective(L)`); al terminar, devuelve `(best_x, best_y, x_train, y_train)` a `example2.py`.
   - **Qué ocurre en detalle:** el criterio acoplado $t_{CC}(L) = \max(t_{SC}(L), t_{EC}(L))$ tiene un pico no derivable justo donde se cruzan las dos ramas, lo que dificulta usar un único modelo suave o métodos clásicos de gradiente. Por eso el optimizador modela por separado cada rama (que sí son suaves a trozos) y luego combina sus predicciones. En la ejecución de referencia en Abaqus 2024 encontró $t_{CC} \approx 3.7411$ en $l_c \approx 2.0303$ (equivalente a un desplazamiento de inicio de $3.7411 \times 0.01 \approx 0.0374$).

3. **`3. src/FFMcracking.py` (detalle en Subesquema 1C)**
   - **Entra:** `FFM_Crack` (segmento de longitud `L`, por ejemplo `L = 3.5`) y `FFM_InputModel`.
   - **Se define / calcula:** prepara los dos modelos de Abaqus (el sano sólo la primera vez, el agrietado con XFEM en cada evaluación), extrae tensiones sobre el camino para obtener $t_{SC}$ (p. ej. $3.9020$), calcula la energía liberada $RE$ por Betti y la disipada $DE = G_{c1} \cdot l$ para obtener $t_{EC}$ (p. ej. $3.2754$), y toma $t_{CC} = \max(t_{SC}, t_{EC})$.
   - **Sale:** los modelos y órdenes de cálculo hacia Abaqus, y la terna `[t_CC, t_SC, t_EC]` de vuelta a `objective(L)`.
   - **Qué ocurre en detalle:** es el núcleo del programa. En lugar de integrar la energía elástica sobre todos los elementos de la malla (unos 160 000 en este ejemplo), aplica el teorema de reciprocidad de Betti usando únicamente desplazamientos y fuerzas en los nodos con condiciones de contorno, lo que hace el cálculo de $RE$ muy rápido y directo.

4. **`4. Abaqus/CAE y Abaqus/Standard`**
   - **Entra:** los modelos construidos por `FFMcracking.py` a partir del `.inp` (sin grieta `-EC-without` y con grieta XFEM `-EC-with`).
   - **Se define / calcula:** resuelve el sistema elástico lineal de la placa en el paso `Loading` y escribe los resultados en disco en archivos `.odb`.
   - **Sale:** las bases de datos `-EC-without.odb` y `-EC-with.odb` con los campos `S`, `U`, `RF`, `NFORC` y la geometría deformada.
   - **Qué ocurre en detalle:** Abaqus actúa aquí puramente como calculador elástico lineal. Gracias a XFEM, la grieta se introduce cortando los elementos existentes sin necesidad de volver a mallar la placa en cada longitud candidata, aunque en el código actual el archivo `.inp` se reimporta desde cero en cada iteración.

5. **`5. src/modVisualization.py` (detalle en Subesquema 1D)**
   - **Entra:** tras cada evaluación, `t_CC` mediante `save_if_best(t_CC)` (copiando `-EC-with.odb` si mejora); al finalizar las 15 evaluaciones, `x_train` e `y_train` mediante `show(x_train, y_train)`.
   - **Se define / calcula:** conserva en `compFiles/visualization/crack.odb` el ODB de la evaluación con menor $t_{CC}$ estricto y genera la gráfica de optimización y los mapas de tensión `S22`.
   - **Sale:** tres archivos PNG en `compFiles/visualization/` (`length-optimization.png`, `crack-s22.png` y `crack-opening-s22.png`).
   - **Qué ocurre en detalle:** como `FFMcracking.py` borra y sobrescribe el archivo `-EC-with.odb` en cada nueva longitud candidata, sin este módulo se perdería el modelo correspondiente al mejor resultado. Al guardar una copia inmediata cada vez que mejora `t_CC`, garantiza que al final del bucle las imágenes correspondan exactamente al óptimo encontrado.

#### Diagrama general (Actual)

```mermaid
flowchart TD
    EX["1. samples/example2.py<br/>(Subesquema 1A)"]
    OPT["2. src/modOptimization.py<br/>(Subesquema 1B)"]
    CORE["3. src/FFMcracking.py<br/>(Subesquema 1C)"]
    ABQ["4. Abaqus/CAE y Abaqus/Standard"]
    VIS["5. src/modVisualization.py<br/>(Subesquema 1D)"]

    EX --> OPT
    OPT --> CORE
    CORE <--> ABQ
    CORE --> OPT
    OPT --> EX
    EX --> VIS
```

---

### Subesquema 1A [ACTUAL] — Interior de un `sample` genérico (`example1.py` y `example2.py`)

Cualquier carpeta de ejemplo bajo `samples/<nombre_ejemplo>/` necesita como **mínimo**: (1) el archivo de entrada de Abaqus (`.inp`), (2) un script Python (`exampleN.py`) estructurado en tres bloques (`CONFIGURATION`, preparación/importación de `src/` y `Run the code`), y (3) ejecutarse con el directorio de trabajo fijado en esa carpeta para que `os.getcwd()` (directorio actual desde el que corre Python) y las rutas relativas a `src/` coincidan.

#### Paso a paso bloque a bloque (Subesquema 1A · 7 bloques)

1. **`1A.1` Bloque `CONFIGURATION`**
   - **Entra:** los parámetros del caso editados por el usuario en la cabecera del script.
   - **Se define / calcula:** rutas del modelo y salida, nombre del paso de carga, propiedades de fractura/resistencia y (en el Ejemplo 2) rango de longitudes candidatas.
   - **Sale:** las variables locales de configuración para el cuerpo del script.
   - **Qué ocurre en detalle:** concentra en las primeras 10–14 líneas todo lo que el usuario debe tocar para adaptar la plantilla a otro `.inp` u otro material, dejando sin tocar el resto del script.
   - **Paso a paso interno:**
     1. Importa `os` (módulo estándar de sistema operativo para consultar carpetas y rutas) y `sys` (módulo del intérprete que guarda `sys.path`, la lista de carpetas donde Python busca módulos).
     2. Toma el directorio de trabajo actual y normaliza separadores: `inpFilePath = os.getcwd().replace('\\', '/') + '/'`, donde `inpFilePath` es la ruta absoluta a la carpeta del ejemplo con barras `/` *(la barra final es obligatoria en el código actual porque `FFMcracking.py` concatena cadenas)*.
     3. Fija `inpFileName = 'OpenHoleLongDEF-fmesh-00.inp'` (nombre del archivo `.inp` con geometría, malla, material elástico y condiciones de contorno), `nameStep = 'Loading'` (nombre exacto del paso estático lineal de Abaqus donde se aplican las cargas) y `outRoute = inpFilePath + 'compFiles/'` (carpeta de trabajo donde se escribirán los jobs, los `.odb` y la subcarpeta de figuras).
     4. Define las propiedades del criterio acoplado: `sigmac = 70.0` (resistencia crítica a tracción $\sigma_c$ del material) y `Gc1 = 0.4` (tenacidad a fractura en modo I, $G_{c1}$, energía necesaria por unidad de nueva superficie de grieta).
     5. *Sólo en el Ejemplo 2:* añade `L_min = 1.0e-1` (longitud mínima de grieta a explorar) y `L_max = 5.0` (longitud máxima de grieta a explorar). *(El Ejemplo 1 no define límites porque evalúa una grieta fija.)*

2. **`1A.2` Comprobación de `src/` e importaciones**
   - **Entra:** `inpFilePath` (ruta de la carpeta actual del ejemplo).
   - **Se define / calcula:** localiza la raíz del repositorio, verifica que exista `src/__init__.py`, añade esa raíz a `sys.path` e importa los módulos compartidos.
   - **Sale:** los módulos `FFM` (alias de `src.FFMcracking`), `CrackResults` (clase de posproceso de `src.modVisualization`) y, en el Ejemplo 2, `modOpt` (alias de `src.modOptimization`).
   - **Qué ocurre en detalle:** evita tener copias duplicadas de `FFMcracking.py` junto a cada ejemplo (que antes provocaban importar versiones viejas) y da un mensaje de error claro si en Abaqus/CAE el usuario olvidó ejecutar *File → Set Work Directory*.
   - **Paso a paso interno:**
     1. Sube dos niveles desde la carpeta del ejemplo (`samples/<caso>/` → `samples/` → raíz) usando `os.pardir` (constante `'..'` de carpeta padre) y guarda esa ruta en `repository_root` (ruta absoluta a la carpeta raíz de `FFMcracking`).
     2. Comprueba con `os.path.isfile(...)` si existe `src/__init__.py` dentro de `repository_root`. Si falta, detiene el script con `RuntimeError` indicando fijar el directorio de trabajo en la carpeta del ejemplo.
     3. Comprueba `if sys.path[:1] != [repository_root]:` (si la raíz del repositorio no es ya la primera ruta de búsqueda de Python) y, si no lo es, ejecuta `sys.path.insert(0, repository_root)` (evitando duplicar entradas si se relanza el script varias veces en la misma sesión de Abaqus/CAE).
     4. Importa `from src import FFMcracking as FFM` y `from src.modVisualization import CrackResults`.
     5. *Sólo en el Ejemplo 2:* importa también `from src import modOptimization as modOpt`.

3. **`1A.3` Creación de objetos base**
   - **Entra:** `sigmac` (resistencia crítica a tracción $\sigma_c$), `Gc1` (tenacidad a fractura en modo I, $G_{c1}$), `inpFilePath` (carpeta del `.inp`), `inpFileName` (nombre del `.inp`), `nameStep` (paso de carga) y `outRoute` (carpeta de salida).
   - **Se define / calcula:** instancia `FFM_Material`, `FFM_InputModel` y `CrackResults`.
   - **Sale:** los contenedores `material_1` (propiedades del material), `model_1` (datos del modelo de entrada) y `results` (gestor del mejor ODB y figuras).
   - **Qué ocurre en detalle:** agrupa material, rutas y posproceso en objetos reutilizables para no pasar decenas de parámetros sueltos a cada función. En este punto `FFM_InputModel` **sólo guarda la ruta al `.inp` en memoria** y todavía no abre Abaqus; la importación real con `mdb.ModelFromInputFile` ocurre dentro de `Compute_crit_factor_FFM` (`1C.2` y `1C.5`). Además, al crear `FFM_Material` se preparan dos umbrales artificiales (`maxsigma` y `maxd`) necesarios por cómo funciona **XFEM** en Abaqus (que luego se inyectan en el modelo dentro de `generate_crack`, en `1C.6`):
     - **¿Qué es XFEM y por qué lo usa FFMcracking?** En elementos finitos convencionales (FEM), introducir una grieta de longitud `L` obliga a rehacer la malla para que los bordes de los elementos coincidan con la grieta (si el optimizador prueba 15 longitudes, habría que remallar 15 veces). **XFEM** (*Extended Finite Element Method*) permite «cortar» los elementos ya existentes añadiendo una discontinuidad matemática dentro de los elementos atravesados por la grieta, sin cambiar la malla, de modo que el mismo `.inp` sirve para cualquier `L`.
     - **El problema con cómo funciona XFEM en Abaqus:** Abaqus diseñó XFEM para simular rotura cohesiva progresiva, por lo que obliga a definir dos propiedades de daño en el material: **iniciación de daño** (`MaxpsDamageInitiation`, tensión principal máxima a partir de la cual un elemento empieza a romperse) y **evolución de daño** (`DamageEvolution`, apertura máxima hasta la separación completa). Si se introdujeran ahí los valores reales del material ($\sigma_c = 70$, $G_{c1} = 0.4$), ocurrirían dos cosas que romperían el Criterio Acoplado (FFM): (1) Abaqus podría hacer crecer la grieta por su cuenta durante el cálculo, alterando la longitud `L` que se quería evaluar; y (2) el modelo dejaría de ser elástico lineal al aparecer daño no lineal, invalidando tanto la proporcionalidad de cargas ($t \cdot \sigma$, $t^2 \cdot RE$) como el teorema de reciprocidad de Betti.
     - **La solución: el «corte geométrico» (`maxsigma` y `maxd`):** en `FFM_Material` (`src/FFMcracking.py:31-32`) se calculan dos umbrales artificialmente gigantescos (`maxsigma = 5000e10 * sigmac` $= 3.5\times 10^{15}$ y `maxd = 1.0e10 * Gc1 / sigmac` $\approx 5.71\times 10^{7}$). Como ningún elemento alcanza jamás esa tensión ni esa apertura, Abaqus nunca propaga la grieta ni daña ningún elemento nuevo: la grieta insertada en `generate_crack` actúa únicamente como un **corte geométrico limpio, abierto y sin fricción**, el sólido entero permanece 100 % elástico lineal y toda la física real de la fractura ($\sigma_c$, $G_{c1}$, $t_{SC}$, $t_{EC}$ por Betti y $t_{CC} = \max(t_{SC}, t_{EC})$) la calcula Python en posproceso.
   - **Paso a paso interno:**
     1. Crea `material_1 = FFM.FFM_Material(sigmac=sigmac, tauc=0.0, Gc1=Gc1, Gc2=0.0)`, donde `tauc` es la resistencia crítica a cortante y `Gc2` la tenacidad en modo II (ambas a `0.0` porque estos ejemplos son de tracción pura en modo I). Internamente guarda esos cuatro valores y calcula los dos umbrales artificiales inalcanzables explicados arriba: `maxsigma = 5000e10 * sigmac` (tensión máxima de iniciación de daño XFEM, $3.5\times 10^{15}$) y `maxd = 1.0e10 * Gc1 / sigmac` (desplazamiento máximo de evolución de daño XFEM, $\approx 5.71\times 10^{7}$), que impiden que Abaqus inicie o propague daño cohesivo.
     2. Crea `model_1 = FFM.FFM_InputModel(inpFilePath, inpFileName, nameStep, outRoute, material_1)`, objeto contenedor que agrupa las rutas, el paso y `material_1`, y expone métodos de lectura (`extract_sigmac`, `extract_Gc`, `extract_maxsigma`, `extract_maxd`).
     3. Crea `results = CrackResults(model_1)` *(en `example2.py` antes del bucle; en `example1.py` justo tras `Compute_crit_factor_FFM`)*. Internamente construye `self.source` (ruta esperada del ODB agrietado `compFiles/OpenHoleLongDEF-fmesh-00-EC-with.odb`), `self.directory` (carpeta `compFiles/visualization/`), `self.odb_path` (ruta de la copia `crack.odb`), e inicializa `self.best_factor = None` (menor factor registrado hasta el momento) y `self.snapshot_ready = False` (bandera que indica si ya existe un `crack.odb` válido en disco).

4. **`1A.4` Decisión de tipo de ejemplo**
   - **Entra:** el propósito del script (`example1.py` frente a `example2.py`).
   - **Se define / calcula:** distingue entre un problema directo (grieta fija conocida) y un problema de optimización (buscar la longitud óptima $l_c$).
   - **Sale:** flujo hacia la rama de evaluación única (`1A.5`) o hacia la rama de optimización (`1A.6`).
   - **Qué ocurre en detalle:** no es un `if` dentro del código, sino la bifurcación entre los dos tipos de script plantilla en `samples/`. Deja claro que el Ejemplo 2 no reemplaza al Ejemplo 1, sino que reutiliza exactamente su misma evaluación nuclear dentro de un bucle.
   - **Paso a paso interno:**
     1. Si el usuario ya conoce los dos extremos de la grieta candidata y sólo quiere su factor de carga crítico, el script sigue la plantilla de `1A.5` (Ejemplo 1).
     2. Si el usuario conoce el origen y la dirección pero desconoce la longitud crítica $l_c$ dentro de `[L_min, L_max]`, el script envuelve el núcleo en `objective(L)` (función que evalúa cualquier longitud candidata `L`) y delega en el optimizador según `1A.6` (Ejemplo 2).

5. **`1A.5` Rama Ejemplo 1 (grieta fija)**
   - **Entra:** `model_1` (modelo de entrada), `results` (gestor visual) y las coordenadas fijas de los dos extremos de la grieta.
   - **Se define / calcula:** construye un único `FFM_Crack`, evalúa `Compute_crit_factor_FFM` una sola vez y guarda la copia del ODB agrietado.
   - **Sale:** `critical_factor_CC` (factor crítico acoplado único, `3.9020145683789984` en la referencia de Abaqus 2024) y `crack.odb` guardado, hacia `1A.7`.
   - **Qué ocurre en detalle:** es el caso mínimo para comprobar que un modelo `.inp` nuevo funciona en FFMcracking antes de gastar tiempo en optimizar: genera un único par de simulaciones (`-EC-without` y `-EC-with`).
   - **Paso a paso interno:**
     1. Define `coordinates_1 = [(1.0, 0.0, 0.0), (4.5, 0.0, 0.0)]` (lista con las coordenadas 3D `(x, y, z)` del punto inicial en el borde derecho del taladro de radio $R = 1.0$ y del punto final a longitud $L = 3.5$).
     2. Instancia `crack_1 = FFM.FFM_Crack(coordinates_1)` (objeto grieta que almacena `tips_coordinates`, la lista de extremos).
     3. Ejecuta `[critical_factor_CC, critical_factor_SC, critical_factor_EC] = FFM.Compute_crit_factor_FFM(crack_1, model_1)`, obteniendo los tres multiplicadores de carga: `critical_factor_CC` (factor acoplado $t_{CC} \approx 3.9020$), `critical_factor_SC` (factor tensional $t_{SC} \approx 3.9020$) y `critical_factor_EC` (factor energético $t_{EC} \approx 3.2754$).
     4. Llama a `results.save_if_best(critical_factor_CC)`: al ser la única evaluación, copia `-EC-with.odb` a `compFiles/visualization/crack.odb`.

6. **`1A.6` Rama Ejemplo 2 (optimización de longitud)**
   - **Entra:** `model_1` (modelo de entrada), `results` (gestor visual), `bounds = (0.1, 5.0)` (tupla `(L_min, L_max)` con el intervalo de búsqueda) y `n_iterations = 10` (número de iteraciones bayesianas tras el muestreo inicial).
   - **Se define / calcula:** define la función puente `objective(L)` y ejecuta `bayesian_optimization` durante 5 puntos iniciales + 10 iteraciones.
   - **Sale:** `best_x` (longitud óptima encontrada, $\approx 2.0303$), `best_y` (menor factor acoplado encontrado, $\approx 3.7411$) y las listas `x_train` (las 15 longitudes evaluadas) e `y_train` (los 15 factores $t_{CC}$ correspondientes), hacia `1A.7`.
   - **Qué ocurre en detalle:** `objective(L)` traduce el lenguaje del optimizador (un número escalar `L` y una lista de tres factores) al lenguaje del núcleo FFM (coordenadas 3D en `FFM_Crack`), y se encarga además de preservar el mejor ODB antes de que la siguiente iteración lo borre.
   - **Paso a paso interno:**
     1. Define `objective(L)` (función objetivo que recibe una longitud candidata `L`), la cual en cada llamada hace 6 operaciones:
        - Calcula `coordinates_1 = [(1.0, 0.0, 0.0), (1.0 + L, 0.0, 0.0)]` (extremos 3D de la grieta horizontal de longitud `L` desde el borde del taladro).
        - Crea `crack_1 = FFM.FFM_Crack(coordinates_1)` (objeto grieta para esa candidata).
        - Llama a `FFM.Compute_crit_factor_FFM(crack_1, model_1)` para obtener `[critical_factor_CC, critical_factor_SC, critical_factor_EC]` (factores acoplado, tensional y energético).
        - Imprime en consola `Evaluated for L = <L> and got crit factor = <t_CC>`.
        - Llama a `results.save_if_best(critical_factor_CC)` inmediatamente, antes de que la siguiente evaluación sobreescriba `-EC-with.odb`.
        - Devuelve la lista completa `[critical_factor_CC, critical_factor_SC, critical_factor_EC]` (necesaria porque `modOptimization` ajusta dos Procesos Gaussianos separados, uno a $t_{SC}$ y otro a $t_{EC}$).
     2. Fija `bounds = (L_min, L_max)` (intervalo de búsqueda) y `n_iterations = 10` (iteraciones bayesianas).
     3. Lanza `best_x, best_y, x_train, y_train = modOpt.bayesian_optimization(objective, bounds, n_iterations)` (que realiza 15 llamadas a `objective(L)` y devuelve la mejor pareja y ambos historiales).

7. **`1A.7` Impresión y exportación (`results.show`)**
   - **Entra:** los resultados numéricos (`critical_factor_CC` en Ejemplo 1; `best_x`, `best_y`, `x_train`, `y_train` en Ejemplo 2) y `results` (con `crack.odb` listo).
   - **Se define / calcula:** escribe el resultado numérico en consola/`abaqus.rpy` y dispara el posproceso automático en Abaqus.
   - **Sale:** salida textual y las figuras PNG en `compFiles/visualization/`.
   - **Qué ocurre en detalle:** entrega tanto los valores numéricos finales (que permiten escalar la carga nominal $U_2 = 0.01$ al inicio predicho, p. ej. $3.7411 \times 0.01 \approx 0.0374$) como la comprobación visual de que la grieta XFEM se ha abierto correctamente.
   - **Paso a paso interno:**
     1. *En Ejemplo 1:* imprime `The critical factor is: <critical_factor_CC>` y llama a `results.show()` sin argumentos (`lengths=None`), por lo que omite la curva XY y exporta únicamente `crack-s22.png` y `crack-opening-s22.png`.
     2. *En Ejemplo 2:* imprime `The critical factor is: <best_y> for a increment of crack length of <best_x>`, seguido de `x_train` (longitudes probadas) e `y_train` (factores obtenidos), y llama a `results.show(x_train, y_train)`, que exporta primero `length-optimization.png` y luego `crack-s22.png` y `crack-opening-s22.png` sobre el ODB de `best_x`.

#### Diagrama (Subesquema 1A)

```mermaid
flowchart TD
    D1["1A.1 Bloque CONFIGURATION"] --> D2["1A.2 Comprobación src/ e importaciones"]
    D2 --> D3["1A.3 Objetos base"]
    D3 --> D4{"1A.4 ¿Grieta fija o optimización?"}
    D4 -->|"Ejemplo 1"| D5["1A.5 FFM_Crack fijo + Compute_crit_factor_FFM"]
    D4 -->|"Ejemplo 2"| D6["1A.6 objective(L) + bayesian_optimization"]
    D5 --> D7["1A.7 print() y results.show()"]
    D6 --> D7
```

---

### Subesquema 1B [ACTUAL] — Interior de `src/modOptimization.py` (`bayesian_optimization`)

#### Paso a paso bloque a bloque (Subesquema 1B · 9 bloques)

1. **`1B.1` Sorteo inicial**
   - **Entra:** `bounds = (0.1, 5.0)` (tupla con los límites inferior y superior de longitud) y `n_initial = 5` (número de puntos iniciales aleatorios, valor por defecto en la firma de `bayesian_optimization`).
   - **Se define / calcula:** sortea 5 longitudes aleatorias iniciales distribuidas uniformemente en el intervalo.
   - **Sale:** la lista `x_train` (vector de longitudes ya evaluadas o por evaluar en el conjunto de entrenamiento) con las 5 longitudes de arranque.
   - **Qué ocurre en detalle:** un Proceso Gaussiano necesita unas muestras iniciales repartidas por el dominio antes de poder predecir dónde puede estar el mínimo. Al usar el generador global `random` sin semilla fija, cada ejecución arranca en 5 puntos distintos (motivo por el que dos ejecuciones documentadas del Ejemplo 2 dieron resultados ligeramente distintos: `3.7411` en `L = 2.0303` frente a `3.7688` en `L = 2.1788`).
   - **Paso a paso interno:**
     1. Ejecuta `x_train = [random.uniform(*bounds) for _ in range(n_initial)]` (sortea `n_initial` valores reales uniformes entre `bounds[0]` y `bounds[1]`).
     2. Obtiene 5 números reales en `[0.1, 5.0]` (por ejemplo `[0.45, 1.80, 3.50, 4.20, 2.60]`), sin ordenar y sin comprobar si dos puntos caen muy cerca entre sí.

2. **`1B.2` Evaluación inicial**
   - **Entra:** la lista `x_train` (las 5 longitudes iniciales) y `obj_func` (la función objetivo recibida como argumento, es decir, `objective(L)` de `example2.py`).
   - **Se define / calcula:** evalúa el criterio acoplado en Abaqus para cada una de las 5 longitudes iniciales.
   - **Sale:** `y_train_lists` (lista de 5 listas, donde cada elemento es la terna `[t_CC, t_SC, t_EC]` de esa longitud).
   - **Qué ocurre en detalle:** aquí se consume un tercio del presupuesto total de 15 simulaciones con grieta. La primera llamada crea además el ODB sin grieta (`-EC-without.odb`), y las cuatro siguientes lo reutilizan.
   - **Paso a paso interno:**
     1. Ejecuta `y_train_lists = [obj_func(x) for x in x_train]`, donde `x` recorre cada longitud inicial.
     2. Cada llamada a `obj_func(x)` entra en `Compute_crit_factor_FFM` (Subesquema 1C), imprime el resultado en consola, actualiza `crack.odb` vía `save_if_best` si mejora y devuelve `[t_CC, t_SC, t_EC]`.

3. **`1B.3` Separación de historiales**
   - **Entra:** `x_train` (longitudes iniciales) e `y_train_lists` (sus 5 ternas `[t_CC, t_SC, t_EC]`).
   - **Se define / calcula:** descompone las ternas en tres listas separadas (acoplado, tensión y energía) y localiza el mejor candidato inicial.
   - **Sale:** `y_train` (lista de factores acoplados $t_{CC}$), `y_train_f1` (lista de factores tensionales $t_{SC}$), `y_train_f2` (lista de factores energéticos $t_{EC}$) y la pareja `(best_x, best_y)` (mejor longitud y menor factor $t_{CC}$ observados hasta el momento).
   - **Qué ocurre en detalle:** separar `y_train_f1` y `y_train_f2` es el rasgo central del algoritmo actual: en lugar de intentar ajustar un modelo suave al máximo $t_{CC} = \max(t_{SC}, t_{EC})$ (que tiene un pico no derivable en el cruce), guarda por separado cada rama, que sí es suave.
   - **Paso a paso interno:**
     1. Extrae `y_train = [y_train_lists[i][0] ...]` (componente 0: $t_{CC}$), `y_train_f1 = [y_train_lists[i][1] ...]` (componente 1: $t_{SC}$) e `y_train_f2 = [y_train_lists[i][2] ...]` (componente 2: $t_{EC}$).
     2. Calcula `best_x = x_train[np.argmin(y_train)]` (longitud correspondiente al mínimo de `y_train`) y `best_y = min(y_train)` (valor de ese mínimo).

4. **`1B.4` Ajuste de Procesos Gaussianos (`gaussian_process`)**
   - **Entra:** `x_train` (longitudes ya evaluadas), `y_train_f1` (valores $t_{SC}$ observados), `y_train_f2` (valores $t_{EC}$ observados) y `x_pred` (una longitud candidata donde se quiere predecir el valor).
   - **Se define / calcula:** construye dos modelos sustitutos (Procesos Gaussianos con kernel RBF) independientes: uno para predecir $t_{SC}(x_{\text{pred}})$ y otro para $t_{EC}(x_{\text{pred}})$.
   - **Sale:** `mean_f1`, `mean_f2` (medias predichas para $t_{SC}$ y $t_{EC}$ en `x_pred`) y `variance_f1`, `variance_f2` (varianzas o incertidumbres cuadráticas de esas predicciones).
   - **Qué ocurre en detalle:** toda la matemática está implementada con `math` y `numpy` (sin SciPy ni Scikit-Learn) para correr dentro de Abaqus. Como `length_scale=1.0` (escala de correlación del kernel RBF) y `noise=1e-6` (término de regularización diagonal) son fijos y no se filtran infinitos, si entra un `inf` (por ejemplo de un camino comprimido) se corrompen las predicciones, y si se repite un punto `x_train` la matriz `K` sólo se mantiene invertible gracias al término `noise`.
   - **Paso a paso interno (dentro de `gaussian_process(x_train, y_train, x_pred, noise=1e-6)`):**
     1. Sea `n = len(x_train)` (número de puntos evaluados hasta ese instante). Construye la matriz de covarianza `K` ($n \times n$) evaluando `rbf_kernel(xi, xj, length_scale=1.0)` $= \exp\left(-\frac{(x_i - x_j)^2}{2 \cdot 1.0^2}\right)$ (mide la similitud entre dos longitudes `xi`, `xj`) para todos los pares de `x_train`.
     2. Añade regularización diagonal `K += noise * np.eye(n)` (con `noise = 1e-6` y `np.eye(n)` la matriz identidad $n \times n$) e invierte la matriz obteniendo `K_inv = np.linalg.inv(K)`.
     3. Calcula `k_star` (vector de covarianzas entre el punto a predecir `x_pred` y cada `xi` de `x_train`) y `k_star_star = rbf_kernel(x_pred, x_pred)` (autocovarianza del punto consigo mismo, igual a `1.0`).
     4. Obtiene la media predictiva `mean = k_star · (K_inv · y_train)` y la varianza predictiva `variance = max(0, k_star_star - k_star · (K_inv · k_star))` (acotada a $\ge 0$ frente a redondeos).
     5. Esto se ejecuta dos veces por cada candidato `x_pred`: una con `y_train_f1` ($t_{SC}$) y otra con `y_train_f2` ($t_{EC}$).

5. **`1B.5` Cálculo de *Expected Improvement* (`expected_improvement`)**
   - **Entra:** `x_candidates = np.linspace(0.1, 5.0, 100)` (rejilla fija de 100 longitudes candidatas equidistantes en el intervalo), las predicciones de los dos GP y `best_y` (mejor $t_{CC}$ conocido).
   - **Se define / calcula:** combina ambos GP en una media y desviación efectivas del criterio acoplado y puntúa cuánto se espera mejorar `best_y` en cada uno de los 100 candidatos.
   - **Sale:** `ei_values` (lista de 100 puntuaciones de mejora esperada, una por cada punto de `x_candidates`).
   - **Qué ocurre en detalle:** la función de adquisición EI balancea **explotación** (probar longitudes donde `mean` predicho es menor que `best_y`, cerca del cruce) y **exploración** (probar longitudes con gran incertidumbre `std_dev` donde aún no se ha evaluado). El parámetro `xi = 0.01` (margen mínimo de mejora exigida) empuja ligeramente hacia la exploración.
   - **Paso a paso interno (para cada `x_pred` de los 100 puntos de `x_candidates`):**
     1. Obtiene `(mean_f1, variance_f1)` y `(mean_f2, variance_f2)` llamando a `gaussian_process`, y calcula las desviaciones típicas `std_dev_f1 = sqrt(variance_f1)` y `std_dev_f2 = sqrt(variance_f2)`.
     2. Combina las medias como `mean = max(mean_f1, mean_f2)` (estimación del factor acoplado $t_{CC}$).
     3. Calcula `low_conf_interval = max(mean_f1 - std_dev_f1, mean_f2 - std_dev_f2)` (cota inferior a una desviación típica de la combinación) y define la desviación efectiva `std_dev = |mean - low_conf_interval|`.
     4. Calcula `z = (best_y - mean - xi) / std_dev` (mejora esperada estandarizada en unidades de desviación típica, con `xi = 0.01`; vale `0` si `std_dev == 0`).
     5. Evalúa `ei = (best_y - mean - xi) * norm_cdf(z) + std_dev * norm_pdf(z)` (valor escalar de *Expected Improvement*) usando las funciones propias `norm_pdf` (densidad normal estándar) y `norm_cdf` (función de distribución acumulada normal estándar, basada en `math.erf`).

6. **`1B.6` Selección y evaluación del siguiente candidato**
   - **Entra:** `x_candidates` (las 100 longitudes de la rejilla, con paso $\approx 0.0495$ en `[0.1, 5.0]`), `ei_values` (sus 100 puntuaciones EI) y `obj_func` (`objective(L)`).
   - **Se define / calcula:** selecciona la longitud de la rejilla con mayor EI y ejecuta el análisis real en Abaqus para esa longitud.
   - **Sale:** `next_x` (longitud seleccionada) y `[next_y, next_y_f1, next_y_f2]` (factores reales $t_{CC}$, $t_{SC}$ y $t_{EC}$ calculados en Abaqus para `next_x`).
   - **Qué ocurre en detalle:** como la rejilla de 100 puntos es fija y el algoritmo actual no tiene caché ni excluye puntos ya evaluados, si el máximo de EI recae sobre una longitud ya probada, se vuelve a lanzar Abaqus para el mismo caso (en la ejecución de referencia de 15 evaluaciones, 4 fueron repeticiones y sólo se evaluaron 11 longitudes distintas).
   - **Paso a paso interno:**
     1. Toma `next_x = x_candidates[np.argmax(ei_values)]` (candidato cuya puntuación EI es máxima).
     2. Llama a `[next_y, next_y_f1, next_y_f2] = obj_func(next_x)` (disparando `Compute_crit_factor_FFM` y `save_if_best`).

7. **`1B.7` Actualización del historial**
   - **Entra:** `next_x` (longitud evaluada), `[next_y, next_y_f1, next_y_f2]` (sus factores), las cuatro listas de entrenamiento (`x_train`, `y_train`, `y_train_f1`, `y_train_f2`) y `(best_x, best_y)`.
   - **Se define / calcula:** añade el nuevo punto al conjunto de entrenamiento y actualiza el mejor resultado si hay mejora estricta.
   - **Sale:** las cuatro listas con un elemento más y `(best_x, best_y)` actualizado.
   - **Qué ocurre en detalle:** exigir mejora estricta (`next_y < best_y`) garantiza que, en caso de empate, `bayesian_optimization` y `CrackResults.save_if_best` coincidan y conserven ambos la primera evaluación que obtuvo ese valor.
   - **Paso a paso interno:**
     1. Ejecuta `x_train.append(next_x)`, `y_train_f1.append(next_y_f1)`, `y_train_f2.append(next_y_f2)` y `y_train.append(next_y)`.
     2. Comprueba `if next_y < best_y:` y, si se cumple, actualiza `best_x, best_y = next_x, next_y`.

8. **`1B.8` Comprobación del contador de iteraciones**
   - **Entra:** el contador del bucle `for _ in range(n_iterations)` (`n_iterations = 10` en el Ejemplo 2).
   - **Se define / calcula:** verifica si se han completado las 10 iteraciones bayesianas.
   - **Sale:** si quedan («sí»), vuelve a `1B.4` para reajustar ambos GP con el nuevo punto; si no («no»), termina el bucle y pasa a `1B.9`.
   - **Qué ocurre en detalle:** el optimizador actual no tiene criterio de parada por tolerancia en longitud ni en factor crítico (issue #9): siempre ejecuta las 10 iteraciones completas, tanto si ya convergió en la iteración 4 como si aún le falta precisión.
   - **Paso a paso interno:**
     1. Incrementa el índice del bucle `for`.
     2. Si aún no ha alcanzado `n_iterations`, genera de nuevo `x_candidates` y repite `1B.4`–`1B.7`; si ya alcanzó 10, sale del bucle.

9. **`1B.9` Retorno del resultado**
   - **Entra:** `best_x` (mejor longitud), `best_y` (menor factor $t_{CC}$), `x_train` (las 15 longitudes) e `y_train` (los 15 factores $t_{CC}$).
   - **Se define / calcula:** devuelve directamente las cuatro variables sin posprocesarlas ni filtrar repetidos.
   - **Sale:** la tupla `(best_x, best_y, x_train, y_train)` hacia `example2.py`.
   - **Qué ocurre en detalle:** el resultado devuelto es siempre una longitud **realmente evaluada en Abaqus** (nunca un mínimo interpolado por los Procesos Gaussianos). En la ejecución de referencia devolvió `best_x = 2.030303...` y `best_y = 3.741122...`.
   - **Paso a paso interno:**
     1. Ejecuta `return best_x, best_y, x_train, y_train`.

#### Diagrama (Subesquema 1B)

```mermaid
flowchart TD
    A["1B.1 Sorteo inicial"] --> B["1B.2 Evaluación inicial"]
    B --> C["1B.3 Separación de historiales"]
    C --> D["1B.4 gaussian_process"]
    D --> E["1B.5 expected_improvement"]
    E --> F["1B.6 Selección y evaluación"]
    F --> G["1B.7 Actualización del historial"]
    G --> H{"1B.8 ¿Quedan iteraciones?"}
    H -->|"sí"| D
    H -->|"no"| I["1B.9 Retorno de resultado"]
```

---

### Subesquema 1C [ACTUAL] — Interior de `src/FFMcracking.py` (`Compute_crit_factor_FFM`)

En `Compute_crit_factor_FFM` se ejecutan **dos simulaciones** de Abaqus/Standard, y aunque el primer archivo lleve `-EC` en el nombre (`-EC-without.odb`) por convención heredada, **sí se calcula el criterio tensional** dentro de este módulo: el cálculo sin grieta se aprovecha primero para evaluar $t_{SC}$ (`1C.3`–`1C.4`) y después como estado 1 sano en el balance energético de Betti (`1C.5`–`1C.9`). Los resultados guardados en cada `.odb` proceden de `variable=PRESELECT` en el `.inp` y de la petición adicional `FieldOutputRequest('EC0', variables=('U','TF','NFORC','RF','CDISP','CSTRESS','CF','PHILSM'))`:

| Simulación / ODB | Variable guardada | Qué es | Para qué la usa FFMcracking |
| :--- | :--- | :--- | :--- |
| **1. Modelo sano** (`-EC-without.odb`, sin grieta) | **`S`** (`S11`, `S22`, `S12`) | Tensor de tensiones en puntos de integración | Se rota al sistema local de la grieta (`CSYS-1`) y se muestrea en 100 puntos (`Path-1`). **`S22` ($\sigma_{nn}$, tensión normal a la grieta) sirve para calcular el criterio tensional $t_{SC}$** (`1C.3`–`1C.4`). `S11` (`stt`) y `S12` (`stn`) también se extraen, aunque hoy `evaluate_stress_criterion` sólo usa `snn`. |
| **1. Modelo sano** (`-EC-without.odb`) | **`U`** (`U1`, `U2`) | Desplazamientos nodales | Da el estado 1 (sano) `(Ux1_BC, Uy1_BC)` en los nodos con condiciones de contorno para el **teorema de Betti** (`1C.5`). |
| **1. Modelo sano** (`-EC-without.odb`) | **`RF`** | Fuerzas de reacción en nodos con desplazamiento impuesto | Da `(Fx1_BC, Fy1_BC)` en nodos de `listaNodesDesp` (en los Ejemplos 1 y 2: `Set-1`, `Set-2`, `Set-3`) para **Betti** (`1C.5`). |
| **1. Modelo sano** (`-EC-without.odb`) | **`NFORC`** (`NFORC1`, `NFORC2`) | Fuerzas nodales equivalentes | Sólo se usa si el modelo tiene cargas en fuerza (`listaNodesForce`) para completar `(Fx1_BC, Fy1_BC)`. En los Ejemplos 1 y 2 está vacía y no interviene. |
| **2. Modelo agrietado** (`-EC-with.odb`, con grieta XFEM) | **`U`** (`U1`, `U2`) | Desplazamientos nodales con grieta | Da el estado 2 (agrietado) `(Ux2_BC, Uy2_BC)` para **Betti** (`1C.8`) y la geometría deformada para la figura `crack-opening-s22.png` (`1D.8`). |
| **2. Modelo agrietado** (`-EC-with.odb`) | **`RF`** y **`NFORC`** | Reacciones y fuerzas nodales con grieta | Dan `(Fx2_BC, Fy2_BC)` del estado 2 para **Betti** (`1C.8`). Con `(U1, F1)` y `(U2, F2)` se obtiene la energía liberada `RE`. |
| **2. Modelo agrietado** (`-EC-with.odb`) | **`S`** (`S11`, `S22`) | Tensiones con grieta | `evaluate_DE` (`1C.8`) lee `S11` sobre `Path-1` con `TRUE_DISTANCE` sólo para **medir la longitud efectiva de grieta `cracklength`** dentro del sólido (y calcular $DE = G_{c1} \cdot l$). Además, `modVisualization.py` (`1D.7`–`1D.8`) lee **`S22`** para pintar los mapas `crack-s22.png` y `crack-opening-s22.png`. |
| **Ambas** (diagnóstico / no leídas por Python) | **`PHILSM`** | Función *level-set* de la grieta XFEM | Permite ver en Abaqus/CAE qué elementos corta la grieta; el script Python no la lee. |
| **Ambas** (diagnóstico / no leídas por Python) | **`TF`, `CDISP`, `CSTRESS`, `CF`** | Fuerza total nodal y variables de contacto | Se piden en `EC0` por compatibilidad/diagnóstico en modelos con contacto o inspección manual, pero `FFMcracking.py` no las lee en los cálculos actuales. |

#### Paso a paso bloque a bloque (Subesquema 1C · 10 bloques)

1. **`1C.1` Preparación y caché del modelo sano**
   - **Entra:** `CrackFFM` (objeto `FFM_Crack` con `tips_coordinates`, los extremos 3D de la grieta candidata) y `OriginalModel` (objeto `FFM_InputModel` con rutas, paso `Loading` y material).
   - **Se define / calcula:** cierra cualquier `mdb` abierto, crea `compFiles/` si no existe, cambia el directorio de trabajo a `outRoute`, abre `Mdb()` y comprueba si existe `OpenHoleLongDEF-fmesh-00-EC-without.odb`.
   - **Sale:** la decisión de lanzar el job sin grieta (1.ª llamada) o reutilizar el ODB existente (llamadas 2 a 15).
   - **Qué ocurre en detalle:** esta comprobación ahorra resolver la placa intacta 14 veces, pero en el código actual sólo mira el nombre del archivo: si el usuario edita el `.inp` sin vaciar `compFiles/`, reutilizaría resultados antiguos (defecto corregido en F0-T1 mediante huella SHA-256).
   - **Paso a paso interno:**
     1. Ejecuta `mdb.close()` para cerrar cualquier base de datos de modelos previa abierta en Abaqus/CAE.
     2. Cambia al directorio de entrada `os.chdir(OriginalModel.inpFilePath)` y construye: `inpFileTotal = OriginalModel.inpFilePath + OriginalModel.inpFileName` (ruta completa al `.inp`), `modelName = OriginalModel.inpFileName[:-4] + '-Original'` (nombre del modelo en `mdb`, quitando `.inp`), `jobNameEC = OriginalModel.inpFileName[:-4] + '-EC'` (prefijo común de los jobs), `nameStep = OriginalModel.nameStep` (`'Loading'`, nombre del paso de carga) y `outRoute = OriginalModel.outRoute` (carpeta `compFiles/`).
     3. Si `outRoute` no existe (`not os.path.isdir(outRoute)`), la crea con `os.mkdir(outRoute[:-1])` y cambia el directorio de trabajo allí (`os.chdir(outRoute)`).
     4. Pone la vista de pieza en representación de referencia, inicializa una base de datos vacía `Mdb()` y limpia el visor (`displayedObject=None`).
     5. Comprueba `if jobNameEC + '-without.odb' not in os.listdir(outRoute):`: si falta el ODB sano pasa a `1C.2`; si ya existe, salta directo a abrirlo con `openOdb(...)`.

2. **`1C.2` Simulación sin grieta (`-EC-without`)**
   - **Entra:** `inpFileTotal` (ruta a `OpenHoleLongDEF-fmesh-00.inp`), `modelName`, `jobNameEC` y `nameStep = 'Loading'`.
   - **Se define / calcula:** importa el `.inp`, añade la petición `FieldOutputRequest('EC0', ..., variables=('U','TF','NFORC','RF','CDISP','CSTRESS','CF','PHILSM'))` y lanza el job `-EC-without` en Abaqus/Standard.
   - **Sale:** `odbECwithout` (el archivo `-EC-without.odb` guardado en `compFiles/` y abierto para lectura).
   - **Qué ocurre en detalle:** este análisis representa el estado de referencia intacto (estado 1 de Betti) bajo la carga nominal del modelo (`U2 = 0.01`). Sólo se ejecuta una vez por carpeta limpia.
   - **Paso a paso interno:**
     1. Importa el modelo desde texto: `mdb.ModelFromInputFile(name=modelName, inputFileName=inpFileTotal)` y toma su ensamblaje `a = mdb.models[modelName].rootAssembly`.
     2. Registra `FieldOutputRequest(name='EC0', createStepName=nameStep, variables=...)` para asegurar que Abaqus guarde desplazamientos (`U`), fuerzas nodales (`TF`, `NFORC`), reacciones (`RF`), variables de contacto (`CDISP`, `CSTRESS`, `CF`) y función de nivel XFEM (`PHILSM`).
     3. Crea el trabajo `mdb.Job(name=jobNameEC + '-without', model=modelName, explicitPrecision=DOUBLE, nodalOutputPrecision=FULL, ...)`, lo envía sin comprobación de consistencia (`submit(consistencyChecking=OFF)`) y espera a que termine (`waitForCompletion()`).
     4. Abre el resultado ya calculado con `odbECwithout = openOdb(outRoute + jobNameEC + '-without.odb')` (objeto ODB del estado sano).

3. **`1C.3` Extracción de tensiones (`extractStressesBetween2points`)**
   - **Entra:** `session` (sesión gráfica/visor de Abaqus), `odbECwithout` (`-EC-without.odb`) y las coordenadas de `CrackFFM` (`point1 = CrackFFM.tips_coordinates[0]` y `point2 = CrackFFM.tips_coordinates[1]`, p. ej. `(1.0, 0, 0)` y `(4.5, 0, 0)` para `L = 3.5`).
   - **Se define / calcula:** crea `Path-1` con `numItervals = 100`, genera un `ScratchOdb` con sistema de coordenadas local `CSYS-1` alineado con la grieta y consulta `XYDataFromPath(..., labelType=TRUE_DISTANCE)` para `S11`, `S22` y `S12`.
   - **Sale:** las tres series de tensión `[stt, snn, stn]` (arrays NumPy con las tensiones tangencial, normal y cortante a lo largo del camino).
   - **Qué ocurre en detalle:** aunque la placa intacta no cambia entre evaluaciones, hoy esta función se ejecuta en cada llamada a `objective(L)` volviendo a muestrear 100 puntos sobre el tramo `[0, L]`, y transforma la vista del visor a `CSYS-1`.
   - **Paso a paso interno (`extractStresses_crackpath` → `extractStressesBetween2points`):**
     1. Define `numItervals = 100` (número de puntos de muestreo) y genera las coordenadas equidistantes `auxX`, `auxY`, `auxZ` con `np.linspace(point1[k], point2[k], num=numItervals)`, empaquetándolas en `ListPointsPath` (tupla de 100 puntos 3D).
     2. Muestra `odbObject` (`odbECwithout`) en `Viewport: 1` y crea el camino `pth = session.paths['Path-1']` mediante `session.Path(name='Path-1', type=POINT_LIST, expression=ListPointsPath)`.
     3. Calcula el vector unitario tangente a la grieta `aux = (point2 - point1) / ||point2 - point1||`, su proyección 2D `t_vector = [aux[0], aux[1]]` y el vector normal perpendicular `n_vector = [-t_vector[1], t_vector[0]]`.
     4. Crea un `scratchOdb = session.ScratchOdb(odbObject)` y define un sistema de coordenadas cartesiano local `CSYS-1` (`DatumCsysByThreePoints` con eje 1 según `t_vector` y eje 2 según `n_vector`), aplicándolo al visor (`transformationType=USER_SPECIFIED`).
     5. Para cada componente (`S11` → tensión tangencial `stt`, `S22` → tensión normal `snn` y `S12` → tensión cortante `stn`), ejecuta `XYDataFromPath(name='XYData-1', path=pth, includeIntersections=False, shape=UNDEFORMED, labelType=TRUE_DISTANCE)`, guarda la columna de valores (`[:, 1]`) y borra `XYData-1` (capturando `VisError` si no hay intersección).

4. **`1C.4` Criterio tensional (`evaluate_stress_criterion`)**
   - **Entra:** `stt`, `snn`, `stn` (tensiones extraídas en `1C.3`) y `OriginalModel` (de donde lee `sigmac = 70.0` con `extract_sigmac()`).
   - **Se define / calcula:** calcula $t_{SC} = \sigma_c / \min(\sigma_{nn})$. Para `L = 3.5`, $t_{SC} \approx 3.9020$.
   - **Sale:** el factor tensional `crit_mult_SC` (multiplicador crítico del criterio de tensiones).
   - **Qué ocurre en detalle:** representa el factor mínimo por el que hay que multiplicar la carga para que la tensión normal alcance $\sigma_c$ en **todos** los puntos del segmento. Como `snn` decrece al alejarse del taladro, el mínimo está en la punta de la grieta. *(Nota: hoy comprueba `max(snn) > 0` antes de dividir por `min(snn)`, lo que falla si el camino entra en compresión; F0-T1 lo corrige exigiendo `min(snn) > 0`.)*
   - **Paso a paso interno:**
     1. Obtiene `sigmac = ModelObject.extract_sigmac()` (resistencia crítica a tracción).
     2. Comprueba `if np.amax(snn) > 0:` (si el máximo de la tensión normal es positivo): en caso afirmativo calcula `crit_mult_SC = sigmac / np.amin(snn)` (dividiendo por el mínimo de `snn`); en caso contrario devuelve `crit_mult_SC = float('inf')`.

5. **`1C.5` Nodos de contorno y estado sano `(U1, F1)`**
   - **Entra:** `inpFileTotal` (para reimportar el `.inp` en `mdb`) y `odbECwithout` (`-EC-without.odb`, último *frame* del paso `Loading`).
   - **Se define / calcula:** `extractNodesForce`, `extractNodesDesp` y `union` recopilan las etiquetas de nodos con cargas o desplazamientos impuestos (en el Ejemplo 2, desplazamientos en `Set-1`, `Set-2`, `Set-3`); `extractDespForcefromNodes` extrae `U` y `RF` con `dataDouble` (y `NFORC1`/`NFORC2` si hay fuerzas aplicadas).
   - **Sale:** `listaNodesForce` (nodos con carga aplicada), `listaNodesDesp` (nodos con desplazamiento prescrito), `lista_nodes_BCs` (unión sin duplicados de ambos) y los cuatro arrays NumPy `[Ux1_BC, Uy1_BC, Fx1_BC, Fy1_BC]` (desplazamientos y fuerzas en esos nodos para el estado 1 sano).
   - **Qué ocurre en detalle:** identificar nodos sólo por su etiqueta numérica funciona en modelos de una sola instancia como este ejemplo, pero mezclaría nodos en ensamblajes con varias piezas (motivo de la tarea F0-T4).
   - **Paso a paso interno:**
     1. Reimporta el `.inp` limpio con `mdb.ModelFromInputFile(name=modelName, inputFileName=inpFileTotal)` para leer sus condiciones de contorno.
     2. `extractNodesForce(mdb.models[modelName])` recorre `modelObject.loads.keys()`, localiza la región (`surfaces` o `sets`) en `rootAssembly` y acumula las etiquetas `n.label` en `listaNodesForce`.
     3. `extractNodesDesp(mdb.models[modelName])` recorre `modelObject.boundaryConditions.keys()`, localiza su región en `rootAssembly` y acumula las etiquetas en `listaNodesDesp`.
     4. `lista_nodes_BCs = union(listaNodesForce[:], listaNodesDesp[:])` combina ambas listas sin repetir etiquetas.
     5. Toma `resultsObjectwithout = odbECwithout.steps[nameStep].frames[-1]` (último instante guardado del paso `Loading`) y llama a `extractDespForcefromNodes(...)`: reserva ceros en `Ux_BC`, `Uy_BC`, `Fx_BC`, `Fy_BC` de tamaño `len(lista_nodes_BCs)`, recorre `U.values` y `RF.values` usando `n.dataDouble[0]` / `n.dataDouble[1]` (doble precisión), y recorre `NFORC1.values` / `NFORC2.values` restando `n.data` en los nodos de `listaNodesForce`.

6. **`1C.6` Inyección de grieta XFEM (`generate_crack`)**
   - **Entra:** el modelo `mdb.models[modelName]`, `CrackFFM` (`tips_coordinates`) y los umbrales artificiales `maxsigma` (tensión máxima de iniciación XFEM) y `maxd` (desplazamiento máximo de evolución XFEM) leídos de `OriginalModel`.
   - **Se define / calcula:** añade `MaxpsDamageInitiation(maxsigma)` y `DamageEvolution(maxd)` a todos los materiales; `generate_crack` crea la pieza alámbrica `Crack`, la instancia `Crack-Instance`, `XFEMCrack` (`Crack-1`) y `XFEMCrackGrowth` (`Int-1`).
   - **Sale:** el modelo `mdb` listo con la grieta XFEM candidata de longitud `L`.
   - **Qué ocurre en detalle:** Abaqus exige propiedades de daño para definir una grieta XFEM, pero `maxsigma` y `maxd` son tan altos que ningún elemento alcanza el umbral de rotura cohesiva: la grieta queda completamente abierta y libre de tracciones desde el inicio.
     - *¿Qué es XFEM frente al FEM clásico?* Si imaginamos la malla como una hoja de papel cuadriculado, en el FEM clásico una grieta sólo puede ir por los bordes de los cuadraditos y cada longitud $L$ exigiría remallar toda la placa. Con XFEM, Abaqus añade grados de libertad matemáticos a los elementos atravesados por la línea `Crack-Instance`, permitiendo partir un elemento en dos mitades independientes **sin tocar la malla**.
     - *¿Por qué no dejar sólo la geometría o usar $\sigma_c$ y $G_{c1}$ reales?* Abaqus exige definir iniciación y evolución de daño (`MaxpsDamageInitiation` / `DamageEvolution`) en los materiales del dominio enriquecido para admitir `XFEMCrackGrowth`; sin ellas rechaza el modelo. Pero si se pusieran los valores reales ($\sigma_c = 70\text{ MPa}$, $G_{c1} = 0.4\text{ N/mm}$), Abaqus propagaría la grieta por su cuenta al superar $\sigma_c$ y crearía daño cohesivo no lineal en la punta, rompiendo la longitud $L$ fija, el escalado proporcional de cargas y la validez del teorema de Betti.
     - *¿Qué consiguen `maxsigma` y `maxd`?* Al fijar `maxsigma = 5000e10 * sigmac` ($\approx 3.5\times 10^{15}\text{ MPa}$) y `maxd = 1.0e10 * Gc1 / sigmac` ($\approx 5.71\times 10^{7}\text{ mm}$), se satisface el requisito formal de Abaqus desactivando por completo el daño físico: el sólido permanece **100 % elástico lineal**, la grieta actúa sólo como un corte geométrico abierto sin fricción y toda la física real de la fractura se evalúa fuera en Python.
   - **Paso a paso interno:**
     1. Lee `maxsigma = OriginalModel.extract_maxsigma()` y `maxd = OriginalModel.extract_maxd()`.
     2. Recorre todos los materiales en `mdb.models[modelName].materials.keys()` e inyecta `MaxpsDamageInitiation(table=((maxsigma, ), ))` y `maxpsDamageInitiation.DamageEvolution(type=DISPLACEMENT, table=((maxd, ), ))`.
     3. Llama a `generate_crack(CrackFFM, mdb.models[modelName], session, regionToolset)`:
        - Calcula `approx_size` (distancia euclídea entre `point1` y `point2`), abre un boceto `ConstrainedSketch(name='__profile__', sheetSize=approx_size)`, dibuja la recta `s.Line(point1=point1[0:2], point2=point2[0:2])` y crea la pieza plana alámbrica `p = modelObject.Part(name='Crack', ...)` con `p.BaseWire(sketch=s)`.
        - Guarda las instancias previas en `listInstances` e instancia la grieta en el ensamblaje como `'Crack-Instance'`.
        - Recorre `listInstances` acumulando elementos en `elements1`, pero construye `crackDomain = regionToolset.Region(elements=e1)` *(bug conocido en multi-instancia porque usa sólo el último `e1` en vez de `elements1`; se corrige en F0-T4)* y define `crackLocation = regionToolset.Region(edges=edges1)` sobre `'Crack-Instance'`.
        - Crea `XFEMCrack(name='Crack-1', crackDomain=crackDomain, crackLocation=crackLocation)` y la interacción `XFEMCrackGrowth(name='Int-1', createStepName='Initial', crackName='Crack-1')`.

7. **`1C.7` Simulación con grieta (`-EC-with`)**
   - **Entra:** el modelo `mdb.models[modelName]` con la grieta XFEM insertada y la carpeta `outRoute` (`compFiles/`).
   - **Se define / calcula:** añade la petición `EC0`, llama a `remove_files(outRoute, 'with.')` para borrar los archivos de la evaluación anterior y lanza el job `-EC-with` en Abaqus/Standard.
   - **Sale:** `odbECwith` (el archivo `-EC-with.odb` guardado en `compFiles/` y abierto para lectura).
   - **Qué ocurre en detalle:** este análisis representa el estado 2 de Betti (con la grieta candidata). Como siempre usa el mismo nombre `-EC-with` y borra por subcadena `'with.'`, sólo puede ejecutarse una evaluación cada vez y habría colisión si existiera otro ODB con grieta consolidada.
   - **Paso a paso interno:**
     1. Añade `FieldOutputRequest(name='EC0', createStepName=nameStep, variables=('U','TF','NFORC','RF','CDISP','CSTRESS','CF','PHILSM'))` al modelo con grieta.
     2. Llama a `remove_files(outRoute, 'with.')` para eliminar cualquier archivo previo en `outRoute` cuyo nombre contenga `'with.'`.
     3. Crea `mdb.Job(name=jobNameEC + '-with', model=modelName, explicitPrecision=SINGLE, nodalOutputPrecision=FULL, ...)`, envía `submit(consistencyChecking=OFF)` y espera con `waitForCompletion()`.
     4. Abre el resultado con `odbECwith = openOdb(outRoute + jobNameEC + '-with.odb')`.

8. **`1C.8` Trabajo de Betti (`evaluate_RE`) y energía disipada (`evaluate_DE`)**
   - **Entra:** `odbECwith` (`-EC-with.odb`), `listaNodesDesp`, `listaNodesForce`, `lista_nodes_BCs`, `[Ux1_BC, Uy1_BC, Fx1_BC, Fy1_BC]`, `CrackFFM` y `OriginalModel` (`Gc1 = 0.4`).
   - **Se define / calcula:** `extractDespForcefromNodes` lee `(U2, F2)`; `evaluate_RE` aplica Betti $RE = \frac{1}{2}\sum (u_x^{(2)} F_x^{(1)} + u_y^{(2)} F_y^{(1)} - u_x^{(1)} F_x^{(2)} - u_y^{(1)} F_y^{(2)})$ ($\approx 0.1305$ en `L = 3.5`); `evaluate_DE` traza `Path-1` en `-EC-with.odb`, lee `S11` con `TRUE_DISTANCE` para medir la longitud dentro del material y calcula $DE = G_{c1} \cdot l$ ($0.4 \times 3.5 = 1.40$).
   - **Sale:** los escalares `RE` (energía potencial elástica liberada bajo carga nominal) y `DE` (energía superficial disipada necesaria para crear la grieta).
   - **Qué ocurre en detalle:** Betti aprovecha que el problema es elástico lineal: en los apoyos fijos $u^{(1)} = u^{(2)} = 0$ no aportan trabajo, y en el borde cargado `Set-3` donde $u^{(1)} = u^{(2)} = 0.01$, la diferencia de fuerzas de reacción $(F^{(1)} - F^{(2)})$ mide directamente la energía elástica liberada al abrir la grieta.
   - **Paso a paso interno:**
     1. Lee `resultsObjectwith = odbECwith.steps[nameStep].frames[-1]` y llama a `extractDespForcefromNodes(...)` para obtener `[Ux2_BC, Uy2_BC, Fx2_BC, Fy2_BC]` (desplazamientos y fuerzas nodales de contorno en el estado 2 agrietado).
     2. `evaluate_RE` calcula `RE = 0.5 * np.sum(Ux2_BC*Fx1_BC + Uy2_BC*Fy1_BC - Ux1_BC*Fx2_BC - Uy1_BC*Fy2_BC)`.
     3. `evaluate_DE` construye `ListPointsPath` con `numItervals = 100` puntos entre `point1` y `point2`, abre `odbECwith` en `Viewport: 1`, crea `Path-1` y consulta `dataS11 = session.XYDataFromPath(..., shape=UNDEFORMED, labelType=TRUE_DISTANCE)` sobre `S11`.
     4. Calcula la longitud efectiva dentro del sólido como `cracklength = np.array(dataS11.data)[-1, 0] - np.array(dataS11.data)[0, 0]` (si `XYDataFromPath` lanza `VisError`, asigna `cracklength = float('inf')`), borra `XYData-1`, lee `Gc = OriginalModel.extract_Gc()` y devuelve `DE = Gc * cracklength`.

9. **`1C.9` Criterio energético (`t_EC`)**
   - **Entra:** `RE` (energía liberada bajo carga unidad) y `DE` (energía disipada).
   - **Se define / calcula:** si `RE == 0` devuelve `np.inf`; en caso contrario calcula $t_{EC} = \sqrt{|DE / RE|}$ (para `L = 3.5`, $\sqrt{1.40 / 0.1305} \approx 3.2754$).
   - **Sale:** el factor energético `crit_mult_EC` (multiplicador crítico del criterio energético).
   - **Qué ocurre en detalle:** por linealidad, si las cargas se multiplican por $t$, la energía liberada escala como $t^2 \cdot RE$. Igualar $t^2 \cdot RE = DE$ da el factor de carga mínimo necesario para pagar el coste energético de crear la grieta. *(Nota: tomar el valor absoluto `|DE/RE|` ocultaría un `RE` negativo anómalo, algo que corrige la arquitectura objetivo.)*
   - **Paso a paso interno:**
     1. Comprueba `if RE == 0:`: si es cero, asigna `crit_mult_EC = np.inf`.
     2. En caso contrario calcula `crit_mult_EC = math.sqrt(math.fabs(DE / RE))`.

10. **`1C.10` Acoplamiento y retorno**
    - **Entra:** `crit_mult_SC` (factor tensional $t_{SC}$), `crit_mult_EC` (factor energético $t_{EC}$) y los manejadores abiertos `odbECwith`, `odbECwithout` y `mdb`.
    - **Se define / calcula:** calcula `crit_mult_CC = max(crit_mult_SC, crit_mult_EC)` ($3.9020$ en `L = 3.5`), cierra `odbECwith`, `odbECwithout` y `mdb`.
    - **Sale:** la lista `[crit_mult_CC, crit_mult_SC, crit_mult_EC]` (factores acoplado, tensional y energético) hacia `objective(L)` (o hacia `example1.py`).
    - **Qué ocurre en detalle:** el criterio acoplado exige que ambos criterios se cumplan simultáneamente, por lo que manda el mayor de los dos factores. Cerrar los ODB y `mdb` evita dejar archivos `.lck` bloqueando futuros trabajos.
    - **Paso a paso interno:**
      1. Calcula `crit_mult_CC = max(crit_mult_SC, crit_mult_EC)` (factor crítico del Criterio Acoplado).
      2. Cierra las bases de datos en orden: `odbECwith.close()`, `odbECwithout.close()` y `mdb.close()`.
      3. Ejecuta `return [crit_mult_CC, crit_mult_SC, crit_mult_EC]`.

#### Diagrama (Subesquema 1C)

```mermaid
flowchart TD
    subgraph S1["Etapa 1 · Criterio tensional"]
        A1["1C.1 Caché -EC-without"]
        A2["1C.2 Job -EC-without"]
        A3["1C.3 extractStressesBetween2points"]
        A4["1C.4 evaluate_stress_criterion"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph S2["Etapa 2 · Criterio energético"]
        B1["1C.5 Nodos BC y (U1, F1)"]
        B2["1C.6 generate_crack (XFEM)"]
        B3["1C.7 Job -EC-with"]
        B4["1C.8 evaluate_RE y evaluate_DE"]
        B5["1C.9 Factor t_EC"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    S1 --> S2
    S2 --> C1["1C.10 t_CC = max y cierre"]
```

---

### Subesquema 1D [ACTUAL] — Interior de `src/modVisualization.py` (`CrackResults`)

#### Paso a paso bloque a bloque (Subesquema 1D · 8 bloques)

1. **`1D.1` Recepción en `save_if_best(t_CC)`**
   - **Entra:** `factor` (factor acoplado `t_CC` recién devuelto por `Compute_crit_factor_FFM`) y `self.source` (ruta al archivo `-EC-with.odb` que acaba de generar el solver en `compFiles/`).
   - **Se define / calcula:** prepara la comparación frente a `self.best_factor` (menor factor registrado hasta el momento; `None` antes de la primera evaluación).
   - **Sale:** pasa a la decisión `1D.2`.
   - **Qué ocurre en detalle:** se ejecuta dentro de `objective(L)` al final de cada una de las 15 evaluaciones (y una sola vez en el Ejemplo 1), justo antes de que `modOptimization.py` pida la siguiente longitud y sobrescriba el archivo `-EC-with.odb`.
   - **Paso a paso interno:**
     1. Al instanciar `CrackResults(model)` al principio del ejemplo, ya quedaron preparadas las variables `self.source` (ruta origen `compFiles/<modelo>-EC-with.odb`), `self.directory` (carpeta `compFiles/visualization/`), `self.odb_path` (ruta destino `compFiles/visualization/crack.odb`), `self.step` (nombre del paso de carga, `'Loading'`), `self.best_factor = None` y `self.snapshot_ready = False` (bandera que indica si ya hay una copia válida lista para visualizar).
     2. Al entrar en `save_if_best(self, factor)`, el método recibe `factor` ($t_{CC}$) y consulta `self.best_factor`.

2. **`1D.2` Decisión de mejora estricta**
   - **Entra:** `factor` ($t_{CC}$ de la evaluación actual) y `self.best_factor` (mejor factor guardado hasta ese instante).
   - **Se define / calcula:** evalúa si `self.best_factor is None` (primera evaluación) o `factor < self.best_factor` (mejora estricta).
   - **Sale:** bifurca hacia `1D.3` («no») o `1D.4` («sí»).
   - **Qué ocurre en detalle:** usa comparación estricta (`<`) para coincidir exactamente con la regla de `bayesian_optimization`, de modo que ante un empate se conserva la primera longitud evaluada que alcanzó ese factor.
   - **Paso a paso interno:**
     1. Ejecuta `if self.best_factor is not None and not factor < self.best_factor:` (`not factor < self.best_factor` cubre tanto empates/empeoramientos como `NaN`).
     2. Si se cumple esa condición, salta a `1D.3`; si no se cumple (es el primer valor o mejora estrictamente), entra en `1D.4`.

3. **`1D.3` Conservación de la copia previa**
   - **Entra:** la decisión negativa de `1D.2`.
   - **Se define / calcula:** retorna sin modificar ningún archivo.
   - **Sale:** `compFiles/visualization/crack.odb` intacto.
   - **Qué ocurre en detalle:** evita copias innecesarias en disco cuando el optimizador explora longitudes peores que el mínimo conocido.
   - **Paso a paso interno:**
     1. Ejecuta `return` inmediatamente sin tocar `self.best_factor`, `self.snapshot_ready` ni los archivos de `compFiles/visualization/`.

4. **`1D.4` Copia segura de `crack.odb`**
   - **Entra:** `self.source` (`-EC-with.odb`) y `factor` ($t_{CC}$).
   - **Se define / calcula:** actualiza `self.best_factor = factor`, copia el ODB a `crack.odb.tmp`, cierra cualquier sesión previa sobre ese archivo y lo renombra a `visualization/crack.odb` marcando `snapshot_ready = True`.
   - **Sale:** el archivo `compFiles/visualization/crack.odb` actualizado.
   - **Qué ocurre en detalle:** copiar a través de `.tmp` protege contra copias a medias si ocurriera un fallo durante la escritura, dejando siempre un ODB íntegro para el posproceso.
   - **Paso a paso interno:**
     1. Actualiza `self.best_factor = factor`, reinicia `self.snapshot_ready = False` y define `pending_path = self.odb_path + '.tmp'` (ruta temporal de copia).
     2. Si `self.directory` no existe, la crea con `os.makedirs(self.directory)`, y copia `shutil.copyfile(self.source, pending_path)`.
     3. Si `self.odb_path` seguía abierto en `session.odbs`, lo cierra; si ya existía en disco, lo borra (`os.remove(self.odb_path)`) y renombra `os.rename(pending_path, self.odb_path)`.
     4. Marca `self.snapshot_ready = True`. En `except` avisa por consola si falló, y en `finally` borra `pending_path` si quedó residual.

5. **`1D.5` Construcción de la curva XY (`_show_optimization`)**
   - **Entra:** `lengths` (`x_train`, lista de longitudes evaluadas) y `factors` (`y_train`, lista de factores $t_{CC}$ correspondientes) al terminar `bayesian_optimization`, junto con `viewport = session.viewports['Viewport: 1']` (visor activo de Abaqus).
   - **Se define / calcula:** descarta valores no finitos (`inf`/`nan`), localiza el mínimo `min(finite_points)` y crea el gráfico `FFM crack-length optimization` con dos curvas (círculos azules y rombo rojo).
   - **Sale:** el objeto `plot` (`XYPlot`) cargado en `Viewport: 1`.
   - **Qué ocurre en detalle:** ordena los pares por longitud para construir la curva en la sesión de Abaqus/CAE; si se ejecuta con interfaz gráfica, el gráfico permanece disponible en el árbol de la sesión para inspección manual. *(En el Ejemplo 1, `lengths=None`, por lo que `show()` salta directamente a `1D.7`.)*
   - **Paso a paso interno:**
     1. Convierte los datos en `points = [(float(length), float(factor)) for length, factor in zip(lengths, factors)]` y filtra `finite_points` descartando `math.isinf(factor)` y `math.isnan(factor)`.
     2. Si `finite_points` queda vacío, retorna sin dibujar; si no, calcula `best = min(finite_points, key=lambda point: point[1])` (par `(longitud, factor)` con menor $t_{CC}$ finito).
     3. Obtiene o crea `plot = session.xyPlots['FFM crack-length optimization']` y toma su gráfico `chart = next(iter(plot.charts.values()))`.
     4. Llama al auxiliar `_point_curve(...)` para crear `observations` (curva de puntos ordenados por longitud en azul con `FILLED_CIRCLE` de tamaño `4.0`) y `minimum` (el punto `best` en rojo con `FILLED_DIAMOND` de tamaño `6.0`), y los asigna a `chart.setValues(curvesToPlot=(observations, minimum))`.
     5. Etiqueta `axes1[0]` (`'Candidate crack length (model units)'`) y `axes2[0]` (`'Coupled critical factor'`) y muestra `plot` en `viewport`.

6. **`1D.6` Exportación de `length-optimization.png`**
   - **Entra:** el objeto `plot` (`XYPlot`) mostrado en `viewport` (`Viewport: 1`) y el nombre `'length-optimization.png'`.
   - **Se define / calcula:** llama a `_export` desactivando temporalmente las decoraciones y el fondo del visor.
   - **Sale:** el archivo `compFiles/visualization/length-optimization.png`.
   - **Qué ocurre en detalle:** restaura siempre las opciones previas del visor en un bloque `try/finally` para no alterar las preferencias del usuario en Abaqus/CAE.
   - **Paso a paso interno:**
     1. Construye `path = os.path.join(self.directory, filename)` (ruta final del PNG) y toma `options = session.printOptions`.
     2. Guarda el estado previo `previous = (options.vpDecorations, options.vpBackground)` y desactiva temporalmente decoraciones y fondo (`vpDecorations=OFF, vpBackground=OFF`).
     3. Exporta con `session.printToFile(fileName=path, format=PNG, canvasObjects=(viewport,))` y restaura `previous` en `finally`.

7. **`1D.7` Apertura de `crack.odb` (`_show_crack`)**
   - **Entra:** `self.odb_path` (`compFiles/visualization/crack.odb`, si `self.snapshot_ready` es `True`) y `self.step` (`'Loading'`).
   - **Se define / calcula:** abre el ODB con `readOnly=True`, selecciona el último *frame* del paso `Loading` y activa el contorno de la componente `S22`.
   - **Sale:** el mapa de tensiones `S22` cargado en `Viewport: 1`.
   - **Qué ocurre en detalle:** abre la copia en modo sólo lectura para no bloquear archivos con `.lck`. `S22` corresponde a la tensión normal vertical (global Y), perpendicular a la grieta horizontal del ejemplo.
   - **Paso a paso interno:**
     1. Abre `odb = session.openOdb(name=self.odb_path, readOnly=True)` e inicializa `keep_open = False` (bandera para saber si dejar el ODB abierto al final).
     2. Muestra `odb` en `viewport`, toma `display = viewport.odbDisplay` y `step = odb.steps[self.step]`, y selecciona el último *frame* (`frame = len(step.frames) - 1`).
     3. Configura `renderStyle=SHADED`, `visibleEdges=NONE`, selecciona el campo `S` en `INTEGRATION_POINT` con componente `'S22'`, activa `plotState=(CONTOURS_ON_UNDEF,)` (contorno sobre malla sin deformar), enciende leyenda/estado y ajusta el encuadre (`viewport.view.fitView()`).

8. **`1D.8` Exportación de los mapas de grieta**
   - **Entra:** la vista de `crack.odb` cargada en `Viewport: 1`.
   - **Se define / calcula:** exporta la vista sin deformar (`CONTOURS_ON_UNDEF`), cambia a vista deformada con `uniformScaleFactor = 150.0` (`CONTOURS_ON_DEF`) y vuelve a exportar (cerrando el ODB si corre sin GUI).
   - **Sale:** los archivos `crack-s22.png` y `crack-opening-s22.png`.
   - **Qué ocurre en detalle:** bajo el desplazamiento nominal de `0.01`, la apertura de la grieta sería casi imperceptible a escala real; el factor de escala `150.0` sólo amplifica visualmente la deformada para comprobar que la grieta XFEM se ha abierto correctamente.
   - **Paso a paso interno:**
     1. Llama a `self._export(viewport, 'crack-s22.png')` sobre la malla sin deformar.
     2. Cambia las opciones a `deformationScaling=UNIFORM, uniformScaleFactor=150.0` (amplificación visual uniforme ×150) y `plotState=(CONTOURS_ON_DEF,)` (contorno sobre deformada).
     3. Llama a `self._export(viewport, 'crack-opening-s22.png')`.
     4. Comprueba `keep_open = session.attachedToGui` (es `True` en CAE gráfico y `False` en `noGUI`) y en `finally`, si `not keep_open`, ejecuta `odb.close()`.

#### Diagrama (Subesquema 1D)

```mermaid
flowchart TD
    subgraph R1["save_if_best"]
        V1["1D.1 Recepción t_CC"] --> V2{"1D.2 ¿Mejora estricta?"}
        V2 -->|"no"| V3["1D.3 Conservar copia"]
        V2 -->|"sí"| V4["1D.4 Copiar a crack.odb"]
    end

    subgraph R2["show"]
        W1["1D.5 _show_optimization"] --> W2["1D.6 length-optimization.png"]
        W3["1D.7 _show_crack (S22)"] --> W4["1D.8 crack-s22 y opening"]
        W2 --> W3
    end
```

---

## 1.2 [OBJETIVO] Arquitectura objetivo — Ampliación del TFM (Fases 1 a 4)

> [!IMPORTANT]
> **Qué describe este apartado.** Aquí se documenta **la arquitectura propuesta para el TFM** (aún no integrada en `main`). Mantiene las capas actuales y **no reescribe el núcleo ni la optimización bayesiana actual**: añade módulos independientes para que cada fase del TFM se active mediante banderas de configuración.

**Leyenda de estado respecto a la arquitectura original (`1.1 [ACTUAL]`):**

| Marca en texto | Color en diagramas | Significado |
| :--- | :--- | :--- |
| 🟢 **`[NUEVO]`** | Verde | Módulo, clase o bloque que **no existe** en la arquitectura original y se crea desde cero. |
| 🟠 **`[AMPLIADO]`** | Ámbar | Módulo o bloque **ya existente** que se extiende, generaliza o corrige. Dentro de estos bloques se marcan además con **🟢 *(nuevo)*** los pasos, banderas o comportamientos concretos que se añaden. |
| ⚪ **`[SIN CAMBIOS]`** | Gris neutro | Pieza o comprobación que **se mantiene prácticamente igual** que en el código actual. |

### Esquema general [OBJETIVO]

#### Casos de uso (Fases 1 a 4, combinables entre sí)

El flujo general es único (**optimización mejorada + múltiples grietas + geometría generalizada**) y admite **dos orígenes posibles para la forma de las grietas**: definir las grietas manualmente en el modelo o extraer su trayectoria desde *phase field*. Además, **las fases son acumulables y combinables** mediante las banderas de `FFMConfig`:

- **Caso A (Fase 1 · optimización 1D con `'crossing'`):** placa con taladro ($L \in [0.1, 5.0]$) cambiando `FFMConfig(OPTIMIZER='crossing')`. Entra con grieta horizontal definida manualmente, no usa crecimiento ni *phase field*, y reduce las ~15 evaluaciones a ~8 análisis con grieta en el modelo semianalítico.
- **Caso B (Fase 2 · geometrías generales, múltiples grietas y criterios intercambiables):** entalla, cuerpo genérico o múltiples grietas con ángulo $\theta$ o inicio $s$ desconocidos, usando `STRESS_CRITERION='average'` y `OPTIMIZER='nested'`. Activa `modCrackGeometry.py` y `modCriteria.py`.
- **Caso C (Fase 3 · crecimiento incremental):** a partir de una grieta iniciada (p. ej. $l_c \approx 2.03$, $t_c \approx 3.74$), `modGrowth.py` consolida cada avance y reutiliza el mismo núcleo FFM para buscar el siguiente $\Delta a$ hasta parada o límite de ligamento.
- **Caso D (Fase 4 · forma con *phase field*):** pieza asimétrica o bajo carga mixta donde `modPhaseField.py` actúa únicamente como **entrada de forma**, extrayendo la trayectoria $\Gamma(s)$ desde un campo de daño $d$ externo/UMAT (o tensiones principales) y entregándola como familia de prefijos para evaluar el salto con FFM.
- **Caso E (Flujo completo · Fases 1 + 2 + 3 + 4):** cuerpo de geometría genérica y múltiples grietas donde `modPhaseField.py` define las trayectorias $\Gamma(s)$, `modCrackGeometry.py` + `modOptimization.py` + `FFMcracking.py` + `modCriteria.py` calculan la iniciación acoplada con optimización mejorada y `modGrowth.py` simula la propagación incremental posterior recorriendo todo el esquema.

#### Paso a paso bloque a bloque (Objetivo · bloques 1 a 10)

1. **`1. samples/exampleN.py` · 🟠 `[AMPLIADO]` (detalle en Subesquema 2A)**
   - **Entra:** el `.inp`, propiedades ($\sigma_c$, $G_{c1}$, $\tau_c$, $G_{c2}$), límites del diseño (p. ej. `(0.1, 5.0)` en 1D o `[(θ_min, θ_max), (L_min, L_max)]` en 2D) y las banderas que el usuario quiera sobrescribir (p. ej. `OPTIMIZER='crossing'`).
   - **Se define / calcula:** construye los objetos de modelo/material y pasa las sobrescrituras a `FFMConfig(...)`.
   - **Sale:** la configuración solicitada y el problema hacia `modConfig.py` (y, tras resolver, los resultados hacia `modVisualization.py`).
   - **Qué ocurre en detalle:** el usuario ya no necesita cambiar llamadas a funciones ni reescribir código para probar otra estrategia o criterio (en el Subesquema 2A se detalla la plantilla mínima común para grieta fija, optimización 1D y Fases 2–4): basta modificar una línea en la cabecera del ejemplo (o en `src/modConfig.py` si quiere cambiar el comportamiento por defecto).

2. **`2. src/modConfig.py` · 🟢 `[NUEVO]` (detalle en Subesquema 2B)**
   - **Entra:** las banderas por defecto del módulo y las sobrescrituras de `exampleN.py`.
   - **Se define / calcula:** `FFMConfig` valida tipos, literales y rangos (`_CHOICES`, `_NUMBERS`, `_BOOLEANS`), rechazando cualquier error antes de lanzar Abaqus, y congela una instantánea de solo lectura.
   - **Sale:** el objeto inmutable `FFMConfig` hacia la definición de forma de grieta (`3a` / `3b`) y hacia `modOptimization.py` (`4`).
   - **Qué ocurre en detalle:** usar una instantánea inmutable en lugar de variables globales evita una trampa de Abaqus/CAE: como el intérprete Python vive durante toda la sesión gráfica, modificar una variable global en un script afectaría silenciosamente al siguiente script que se lanzara en la misma sesión.

3. **Entrada de forma de grieta (`3a` modelo con grietas definidas o `3b` *phase field*)** *(nota: `3a` se detalla en `Subesquema 2D` y `3b` se deja al final en `Subesquema 2I` como complemento opcional diferido para no interrumpir la lectura del núcleo `2A`–`2H`)*
   - **`3a.` Grietas definidas en el modelo (`FFM_Crack` / `CrackFamily`) · 🟠 `[AMPLIADO]` (detalle en Subesquema 2D):**
     - **Entra:** coordenadas fijas, rayos desde concentradores, pares simétricos o múltiples tramos definidos por el usuario en `exampleN.py` y `FFMConfig`.
     - **Se define / calcula:** define explícitamente la geometría parametrizada de una o varias grietas sin cálculo previo de daño.
     - **Sale:** la familia de grietas parametrizada lista para `modOptimization.py` / `modCrackGeometry.py`.
     - **Qué ocurre en detalle:** es la entrada habitual en los Casos A, B y C cuando se conoce la familia geométrica candidata (horizontal, inclinada, simétrica o multigrado).
   - **`3b. src/modPhaseField.py` · 🟢 `[NUEVO]` (complemento opcional al final · detalle en Subesquema 2I):**
     - **Entra:** `FFMConfig` (`PATH_GENERATOR`, `PATH_DAMAGE_THRESHOLD`, `PATH_MIN_LENGTH`, `PATH_SIMPLIFY_TOLERANCE`) y, si aplica, el campo de daño $d(x, y)$ calculado fuera de `src/` (o las tensiones del modelo intacto si usa `'principal_stress'`).
     - **Se define / calcula:** localiza y adelgaza la cresta de daño, la simplifica una sola vez con Ramer–Douglas–Peucker y la parametriza por longitud de arco $s$.
     - **Sale:** la polilínea (o varias ramas) $\Gamma(s)$ convertida en familia de prefijos hacia `modOptimization.py` / `modCrackGeometry.py`.
     - **Qué ocurre en detalle:** este módulo sólo utiliza `numpy` y **únicamente aporta la forma de las grietas** (que *phase field* obtiene sin suposiciones previas en geometrías asimétricas o múltiples grietas), dejando toda la predicción de carga y salto al criterio acoplado de FFMcracking.

4. **`4. src/modOptimization.py` · 🟠 `[AMPLIADO]` (detalle en Subesquema 2C)**
   - **Entra:** el objetivo, los límites, `FFMConfig`, el `stress_profile` (si aplica) y las rutas `trace_path` / `on_best`.
   - **Se define / calcula:** `minimize_cc` envuelve el objetivo en `CachedObjective` (caché, presupuesto `MAX_EVALUATIONS`, traza atómica) y despacha a la estrategia (`'crossing'` determinista principal, `'bayesian'` intacta como respaldo, o `'nested'` en 2D en Fase 2), ejecutando `OPTIMIZER_FALLBACK` solo si se solicita.
   - **Sale:** vectores candidatos `x` hacia el bloque de evaluación y, al concluir, `OptimizationResult` y `ffm-trace.json` hacia `modGrowth.py` (si está activo) y las salidas.
   - **Qué ocurre en detalle:** desacopla la estrategia de búsqueda de los detalles de Abaqus. Si en el Caso A la estrategia `'crossing'` encuentra un cruce limpio en ~8 análisis, ahorra casi la mitad de simulaciones respecto a las 15 actuales, siendo además determinista y con cota de error.

5. **`5. src/modCrackGeometry.py` · 🟢 `[NUEVO]` (detalle en Subesquema 2D)**
   - **Entra:** el vector de parámetros `x` propuesto por el optimizador (p. ej. `L`, `(θ, L)`, `(s, θ, L)` o arco $s$ sobre $\Gamma(s)$).
   - **Se define / calcula:** `CrackFamily` traduce `x` a segmentos concretos (simples, inclinados, múltiples o curvos) y devuelve sus límites e intervalos dependientes cuando `'nested'` lo requiere.
   - **Sale:** un objeto `FFM_Crack` (con listas `consolidated` y `candidates`) hacia `src/FFMcracking.py`.
   - **Qué ocurre en detalle:** gracias a esta capa, el optimizador no necesita saber geometría: para él todo es un vector numérico `x`, mientras `CrackFamily` se encarga de construir un rayo desde un punto, un par simétrico, múltiples grietas o un prefijo de polilínea curva.

6. **`6. src/FFMcracking.py` · 🟠 `[AMPLIADO]` (detalle en Subesquema 2E)**
   - **Entra:** `FFM_Crack`, `FFM_InputModel`, `config`, y opcionalmente `stress_profile` y `details`.
   - **Se define / calcula:** `ensure_uncracked_job` y `stress_profile` preparan una sola fuente de $t_{SC}$; `Compute_crit_factor_FFM` gestiona jobs separados por papel, restaura `os.chdir`, verifica la terminación, extrae tensiones globales rotándolas con `numpy` a cada tramo y calcula `RE` con signo (`NegativeEnergyError` si es claramente negativa) y `DE` sobre `candidates`.
   - **Sale:** los trabajos hacia Abaqus y las tensiones locales + `RE` + `DE` hacia `src/modCriteria.py`.
   - **Qué ocurre en detalle:** corrige los puntos ciegos del código original (nodos por `(instancia, etiqueta)` en F0-T4, lectura en doble precisión de `NFORC`, validación SHA-256 del `.inp`, cierre garantizado con `try/finally` y separación de nombres de job para no borrar referencias consolidadas en Fase 3).

7. **`7. Abaqus/CAE y Abaqus/Standard` · ⚪ `[SIN CAMBIOS]`**
   - **Entra:** los modelos generados por `FFMcracking.py` con nombres separados por papel (sano, referencia consolidada y candidata).
   - **Se define / calcula:** resuelve el problema elástico lineal (mientras que un eventual cálculo de *phase field* corre fuera de `src/`).
   - **Sale:** los `.odb` y `.sta` verificados hacia `FFMcracking.py` y `modCriteria.py` (y, vía `on_best`, la copia ganadora hacia `modVisualization.py`).
   - **Qué ocurre en detalle:** al exigir la comprobación explícita del estado del job y del archivo `.sta` antes de leer el ODB, se evita que un análisis interrumpido o fallido produzca factores erróneos sin aviso.

8. **`8. src/modCriteria.py` · 🟢 `[NUEVO]` (detalle en Subesquema 2F)**
   - **Entra:** las tensiones rotadas, `RE`, `DE`, propiedades del material y `FFMConfig` (`STRESS_CRITERION`, `ENERGY_CHECK`).
   - **Se define / calcula:** evalúa la variante tensional (`'point'`, `'average'` o `'quadratic'`) y el criterio energético (incluyendo `ENERGY_CHECK` y, como ampliación, $G_c(\psi)$).
   - **Sale:** `[t_CC, t_SC, t_EC]` y el diccionario `details` de vuelta hacia `modOptimization.py` (flecha de retorno del bucle).
   - **Qué ocurre en detalle:** permite cambiar la formulación física del criterio (por ejemplo, pasar de criterio tensional puntual a promediado en una entalla o activar la comprobación cruzada de energía) sin tocar el orquestador de Abaqus.

9. **`9. src/modGrowth.py` · 🟢 `[NUEVO]` (opcional · detalle en Subesquema 2G)**
   - **Entra:** la grieta inicial $\Gamma$ (o conjunto de grietas), la carga inicial $t_c$ y las banderas `GROWTH_*` de `FFMConfig`.
   - **Se define / calcula:** en cada paso consolida la grieta actual como referencia, pide a `minimize_cc` el siguiente incremento $\Delta a$, compara el umbral $t^\star$ con Griffith $t_G$ y decide el salto o avance continuo.
   - **Sale:** peticiones sucesivas de optimización de $\Delta a$ hacia `modOptimization.py` y, al parar, la historia carga–longitud hacia las salidas.
   - **Qué ocurre en detalle:** permite estudiar qué ocurre justo después de la iniciación. En la placa con taladro, por ejemplo, a la carga crítica inicial $t_c \approx 3.74$ la tasa de liberación de energía supera ya la tenacidad, por lo que `modGrowth` permite analizar si la grieta sigue avanzando de forma inestable o encuentra parada.

10. **`10. src/modVisualization.py + ffm-trace.json` · 🟠 `[AMPLIADO]` (detalle en Subesquema 2H)**
    - **Entra:** el mejor ODB seleccionado por `on_best`, `OptimizationResult`, la historia opcional de `modGrowth` y los eventos registrados durante la búsqueda.
    - **Se define / calcula:** exporta mapas con componente normal y escala configurables, curvas 1D/2D, historia de crecimiento y trayectoria, y escribe de forma atómica el JSON reproducible.
    - **Sale:** las imágenes PNG finales y `ffm-trace.json` (válido para repetir optimizadores sin Abaqus).
    - **Qué ocurre en detalle:** la traza JSON registra cada petición, acierto de caché, energía con su signo y motivo de parada, permitiendo generar gráficas para la memoria o ensayar nuevas estrategias de optimización offline sin consumir licencia de Abaqus.

#### Diagrama general (Objetivo)

```mermaid
flowchart TD
    EX["1. samples/exampleN.py<br/>(Subesquema 2A)"]
    CFG["2. src/modConfig.py<br/>(Subesquema 2B)"]

    subgraph INP["Entrada de forma de grieta"]
        MAN["3a. Grietas definidas en el modelo<br/>(recta, ángulo, múltiples · Subesquema 2D)"]
        PF["3b. src/modPhaseField.py<br/>(Subesquema 2I · opcional)"]
    end

    OPT["4. src/modOptimization.py<br/>(Subesquema 2C)"]

    subgraph EVAL["Evaluación generalizada de una grieta"]
        GEO["5. src/modCrackGeometry.py<br/>(Subesquema 2D)"]
        CORE["6. src/FFMcracking.py<br/>(Subesquema 2E)"]
        ABQ["7. Abaqus/CAE y Abaqus/Standard"]
        CRI["8. src/modCriteria.py<br/>(Subesquema 2F)"]
        GEO --> CORE --> ABQ --> CRI
    end

    GR["9. src/modGrowth.py<br/>(Subesquema 2G · opcional)"]
    OUT["10. src/modVisualization.py + ffm-trace.json<br/>(Subesquema 2H)"]

    EX --> CFG
    CFG --> INP
    INP --> OPT
    OPT -->|"candidata x"| GEO
    CRI -->|"[t_CC, t_SC, t_EC]"| OPT
    OPT -->|"óptimo (x*, t_c)"| GR
    GR -->|"siguiente Δa"| OPT
    GR --> OUT

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef base fill:#f1f5f9,stroke:#64748b,stroke-width:1px,color:#1e293b
    class CFG,PF,GEO,CRI,GR nuevo
    class EX,MAN,OPT,CORE,OUT ampliado
    class ABQ base
```

*(Nota: en el diagrama principal el flujo es estrictamente descendente para evitar cruces de líneas. Como **entrada de forma**, el usuario parte bien de grietas definidas manualmente `3a` o bien de `modPhaseField.py` `3b`. Durante la evaluación, `modCriteria.py` devuelve `[t_CC, t_SC, t_EC]` y `details` a `minimize_cc`. Si se activa la Fase 3, `modGrowth.py` (bloque 9) itera volviendo a llamar a `minimize_cc` para cada incremento $\Delta a$ antes de entregar la historia completa a las salidas (bloque 10); si no se simula crecimiento, la salida pasa directo al bloque 10.)*

---

### Subesquema 2A [OBJETIVO] — Interior de un `sample` genérico (`exampleN.py`)

En la arquitectura objetivo, cualquier `sample` nuevo conserva la misma estructura mínima en tres partes (`CONFIGURATION`, comprobación de `src/` e importaciones, y ejecución) y cubre tanto casos de grieta fija (equivalentes al Ejemplo 1) como búsquedas de longitud/parámetros (Ejemplo 2 y Fases 2–4), pero **separa el arranque sin grieta** y **delega la selección del mejor ODB en `minimize_cc`**.

#### Paso a paso bloque a bloque (Subesquema 2A · 8 bloques)

1. **`2A.1` Bloque `CONFIGURATION` · 🟠 `[AMPLIADO]`**
   - **Entra:** las opciones de entrada del caso definidas por el usuario (o seleccionadas desde el menú interactivo en Abaqus/CAE **🟢 *(nuevo)***).
   - **Se define / calcula:** fija rutas (`inpFilePath`, `inpFileName`, `outRoute`), `nameStep`, `sigmac`/`Gc1`, coordenadas o límites (`L_min`, `L_max`, o límites de ángulo/inicio en Fase 2 **🟢 *(nuevo)***) y las banderas a sobrescribir (p. ej. `optimizer = 'crossing'` **🟢 *(nuevo)***).
   - **Sale:** las variables locales de configuración para el cuerpo del script.
   - **Qué ocurre en detalle:** mantiene la sencillez del bloque `CONFIGURATION` actual: en un caso 1D como el Ejemplo 2, cambiar `'bayesian'` por `'crossing'` (o activar `'average'` en Fase 2) se reduce a editar una sola variable aquí. Además, al completar la generalización (`F2-T13`) **🟢 *(nuevo)***, cuando `session.attachedToGui` es `True` este bloque puede rellenarse mediante un menú/desplegable nativo de Abaqus/CAE para elegir cualquier `.inp` (o `"Ejemplo 2 (por defecto)"`), omitiéndose automáticamente en `noGUI`.
   - **Paso a paso interno:**
     1. Define `inpFilePath` (carpeta del ejemplo actual con `os.getcwd()`), `inpFileName` (nombre del archivo `.inp` con geometría, malla, material elástico y condiciones de contorno), `outRoute` (carpeta `compFiles/` donde se guardarán los jobs, `.odb`, figuras y la traza) y `nameStep` (nombre del paso de carga en Abaqus, p. ej. `'Loading'`).
     2. **🟢 *(nuevo)*** Si `session.attachedToGui` (bandera de Abaqus que vale `True` en interfaz gráfica y `False` en terminal `noGUI`) es `True` y está activo el selector `F2-T13`, abre el desplegable nativo para escoger `.inp` o usar `"Ejemplo 2 (por defecto)"`.
     3. Fija las propiedades del material: `sigmac` (resistencia crítica a tracción $\sigma_c$), `Gc1` (tenacidad en modo I, $G_{c1}$) y, **🟢 *(nuevo)*** en modo mixto (Fase 2), `tauc` (resistencia a cortante) y `Gc2` (tenacidad en modo II).
     4. Fija los parámetros geométricos o límites de búsqueda: coordenadas fijas en caso directo, `L_min` / `L_max` en 1D, o **🟢 *(nuevo)*** tuplas de ángulos/posiciones en Fase 2.
     5. **🟢 *(nuevo)*** Define las banderas de sobrescritura que quiera activar el usuario, como `optimizer = 'crossing'` (estrategia de optimización elegida) o `plot_criteria_curves = True` (para dibujar también $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$).

2. **`2A.2` Comprobación de `src/` e importaciones · ⚪ `[SIN CAMBIOS]`**
   - **Entra:** `inpFilePath` (directorio de trabajo en `samples/<ejemplo>/`).
   - **Se define / calcula:** valida la ubicación de `src/__init__.py` dos niveles arriba, añade la raíz al `sys.path` e importa `FFMcracking`, `modConfig.FFMConfig`, `modOptimization`, `CrackResults` y, si el caso corresponde a Fases 2–4, `modCrackGeometry`, `modGrowth` o `modPhaseField`.
   - **Sale:** los módulos de `src/` necesarios para el caso concreto (`FFM`, `FFMConfig`, `modOpt`, `CrackResults` y los módulos opcionales de las Fases 2–4).
   - **Qué ocurre en detalle:** conserva exactamente la misma comprobación de directorio de trabajo actual, asegurando compatibilidad con Python 2.7/3.10 y sin dependencias externas.
   - **Paso a paso interno:**
     1. Calcula `repository_root` (ruta raíz del repositorio dos carpetas por encima de `inpFilePath`) y verifica con `os.path.isfile(...)` que exista `src/__init__.py`; si falta, lanza `RuntimeError`.
     2. Inserta `repository_root` al principio de `sys.path` (lista de búsqueda de módulos de Python) si no estaba ya en `sys.path[:1]`.
     3. Importa `FFM` (`src.FFMcracking`), `FFMConfig` (`src.modConfig`), `modOpt` (`src.modOptimization`), `CrackResults` (`src.modVisualization`) y, según la fase, `modCrackGeometry`, `modCriteria`, `modGrowth` o `modPhaseField`.

3. **`2A.3` Instanciación de `FFMConfig` y objetos base · 🟠 `[AMPLIADO]`**
   - **Entra:** las propiedades del material (`sigmac`, `Gc1`, `tauc`, `Gc2`), rutas (`inpFilePath`, `inpFileName`, `nameStep`, `outRoute`) y **🟢 *(nuevo)*** sobrescrituras del bloque `2A.1` (`optimizer`, etc.).
   - **Se define / calcula:** crea **🟢 *(nuevo)*** `config = FFMConfig(OPTIMIZER=optimizer, ...)` (validación temprana), `material_1 = FFM_Material(...)`, `model_1 = FFM_InputModel(...)` y `results = CrackResults(model_1)`.
   - **Sale:** la instantánea inmutable **🟢 *(nuevo)*** `config` (objeto de configuración de solo lectura) y los objetos `material_1` (propiedades + umbrales XFEM `maxsigma`/`maxd`), `model_1` (contenedor del modelo de entrada) y `results` (gestor de ODB ganador y figuras) listos para arrancar.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** si alguna bandera está mal escrita o fuera de rango, `FFMConfig` falla aquí en milisegundos, antes de abrir Abaqus o lanzar ningún análisis. Además, `FFM_Material` sigue preparando los umbrales artificiales inalcanzables `maxsigma` y `maxd` para que XFEM funcione como un corte geométrico elástico lineal sin daño cohesivo.
   - **Paso a paso interno:**
     1. **🟢 *(nuevo)*** Llama a `config = FFMConfig(OPTIMIZER=optimizer, ...)` (valida tipos y rangos y congela la configuración para que no mute durante la sesión de Abaqus/CAE).
     2. Instancia `material_1 = FFM.FFM_Material(sigmac, tauc, Gc1, Gc2)` (guarda las propiedades reales y calcula `maxsigma` y `maxd` para desactivar la propagación cohesiva de Abaqus).
     3. Instancia `model_1 = FFM.FFM_InputModel(inpFilePath, inpFileName, nameStep, outRoute, material_1)` y `results = CrackResults(model_1)` (prepara las rutas de `compFiles/visualization/crack.odb`).

4. **`2A.4` Arranque sin grieta (`ensure_uncracked_job` + `stress_profile`) · 🟢 `[NUEVO]`**
   - **Entra:** `model_1` (datos del modelo de entrada), los extremos del camino candidato máximo (`p1` y `p2_max`, p. ej. `(1.0, 0.0, 0.0)` y `(1.0 + L_max, 0.0, 0.0)`) y `config` (instantánea `FFMConfig`).
   - **Se define / calcula:** ejecuta o valida en disco el modelo sano (`-EC-without.odb`) y construye una única vez el perfil completo de tensiones y criterio tensional `profile` antes de lanzar ninguna simulación con grieta (en Fases 2–4, `CrackFamily` o `modPhaseField` entrega la familia y sus perfiles asociados).
   - **Sale:** `profile` (objeto reutilizable que guarda las tensiones a lo largo de `[0, L_max]`, la función $t_{SC}(L)$, si es no decreciente y su rango finito) y el `-EC-without.odb` validado en disco.
   - **Qué ocurre en detalle:** en la arquitectura actual (`1A`–`1C`), este paso explícito **no existía**: el job `-EC-without` se lanzaba escondido dentro de la 1.ª llamada a `Compute_crit_factor_FFM` y las tensiones se volvían a muestrear en Abaqus en cada una de las 15 iteraciones. Sacarlo aquí fuera logra dos cosas clave: (1) verificar con huella SHA-256 que el `-EC-without.odb` corresponde de verdad al `.inp` actual, y (2) entregar al optimizador toda la curva tensional $t_{SC}(L)$ **antes** de lanzar ni una sola simulación con grieta, de modo que `'crossing'` o `'bayesian'` recorten zonas en compresión ($\sigma_{nn} \le 0$) desde el principio y compartan la misma fuente de verdad con `Compute_crit_factor_FFM` sin muestrear dos veces.
   - **Paso a paso interno:**
     1. `FFM.ensure_uncracked_job(model_1, config)` calcula la huella SHA-256 del `.inp` (código único que detecta cualquier edición del modelo); si no existe `-EC-without.odb` o el `.inp` cambió, lanza la simulación sin grieta en Abaqus en doble precisión; si ya existe y coincide, la reutiliza sin recalcular.
     2. `profile = FFM.stress_profile(model_1, p1, p2_max, config)` abre `-EC-without.odb` una sola vez, extrae las tensiones a lo largo de todo el tramo máximo `[0, L_max]` y construye el objeto `profile` con tres datos listos para usar en memoria: (a) $t_{SC}(L)$ evaluable al instante para cualquier longitud $L \le L_{\max}$ sin volver a Abaqus, (b) `is_nondecreasing` (si $t_{SC}$ no decrece, requisito para podar con `'crossing'`) y (c) el subintervalo finito donde $\sigma_{nn} > 0$.

5. **`2A.5` Decisión de tipo de caso · ⚪ `[SIN CAMBIOS]`**
   - **Entra:** el diseño del script (grieta fija frente a optimización o extensión de Fases 2–4).
   - **Se define / calcula:** distingue si el `sample` evalúa una única grieta conocida (equivalente al Ejemplo 1) o ejecuta una búsqueda / propagación.
   - **Sale:** bifurca hacia la rama fija (`2A.6`) o hacia la rama de optimización/fases (`2A.7`).
   - **Qué ocurre en detalle:** unifica bajo el mismo esquema tanto las comprobaciones rápidas de una sola grieta como las campañas completas de optimización o crecimiento.
   - **Paso a paso interno:**
     1. Si sólo se quiere evaluar una geometría de grieta concreta (`FFM_Crack`), sigue la rama `2A.6`.
     2. Si se busca la longitud/parámetros óptimos (o crecimiento/trayectoria de Fases 2–4), sigue la rama `2A.7`.

6. **`2A.6` Rama fija (equivalente al Ejemplo 1) · 🟠 `[AMPLIADO]`**
   - **Entra:** `model_1`, **🟢 *(nuevo)*** `config`, **🟢 *(nuevo)*** `profile` (perfil sano ya extraído), `results` y las coordenadas fijas de la grieta.
   - **Se define / calcula:** construye `crack_1 = FFM.FFM_Crack(...)`, llama una sola vez a `FFM.Compute_crit_factor_FFM(crack_1, model_1, config=config, stress_profile=profile, details=details)` (**🟢 *(nuevo)*** parámetros opcionales de configuración, perfil y diagnóstico) y llama a **🟢 *(nuevo)*** `results.save()` (o `save_if_best`).
   - **Sale:** `factors` (`[t_CC, t_SC, t_EC]`), **🟢 *(nuevo)*** `details` (diccionario con `RE`, `DE`, longitud medida, estado y tiempos) y el ODB guardado en `crack.odb` hacia `2A.8`.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** aprovecha la validación de `FFMConfig`, el perfil único y el diccionario `details` (con `RE`, `DE` y longitud medida) incluso cuando no se optimiza.
   - **Paso a paso interno:**
     1. Instancia `crack_1 = FFM.FFM_Crack(coordinates_1)` e inicializa **🟢 *(nuevo)*** `details = {}` (diccionario vacío que rellenará el núcleo).
     2. Llama a `factors = FFM.Compute_crit_factor_FFM(crack_1, model_1, config=config, stress_profile=profile, details=details)`.
     3. Llama a **🟢 *(nuevo)*** `results.save()` (o `results.save_if_best(factors[0])`) para preservar el ODB agrietado en `compFiles/visualization/crack.odb`.

7. **`2A.7` Rama optimización / fases (equivalente al Ejemplo 2 y Fases 2–4) · 🟠 `[AMPLIADO]`**
   - **Entra:** `model_1`, **🟢 *(nuevo)*** `config`, **🟢 *(nuevo)*** `profile`, `results`, `bounds` (tupla `(L_min, L_max)` o **🟢 *(nuevo)*** límites multiparámetro) y **🟢 *(nuevo)*** `trace_path` (ruta `outRoute/ffm-trace.json` de la traza reproducible).
   - **Se define / calcula:** define `objective(x)` devolviendo **🟢 *(nuevo)*** `(factors, details)` (sin llamar a `save_if_best` dentro) y llama a **🟢 *(nuevo)*** `modOpt.minimize_cc(objective, bounds, config, stress_profile=profile, trace_path=..., on_best=lambda ev: results.save())`, o bien al bucle de `modGrowth` / `modPhaseField`.
   - **Sale:** **🟢 *(nuevo)*** `result` (objeto `OptimizationResult` con el ganador y todo el historial) y **🟢 *(nuevo)*** el archivo `ffm-trace.json` hacia `2A.8`.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** con margen de ruido o con respaldo, la mejor evaluación no siempre coincide con la de menor factor observado; por eso `minimize_cc` decide el ganador y avisa por `on_best` para guardar exactamente ese ODB.
   - **Paso a paso interno:**
     1. Define `objective(x)`: construye `crack_1` (vía `FFM_Crack` o **🟢 *(nuevo)*** `CrackFamily`), inicializa **🟢 *(nuevo)*** `details = {}`, llama a `factors = FFM.Compute_crit_factor_FFM(..., details=details)` y devuelve `(factors, details)` (sin llamar a `save_if_best`).
     2. **🟢 *(nuevo)*** Define `trace_path = os.path.join(outRoute, 'ffm-trace.json')` y el callback `on_best = lambda evaluation: results.save()` (orden de guardar el ODB cuando `minimize_cc` declare un nuevo mejor).
     3. **🟢 *(nuevo)*** Lanza `result = modOpt.minimize_cc(objective, bounds, config, stress_profile=profile, trace_path=trace_path, on_best=on_best)` (o delega en `modGrowth` / `modPhaseField` en Fases 3–4).

8. **`2A.8` Salida numérica y `results.show(...)` · 🟠 `[AMPLIADO]`**
   - **Entra:** `result` (**🟢 *(nuevo)*** objeto `OptimizationResult`, o el factor único + `details` en la rama fija) y `results` (`CrackResults`).
   - **Se define / calcula:** imprime `result.factor` (factor crítico ganador), `result.x` (parámetro/longitud ganadora), **🟢 *(nuevo)*** `result.stop_reason` (motivo de parada) y contadores (`requests`, `cache_hits`, `launches`), y llama a `results.show(result.lengths(), result.factors(), best=(result.x, result.factor))` (**🟢 *(nuevo)*** parámetro `best`; o `results.show()` en caso fijo).
   - **Sale:** el resumen en consola y las figuras PNG finales (con el punto ganador devuelto `best` marcado explícitamente **🟢 *(nuevo)***).
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** si `result.x` difiere del menor factor observado (por ejemplo, al activar $\eta > 0$ en `'crossing'`), `show` marca la candidata realmente devuelta y el mapa de tensiones corresponde exactamente al ODB guardado por `on_best`.
   - **Paso a paso interno:**
     1. Imprime en consola/replay el resumen numérico del caso (`result.factor`, `result.x`, y **🟢 *(nuevo)*** `result.stop_reason` y contadores de evaluaciones).
     2. Llama a `results.show(result.lengths(), result.factors(), best=(result.x, result.factor))` (**🟢 *(nuevo)*** con `best` explícito, o `results.show()` en caso fijo) para exportar las gráficas de búsqueda y los mapas de campo sobre `crack.odb`.

#### Diagrama (Subesquema 2A)

```mermaid
flowchart TD
    A1["2A.1 Bloque CONFIGURATION"] --> A2["2A.2 Comprobación src/ e importaciones"]
    A2 --> A3["2A.3 FFMConfig y objetos base"]
    A3 --> A4["2A.4 ensure_uncracked_job + stress_profile"]
    A4 --> A5{"2A.5 ¿Grieta fija o optimización?"}
    A5 -->|"Caso fijo"| A6["2A.6 FFM_Crack + Compute_crit_factor_FFM + save()"]
    A5 -->|"Optimización / fases"| A7["2A.7 objective(x) + minimize_cc (on_best)"]
    A6 --> A8["2A.8 print() y results.show()"]
    A7 --> A8

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef base fill:#f1f5f9,stroke:#64748b,stroke-width:1px,color:#1e293b
    class A4 nuevo
    class A1,A3,A6,A7,A8 ampliado
    class A2,A5 base
```


#### Ejemplo de uso (Fase 1 · 1D)

```python
###########################   CONFIGURATION   ################################
...
L_min = 1.0e-1
L_max = 5.0
optimizer = 'crossing'            # see src/modConfig.py
plot_criteria_curves = True       # export t_SC(L), t_EC(L) and t_CC(L) vs L (criteria-vs-length.png)
##############################################################################
from src.modConfig import FFMConfig

config = FFMConfig(OPTIMIZER=optimizer, PLOT_CRITERIA_CURVES=plot_criteria_curves)
FFM.ensure_uncracked_job(model_1, config)     # solves or validates the uncracked job; no cracked job
profile = FFM.stress_profile(model_1, (1.0, 0.0, 0.0), (1.0 + L_max, 0.0, 0.0), config)


def objective(L):
    crack_1 = FFM.FFM_Crack([(1.0, 0.0, 0.0), (1.0 + L, 0.0, 0.0)])
    details = {}
    factors = FFM.Compute_crit_factor_FFM(crack_1, model_1, config=config, stress_profile=profile,
                                          details=details)
    return factors, details                   # the plain list of three factors is also accepted


result = modOpt.minimize_cc(objective, (L_min, L_max), config, stress_profile=profile,
                            trace_path=os.path.join(outRoute, 'ffm-trace.json'),
                            on_best=lambda evaluation: results.save())   # keeps the ODB of the best evaluation
results.show(result.lengths(), result.factors(), best=(result.x, result.factor),
             result=result, stress_profile=profile, config=config)
```

Sin argumentos, `FFMConfig()` devuelve los valores del script de configuración. La función objetivo ya no llama a `save_if_best`: cuál es la mejor evaluación lo decide `minimize_cc`, que avisa por `on_best`, y el ejemplo guarda entonces el ODB (apartado «Visualización»).
---

### Subesquema 2B [OBJETIVO] — Configuración: `src/modConfig.py`

#### Paso a paso bloque a bloque (Subesquema 2B · 4 bloques)

1. **`2B.1` Lectura de constantes y sobrescrituras (`**overrides`) · 🟢 `[NUEVO]`**
   - **Entra:** las constantes por defecto declaradas en mayúsculas en `src/modConfig.py` y los argumentos con nombre pasados por el usuario en `FFMConfig(...)` (p. ej. `OPTIMIZER='crossing'`).
   - **Se define / calcula:** comprueba que no exista ninguna clave desconocida (`unknown = sorted(set(overrides) - set(_NAMES))`) y recoge el valor de cada bandera de `_NAMES` (tupla ordenada de todas las opciones válidas).
   - **Sale:** pares `(name, value)` listos para validar, o `ValueError` inmediato si el usuario escribió mal una bandera.
   - **Qué ocurre en detalle:** evita errores silenciosos por faltas de ortografía (por ejemplo escribir `OPTIMISER` con S en vez de `OPTIMIZER`) y detecta el fallo en milisegundos antes de abrir Abaqus.
   - **Paso a paso interno:**
     1. Calcula `unknown = sorted(set(overrides) - set(_NAMES))`: si no está vacía, lanza `ValueError` listando las claves desconocidas.
     2. Recorre cada `name` en `_NAMES` y toma `overrides.get(name, globals()[name])`.

2. **`2B.2` Validación de tipos, rangos y escalares NumPy · 🟢 `[NUEVO]`**
   - **Entra:** cada par `(name, value)` de `2B.1` y las tablas de reglas `_CHOICES` (literales de texto permitidos), `_NUMBERS` (tipo `'int'`/`'real'`, mínimo, máximo y si admite `None`) y `_BOOLEANS` (banderas booleanas estrictas).
   - **Se define / calcula:** valida literales, rangos y booleanos, y convierte primero los escalares NumPy a `int` o `float` puros de Python.
   - **Sale:** valores ya validados y serializables, o `ValueError` si alguno está fuera de rango o es `NaN`/`inf`.
   - **Qué ocurre en detalle:** validar sobre el valor ya convertido a `int`/`float` evita que un número desborde al pasarlo a Python y garantiza que luego `json` pueda escribir `ffm-trace.json` sin errores. Además, rechaza `numpy.bool_` en banderas booleanas.
   - **Paso a paso interno:**
     1. Si `name in _CHOICES`: llama a `_choice(name, value)` para verificar que es cadena o `None` y devolver el literal exacto de `_CHOICES[name]`.
     2. Si `name in _NUMBERS`: llama a `_number(name, value)` para convertir a `int`/`float`, descartar `NaN`/`inf` y comprobar cotas.
     3. Si `name in _BOOLEANS`: exige `isinstance(value, bool)`.

3. **`2B.3` Instantánea inmutable (`__slots__`) · 🟢 `[NUEVO]`**
   - **Entra:** los valores validados de todas las banderas de `_NAMES`.
   - **Se define / calcula:** asigna cada atributo con `object.__setattr__(self, name, value)` sobre una clase con `__slots__ = _NAMES` y bloquea `__setattr__` y `__delattr__` con `AttributeError`.
   - **Sale:** el objeto inmutable `config` (`FFMConfig`) hacia `exampleN.py` y el resto de módulos.
   - **Qué ocurre en detalle:** como en Abaqus/CAE el intérprete Python permanece vivo durante toda la sesión gráfica, usar variables globales mutables haría que un script contaminara al siguiente; congelar `FFMConfig` impide modificaciones accidentales en mitad de una ejecución.
   - **Paso a paso interno:**
     1. Rellena las ranuras `__slots__` en `__init__` mediante `object.__setattr__`.
     2. Cualquier intento posterior de `config.OPTIMIZER = ...` o `del config.OPTIMIZER` lanza `AttributeError`.

4. **`2B.4` Exportación serializable (`as_dict()`) · 🟢 `[NUEVO]`**
   - **Entra:** la instancia inmutable `config` (`FFMConfig`).
   - **Se define / calcula:** construye una copia en diccionario plano de Python `{name: getattr(self, name) for name in _NAMES}`.
   - **Sale:** el diccionario `config.as_dict()` hacia `CachedObjective` / `ffm-trace.json` (`Subesquema 2H`).
   - **Qué ocurre en detalle:** permite guardar exactamente qué banderas se usaron en cada ejecución dentro de `ffm-trace.json` sin exponer el objeto interno ni permitir mutarlo.
   - **Paso a paso interno:**
     1. Ejecuta `dict((name, getattr(self, name)) for name in _NAMES)` y devuelve el diccionario resultante.

#### Diagrama (Subesquema 2B)

```mermaid
flowchart TD
    B1["2B.1 Lectura overrides y _NAMES"] --> B2["2B.2 Validación _CHOICES/_NUMBERS/_BOOLEANS"]
    B2 --> B3["2B.3 Instantánea inmutable (__slots__)"]
    B3 --> B4["2B.4 Serialización as_dict()"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    class B1,B2,B3,B4 nuevo
```


#### Requisitos

1. Un único sitio donde se ven y se cambian las opciones.
2. Cambiar de optimizador con **una sola bandera**.
3. Fácil de ampliar: añadir una opción es añadir una línea y su validación.
4. Compatible con Python 2.7 y 3.10, sin dependencias.
5. Fallo temprano: una opción mal escrita se detecta antes de lanzar ningún análisis.
6. Trazable: la configuración usada se guarda junto a los resultados.

#### Diseño propuesto (boceto de `src/modConfig.py`)

`src/modConfig.py` contiene las banderas como constantes en mayúsculas, agrupadas por secciones. Es el «script de configuración». Una clase ligera, `FFMConfig`, toma una instantánea de esas constantes, aplica los cambios que pida el ejemplo y las valida.

```python
# -*- coding: utf-8 -*-
"""Run-time options of FFMcracking.

Edit the flags below to change the default behaviour of every run, or override
them for one case from the example script: FFMConfig(OPTIMIZER='bayesian').
"""
from __future__ import division, print_function

import math
import numbers

try:
    _TEXT = (basestring,)         # Python 2.7: str and unicode
except NameError:
    _TEXT = (str,)

# ---------------------------------------------------------------- Optimization
OPTIMIZER = 'bayesian'            # 'bayesian' | 'crossing'
OPTIMIZER_FALLBACK = 'bayesian'   # strategy used when OPTIMIZER asks for it; None disables it
MAX_EVALUATIONS = 15              # cracked-model analyses allowed to the new strategies
BAYESIAN_INITIAL_POINTS = 5       # random starting points of the 'bayesian' strategy
BAYESIAN_ITERATIONS = 10          # iterations of the 'bayesian' strategy
CROSSING_SWEEP_POINTS = 4         # points of the initial sweep of the 'crossing' strategy
CROSSING_NOISE_MARGIN = 0.0       # bound of the error of ln(t_EC) that 'crossing' does not try to resolve
CROSSING_CERTIFY = False          # keep refining until the cell bound of the whole interval is closed
LENGTH_TOLERANCE = None           # absolute tolerance in crack length; None: taken from the mesh
FACTOR_TOLERANCE = 1.0e-3         # relative tolerance in the critical factor
RANDOM_SEED = None                # seed of the random strategies; None keeps the legacy behaviour
EVALUATION_CACHE = True           # never solve the same candidate twice
EVALUATION_TRACE = True           # keep every evaluation; written to the trace_path given to minimize_cc

# ---------------------------------------------------------------- Stress criterion
PATH_POINTS = 100                 # sampling points of the stress path

# ---------------------------------------------------------------- Visualization
PLOT_CRITERIA_CURVES = False      # export t_SC(L), t_EC(L) and t_CC(L) vs L when True

# (sections added by later phases: energy, growth, path generator)

_CHOICES = {
    'OPTIMIZER': ('bayesian', 'crossing'),
    'OPTIMIZER_FALLBACK': ('bayesian', 'crossing', None),
}
# name: (kind, lower bound, lower bound included, upper bound or None, None allowed)
_NUMBERS = {
    'MAX_EVALUATIONS': ('int', 1, True, None, False),
    'BAYESIAN_INITIAL_POINTS': ('int', 1, True, None, False),
    'BAYESIAN_ITERATIONS': ('int', 0, True, None, False),
    'CROSSING_SWEEP_POINTS': ('int', 2, True, None, False),
    'CROSSING_NOISE_MARGIN': ('real', 0.0, True, 1.0, False),
    'LENGTH_TOLERANCE': ('real', 0.0, False, None, True),
    'FACTOR_TOLERANCE': ('real', 0.0, False, None, False),
    'RANDOM_SEED': ('int', 0, True, None, True),
    'PATH_POINTS': ('int', 2, True, None, False),
}
_BOOLEANS = ('CROSSING_CERTIFY', 'EVALUATION_CACHE', 'EVALUATION_TRACE', 'PLOT_CRITERIA_CURVES')
# The flags are exactly the names that have a validation rule.
_NAMES = tuple(sorted(list(_CHOICES) + list(_NUMBERS) + list(_BOOLEANS)))


def _choice(name, value):
    """The literal of the table: what is stored is a plain string or None, never the object received."""
    if value is None or isinstance(value, _TEXT):
        for literal in _CHOICES[name]:
            if value == literal:
                return literal
    raise ValueError('{} = {!r} is not one of {}'.format(name, value, _CHOICES[name]))


def _number(name, given):
    """A plain Python number inside its range. The range is checked on the number that is stored."""
    kind, low, low_included, high, none_allowed = _NUMBERS[name]
    if given is None and none_allowed:
        return None
    value = given
    valid = isinstance(given, numbers.Integral if kind == 'int' else numbers.Real) and not isinstance(given, bool)
    if valid:
        try:
            value = int(given) if kind == 'int' else float(given)
        except (OverflowError, ValueError):
            valid = False
    if valid and kind == 'real':
        valid = not (math.isnan(value) or math.isinf(value))
    if valid:
        valid = (value >= low if low_included else value > low) and (high is None or value <= high)
    if not valid:
        raise ValueError('{} = {!r} is not valid'.format(name, given))
    return value


class FFMConfig(object):
    """Validated, read-only snapshot of the flags, with the overrides of one run."""

    __slots__ = _NAMES                # no instance dictionary: nothing to add or edit behind the checks

    def __init__(self, **overrides):
        unknown = sorted(set(overrides) - set(_NAMES))
        if unknown:
            raise ValueError('Unknown option(s): {}'.format(', '.join(unknown)))
        for name in _NAMES:
            value = overrides.get(name, globals()[name])
            if name in _CHOICES:
                value = _choice(name, value)
            elif name in _NUMBERS:
                value = _number(name, value)
            elif not isinstance(value, bool):
                raise ValueError('{} must be True or False'.format(name))
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('FFMConfig is read-only: build a new one with the overrides')

    def __delattr__(self, name):
        raise AttributeError('FFMConfig is read-only: build a new one with the overrides')

    def as_dict(self):
        return dict((name, getattr(self, name)) for name in _NAMES)
```

Las tablas `_CHOICES`, `_NUMBERS` y `_BOOLEANS` son la validación: una opción numérica con un valor negativo, nulo donde no cabe, no finito, fuera de su rango o de otro tipo se rechaza al construir la configuración. Añadir una bandera es añadir su línea y su entrada en una de esas tablas.

Cuatro detalles del boceto:

- **La lista de banderas sale de las tablas de validación.** `_NAMES` es la unión de sus claves. Así no existe una bandera sin regla, y una constante auxiliar en mayúsculas que se añada más adelante no se convierte en bandera por descuido. Recorrer el módulo en busca de nombres en mayúsculas sería más corto y tendría ese fallo.
- **La configuración no cambia después de construirla.** Asignar, añadir o borrar una bandera en una configuración ya creada da un error: así no se cuela un valor sin validar ni un nombre mal escrito. La clase declara sus campos con `__slots__`, de modo que no hay un diccionario interno que editar, y `as_dict()` entrega una copia. Para cambiar algo se construye otra. Es una protección contra el descuido, no contra quien llame a `object.__setattr__` a propósito.
- **Se valida lo mismo que se guarda.** Un número se convierte primero a `int` o `float` de Python y el rango se comprueba sobre ese valor: un número que al convertirse desborda o se queda en cero se rechaza. Sin la conversión, `json` no podría escribir en la traza un escalar de NumPy. Una opción de texto tiene que ser una cadena, y se guarda el literal de la tabla: una lista o una matriz de NumPy que contenga el texto correcto se rechaza. NumPy registra sus tipos en el módulo `numbers` desde la versión 1.9. Abaqus 2024 trae la 1.22, comprobado, y Abaqus 2020–2023 la 1.15 según fuentes no oficiales. Con Abaqus 2019 o anterior, que trae NumPy 1.6, habría que añadir `numpy.integer` y `numpy.floating` a la comprobación. `numpy.bool_` no es un `bool`: una bandera booleana lo rechaza.
- **El respaldo igual a la estrategia no es un respaldo.** Las dos banderas arrancan en `'bayesian'`. Si coinciden, o si `OPTIMIZER_FALLBACK` es `None`, no se ejecuta nada por segunda vez.

#### Banderas previstas

Sólo las de la Fase 1 y `PATH_POINTS` se implementan al principio. Las demás se añaden cuando su fase las necesita.

| Bandera | Valores | Valor inicial | Fase | Efecto |
|---|---|---|---|---|
| `OPTIMIZER` | `'bayesian'`, `'crossing'`; en Fase 2 se añade `'nested'` para 2 parámetros (`'bayesian_composite'` queda como ampliación futura para $\ge 3$ parámetros) | `'bayesian'` hasta validar (D1) | 1 | Estrategia de optimización (en Fase 1: sólo 2 estrategias, `'crossing'` determinista principal y `'bayesian'` como respaldo) |
| `OPTIMIZER_FALLBACK` | una estrategia o `None` | `'bayesian'` | 1 | Estrategia de respaldo. Se ejecuta sólo si el resultado de la primera lo pide |
| `MAX_EVALUATIONS` | entero | 15 | 1 | Presupuesto total de análisis con grieta de las estrategias nuevas, incluidas las búsquedas interiores de `'nested'`, el refinamiento de celdas y un respaldo que no sea `'bayesian'`. Cuenta lanzamientos, también los que fallan. En 1D de primer nivel no limita a `'bayesian'`, que gasta siempre `BAYESIAN_INITIAL_POINTS + BAYESIAN_ITERATIONS` peticiones; dentro de `'nested'` actúa como tope global y sólo se lanza un respaldo `'bayesian'` interior si su cuota fija cabe en el presupuesto restante |
| `BAYESIAN_INITIAL_POINTS`, `BAYESIAN_ITERATIONS` | enteros | 5 y 10 | 1 | Los dos números que hoy fija el ejemplo 2 para el optimizador actual |
| `CROSSING_SWEEP_POINTS` | entero, 2 o más | 4 | 1 | Puntos del barrido inicial de `'crossing'`. Más puntos reducen el riesgo de no ver un valle o un segundo cruce, a un análisis por punto |
| `CROSSING_NOISE_MARGIN` | número entre 0 y 1 | 0 hasta que F1-T1 lo mida | 1 | Cota del error de $\ln t_{EC}$ que `'crossing'` no intenta resolver. Es el margen $\eta$ de la [Fase 1](03-fase1-optimizacion.md). Es un solo número: si F1-T1 muestra que el error crece hacia las grietas cortas, habrá que añadirle esa dependencia |
| `CROSSING_CERTIFY` | booleano | `False` | 1 | Tras la búsqueda inicial, seguir evaluando hasta cerrar la brecha global por celdas, alcanzar el límite de resolución o agotar el presupuesto |
| `LENGTH_TOLERANCE` | número o `None` | `None` | 1 | Tolerancia en longitud. Con `None` se usa la resolución en longitud del perfil de tensiones; sin perfil hay que darla |
| `FACTOR_TOLERANCE` | número | `1e-3` | 1 | Tolerancia relativa en el factor crítico |
| `RANDOM_SEED` | entero o `None` | `None` | 1 | Reproducibilidad de las estrategias aleatorias |
| `EVALUATION_CACHE` | booleano | `True` | 1 | No repetir candidatos ya resueltos |
| `EVALUATION_TRACE` | booleano | `True` | 1 | Conservar cada evaluación y escribirla en el archivo que reciba `minimize_cc` |
| `PLOT_CRITERIA_CURVES` | booleano | `False` | 1 | Si es `True`, `modVisualization.py` exporta también la gráfica de ambos criterios $t_{SC}(L)$ y $t_{EC}(L)$ junto con $t_{CC}(L)$ frente a $L$ (`criteria-vs-length.png`) sin lanzar análisis extra |
| `PATH_POINTS` | entero | 100 | 1–2 | Puntos de muestreo de tensiones |
| `STRESS_CRITERION` | `'point'`, `'average'`, `'quadratic'` | `'point'` | 2 | Variante del criterio tensional |
| `ENERGY_CHECK` | booleano | `False` | 2 | Comprobación cruzada de la energía |
| `CRACKS_PER_MODEL` | entero | 1 | 2 | Grietas que representa el modelo por simetría. Sólo informa: no cambia el factor |
| `ANGLE_TOLERANCE`, `POSITION_TOLERANCE` | números | por fijar | 2 | Tolerancias de los parámetros exteriores de `'nested'`: ángulo en grados y posición en unidades de longitud |
| `GROWTH_DIRECTION` | `'fixed'`, `'coupled'` | `'fixed'` | 3 | Dirección del avance: la del último tramo, o la que minimiza el criterio entre varios ángulos |
| `GROWTH_JUMP_RULE` | `'local'`, `'min_energy'` | `'local'` | 3 | Regla para los tramos inestables |
| `GROWTH_MAX_STEPS`, `GROWTH_MIN_INCREMENT`, `GROWTH_MAX_INCREMENT` | entero; número o `None`; número o `None` | por fijar; `None`; `None` | 3 | Parada del bucle (`GROWTH_MAX_STEPS`), avance mínimo (`None` = derivado de $3h$ en la punta) y mayor incremento candidato (`None` = todo el ligamento que queda) |
| `GROWTH_MAX_LOAD` | número o `None` | `None` | 3 | Carga a la que el bucle se detiene aunque la grieta no haya parado |
| `PATH_GENERATOR` | `'user'`, `'principal_stress'`, `'phase_field'` | `'user'` | 4 | Origen de la forma de la grieta |
| `PATH_DAMAGE_THRESHOLD`, `PATH_MIN_LENGTH`, `PATH_SIMPLIFY_TOLERANCE` | números | 0.5; las otras dos, por fijar, en unidades de longitud | 4 | Extracción de la trayectoria: umbral de daño de la banda, longitud mínima de una componente y tolerancia de la simplificación a tramos rectos. La longitud mínima no se liga a $\ell$: al cambiar $\ell$ en el estudio de sensibilidad seleccionaría estados distintos ([06](06-fase4-phase-field.md), apartado 7) |

**Lo que no es una bandera.** La estrategia `'crossing'` tiene un tercer parámetro: la distancia a la que asegura un punto evaluado a la izquierda del cruce, para ver si $t_{EC}$ sube hacia él. Es interno: entre la tolerancia en longitud y el 5 % de la longitud del cruce. Pasa a ser bandera sólo si F1-T7 o F1-T10 muestran que hay que ajustarlo. El motor de crecimiento de la Fase 3 tampoco lo es: hay uno solo, y la comparación con la propagación propia de Abaqus es un guion aparte. Las rutas de archivo tampoco son banderas: se pasan como argumentos. La longitud de regularización $\ell$ de *phase field* tampoco: es un dato del cálculo que produce el campo, y se anota en la traza junto a la ruta del archivo leído.

**Banderas que lee el núcleo.** `PATH_POINTS`, `STRESS_CRITERION`, `ENERGY_CHECK` y `CRACKS_PER_MODEL`. Llegan a `Compute_crit_factor_FFM` por su argumento `config`.
---

### Subesquema 2C [OBJETIVO] — Optimización: `src/modOptimization.py` (`minimize_cc`)

#### Paso a paso bloque a bloque (Subesquema 2C · 8 bloques)

1. **`2C.1` Envoltorio `CachedObjective` · 🟢 `[NUEVO]`**
   - **Entra:** `objective` (función de evaluación), `bounds` (límites del dominio), `config`, `stress_profile`, `trace_path` (ruta de `ffm-trace.json`) y `on_best` (callback para guardar el ODB ganador).
   - **Se define / calcula:** envuelve cada llamada con clave física redondeada a 12 cifras significativas, descuenta presupuesto hasta `MAX_EVALUATIONS` (tope de análisis con grieta permitidos), escribe `ffm-trace.json` de forma atómica tras cada análisis y dispara `on_best` al mejorar la regla común.
   - **Sale:** el objeto `problem` limpio que reciben las estrategias de optimización.
   - **Qué ocurre en detalle:** la estrategia nunca ve archivos, ODBs ni la traza JSON; sólo pide evaluar una candidata `x` a `problem`. Si `x` ya se evaluó (como ocurrió 4 veces en la ejecución de referencia del Ejemplo 2), la caché devuelve el resultado guardado sin lanzar Abaqus y lo anota aparte en los contadores.
   - **Paso a paso interno:**
     1. Normaliza `x` a una clave física redondeada a 12 cifras significativas y consulta el diccionario interno de caché (si `EVALUATION_CACHE=True`).
     2. Si hay acierto de caché, incrementa `cache_hits` y devuelve el resultado previo sin lanzar Abaqus; si es nueva, verifica `launches < MAX_EVALUATIONS`, llama a `objective(x)` e incrementa `launches`.
     3. Registra el evento en `ffm-trace.json` (si `EVALUATION_TRACE=True`), actualiza la mejor evaluación según la regla única de selección y, si mejora, llama a `on_best(evaluation)`.

2. **`2C.2` Despacho en `STRATEGIES` · 🟢 `[NUEVO]`**
   - **Entra:** `problem` (envoltorio `CachedObjective`) y `config.OPTIMIZER` (nombre de la estrategia elegida).
   - **Se define / calcula:** selecciona en el diccionario `STRATEGIES` la función asociada al nombre de la bandera.
   - **Sale:** bifurca hacia `'crossing'` (`2C.3`) o hacia las demás estrategias (`2C.5`).
   - **Qué ocurre en detalle:** añadir una nueva estrategia en el futuro sólo requiere registrar una función `strategy(problem, config) -> OptimizationResult` en `STRATEGIES` y añadir su nombre en `_CHOICES['OPTIMIZER']`.
   - **Paso a paso interno:**
     1. Consulta `strategy_fn = STRATEGIES[config.OPTIMIZER]`.
     2. Invoca `strategy_fn(problem, config)` sobre la interfaz unificada `problem`.

3. **`2C.3` Recorte y barrido inicial de `'crossing'` · 🟢 `[NUEVO]`**
   - **Entra:** `problem`, `stress_profile` y `CROSSING_SWEEP_POINTS` (número de puntos del barrido inicial, `4` por defecto).
   - **Se define / calcula:** recorta el dominio al tramo finito $[l_{\min}, l_{\text{fin}}]$, comprueba si $t_{SC}(L)$ es no decreciente (`modo monótono`, garantizado con criterio puntual y cuadrático en cualquier geometría) o si decrece en algún tramo (`modo no monótono`, p. ej. con `'average'` en Fase 2), y evalúa puntos en escala logarítmica clasificándolos en `'energía'`, `'tensión'` o `'incierto'` según `CROSSING_NOISE_MARGIN` ($\eta$, margen de ruido en $\ln t_{EC}$). En modo monótono para en el primer `'tensión'` (poda exacta); en modo no monótono completa el barrido aplicando el filtro barato $\min_{l'\ge l_0} t_{SC}(l') \ge b$.
   - **Sale:** el primer intervalo `[a, b]` que encierra el cruce (modo monótono) o las evaluaciones del barrido completo (modo no monótono) hacia `2C.4`, o un motivo de parada temprana (`stop_reason` / `fallback_recommended`).
   - **Qué ocurre en detalle:** así una **única estrategia determinista** cubre cualquier geometría y cualquier criterio tensional sin necesidad de exponer estrategias adicionales como `'golden'`.
   - **Paso a paso interno:**
     1. Comprueba `stress_profile.is_nondecreasing` para elegir automáticamente entre `modo monótono` (poda exacta + Brent sobre el cruce) y `modo no monótono` (barrido completo + filtro barato + refinamiento de valles).
     2. Recorta el dominio al rango finito $[l_{\min}, l_{\text{fin}}]$ donde $t_{SC} < \infty$ y genera `CROSSING_SWEEP_POINTS` puntos espaciados logarítmicamente.
     3. Evalúa de izquierda a derecha comparando $\ln t_{SC} - \ln t_{EC}$ frente a $\pm\eta$ (`CROSSING_NOISE_MARGIN`); en modo monótono se detiene en cuanto encuentra un punto clasificado como `'tensión'` para formar `[a, b]`.

4. **`2C.4` Refinamiento, sonda, valles y certificación · 🟢 `[NUEVO]`**
   - **Entra:** los puntos del barrido y, en modo monótono, el intervalo `[a, b]`.
   - **Se define / calcula:** en modo monótono refina la raíz de $h(l) = \ln t_{SC}(l) - \ln t_{EC}(l)$ con el método de **Brent** (o bisección sobre los bordes de ruido si hay puntos inciertos por $\eta$) y lanza una sonda a la izquierda de `a`; en ambos modos refina posibles mínimos locales (valles) mediante **sección áurea** (con margen $\eta$ o modo no monótono) / Brent para mínimos (sin margen) y, si `CROSSING_CERTIFY=True`, cierra la cota global por celdas.
   - **Sale:** el resultado de `'crossing'` hacia la comprobación de respaldo (`2C.6`).
   - **Qué ocurre en detalle:** usar $\eta > 0$ evita que el algoritmo persiga falsos mínimos provocados por el escalonado discreto de la malla XFEM (diente de sierra). Si se deja `CROSSING_CERTIFY=False`, se queda en ~8 análisis en el ejemplo; si se activa, refina las celdas abiertas hasta certificar la brecha global en todo $[l_{\min}, l_{\text{fin}}]$.
   - **Paso a paso interno:**
     1. En modo monótono resuelve $h(l) = 0$ dentro de `[a, b]` mediante Brent (o bisección si interviene la banda $\pm\eta$) hasta cumplir `LENGTH_TOLERANCE` o `FACTOR_TOLERANCE`, y lanza la sonda a la izquierda de `a`.
     2. Refina los mínimos locales prometedores mediante sección áurea / Brent sobre su terna (en modo no monótono esto resuelve directamente la búsqueda determinista completa).
     3. Si `CROSSING_CERTIFY=True` (y $RE$/$DE$ no decrecen), subdivide las celdas restantes del intervalo hasta cerrar la cota global o agotar `MAX_EVALUATIONS`.

5. **`2C.5` Estrategia de respaldo / legado (`'bayesian'`) y extensión 2D (`'nested'`) · 🟠 `[AMPLIADO]`**
   - **Entra:** `problem` cuando `OPTIMIZER` es `'bayesian'` (optimizador actual intacto) o **🟢 *(nuevo)*** `'nested'` (anidada para 2 parámetros en Fase 2, que usa `'crossing'` en su bucle interior).
   - **Se define / calcula:** ejecuta `'bayesian'` llamando intacta a `bayesian_optimization` (**🟢 *(nuevo)*** guardando y restaurando el estado global de `random`), o bien ejecuta `'nested'` en Fase 2.
   - **Sale:** el resultado de la estrategia hacia `2C.6`.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** antes de llamar a `'bayesian'` se recorta el intervalo a la zona donde $t_{SC}$ es finito (conocida sin lanzar Abaqus) para proteger sus Procesos Gaussianos frente a valores `inf` en zonas comprimidas.
   - **Paso a paso interno:**
     1. Si es `'bayesian'`, **🟢 *(nuevo)*** recorta `bounds` al rango finito, guarda el estado de `random` (aplicando `RANDOM_SEED` si no es `None`), ejecuta `bayesian_optimization` sobre `problem` y restaura el estado previo de `random`.
     2. **🟢 *(nuevo)*** Si es `'nested'` (Fase 2), ejecuta el bucle exterior sobre ángulo/posición y llama a `'crossing'` en el bucle interior de longitud consumiendo del presupuesto único `MAX_EVALUATIONS`.

6. **`2C.6` Decisión de respaldo · 🟢 `[NUEVO]`**
   - **Entra:** el resultado de la estrategia primaria (`result`) y `config.OPTIMIZER_FALLBACK` (estrategia de respaldo, habitualmente `'bayesian'`, o `None`).
   - **Se define / calcula:** comprueba únicamente `result.fallback_recommended` (bandera explícita devuelta por la estrategia primaria), que exista un respaldo distinto de `OPTIMIZER` y que disponga de presupuesto (cuota fija `5 + 10` para `'bayesian'` en 1D de primer nivel; presupuesto restante de `MAX_EVALUATIONS` dentro de `'nested'` en Fase 2 o si el respaldo fuera `'crossing'`).
   - **Sale:** pasa a `2C.7` («sí») o directamente a `2C.8` («no»).
   - **Qué ocurre en detalle:** no basta que la búsqueda no haya convergido para activar el respaldo (por ejemplo, quedar limitado por ruido o sin presupuesto al certificar no lo pide, y un perfil $t_{SC}$ decreciente lo resuelve el propio `'crossing'` en modo no monótono determinista); sólo se activa si `'crossing'` agota el presupuesto antes de cerrar la búsqueda (barrido, cruce o valle) o ante una incompatibilidad excepcional de configuración.
   - **Paso a paso interno:**
     1. Comprueba `result.fallback_recommended`, `config.OPTIMIZER_FALLBACK not in (None, config.OPTIMIZER)` y la disponibilidad de presupuesto según las reglas de respaldo.
     2. Si se cumplen, entra en `2C.7`; en caso contrario salta directo a `2C.8`.

7. **`2C.7` Ejecución del respaldo (`OPTIMIZER_FALLBACK`) · 🟢 `[NUEVO]`**
   - **Entra:** el mismo `problem` con la caché ya poblada por la primera estrategia.
   - **Se define / calcula:** ejecuta `STRATEGIES[config.OPTIMIZER_FALLBACK]` aprovechando la caché para no repetir análisis ya evaluados y toma la mejor evaluación global de ambas.
   - **Sale:** los datos finales con `fallback_used = True` hacia `2C.8`.
   - **Qué ocurre en detalle:** el resultado siempre indica qué estrategia produjo el valor final y por qué se activó el respaldo, evitando respaldos silenciosos que ocultarían problemas del modelo o de la configuración.
   - **Paso a paso interno:**
     1. Llama a `STRATEGIES[config.OPTIMIZER_FALLBACK](problem, config)` reutilizando los resultados ya cacheados en `problem`.
     2. Compara el ganador del respaldo con el de la estrategia primaria según la regla única de selección y anota `fallback_used = True` junto con el motivo.

8. **`2C.8` Construcción de `OptimizationResult` · 🟢 `[NUEVO]`**
   - **Entra:** la mejor evaluación seleccionada, historial, brechas y contadores de `problem`.
   - **Se define / calcula:** empaqueta `x` (parámetro/longitud ganadora), `factor` (factor crítico acoplado $t_{CC}$), `factor_upper` (cota superior si hay margen $\eta$), `stop_reason` (motivo de parada), `scenario` (escenario detectado: cruce, valle, etc.), `gaps` (brechas de error) y contadores (`requests`: peticiones de la estrategia; `cache_hits`: aciertos de caché; `launches`: ejecuciones reales en Abaqus).
   - **Sale:** `OptimizationResult` hacia `exampleN.py` y la visualización (`Subesquema 2H`).
   - **Qué ocurre en detalle:** expone además los métodos `lengths()` y `factors()` para mantener compatibilidad directa con `CrackResults.show`, permitiendo marcar en la gráfica exactamente la candidata devuelta.
   - **Paso a paso interno:**
     1. Construye e instancia `OptimizationResult(...)` con todos los campos, la traza de evaluaciones y los contadores de `problem`.
     2. Devuelve el objeto `result` a `exampleN.py` (o a `modGrowth.py` / `modPhaseField.py`).

#### Diagrama (Subesquema 2C)

```mermaid
flowchart TD
    C1["2C.1 CachedObjective"] --> C2{"2C.2 STRATEGIES"}
    C2 -->|"'crossing'"| C3["2C.3 Recorte y barrido"]
    C3 --> C4["2C.4 Refinamiento y valles"]
    C2 -->|"'bayesian' / 'nested'"| C5["2C.5 'bayesian' / 'nested'"]
    C4 --> C6{"2C.6 ¿Pide respaldo?"}
    C5 --> C6
    C6 -->|"no"| C8["2C.8 OptimizationResult"]
    C6 -->|"sí"| C7["2C.7 OPTIMIZER_FALLBACK"]
    C7 --> C8

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    class C1,C2,C3,C4,C6,C7,C8 nuevo
    class C5 ampliado
```


#### Despachador y firma de `minimize_cc`

`modOptimization.py` gana un punto de entrada único, `minimize_cc`, y un registro de estrategias. `bayesian_optimization` **no se modifica**: la estrategia `'bayesian'` la llama tal cual, de modo que el respaldo es exactamente el optimizador actual.

```python
STRATEGIES = {}     # name -> function(problem, config) -> OptimizationResult


def minimize_cc(objective, bounds, config=None, stress_profile=None, trace_path=None, on_best=None):
    """Minimize the coupled factor with the strategy selected in the configuration.

    objective(x)    returns [t_CC, t_SC, t_EC] or ([t_CC, t_SC, t_EC], details); one cracked-model
                    analysis per call.
    bounds          (lo, hi) for one variable; [(lo1, hi1), (lo2, hi2), ...] for several.
    config          optional FFMConfig; None builds FFMConfig() from the flags of modConfig.
    stress_profile  optional; gives t_SC for any length without running the cracked model, the
                    range where it is finite, whether it is non-decreasing and the length resolution.
    trace_path      optional; JSON file rewritten after every evaluation.
    on_best         optional; called with each evaluation that becomes the best one so far, right
                    after its analysis, while its output database is still the one on disk.
    """
```

El objeto `problem` que recibe cada estrategia es el objetivo ya envuelto. Evalúa una candidata, con caché y presupuesto, y da los límites, el perfil de tensiones si lo hay, el presupuesto que queda y las evaluaciones hechas. La estrategia no ve Abaqus, la traza ni el respaldo. Para búsquedas con varios parámetros (`'nested'` en Fase 2), `minimize_cc` admite la extensión retrocompatible descrita en [04](04-fase2-generalizacion.md#93-optimización-con-varios-parámetros) (`family`/`stress_evaluator` y `param_types`).

#### Reglas de respaldo y presupuesto

Cada estrategia dice en su resultado si otra debe continuar, con un campo propio. Que la búsqueda no haya convergido no basta para lanzar el respaldo. Para `'crossing'` se detalla en la [Fase 1](03-fase1-optimizacion.md), apartado 7.4: lo pide si agota el presupuesto antes de terminar la búsqueda —es decir, en el barrido, al refinar el cruce o al refinar un valle— o si no es aplicable por falta de configuración/perfil necesario (cuando $t_{SC}$ decrece, como en el criterio promediado `'average'`, `'crossing'` cambia automáticamente a su modo no monótono determinista sin necesidad de salir). Un resultado limitado por el ruido no pide respaldo. Tampoco quedarse sin presupuesto con el cruce ya refinado, en la sonda de pendiente o al certificar. La estrategia no detecta por sí sola que haya varios cruces: informa de una brecha que acota su efecto. Un job de Abaqus que no termina tampoco activa el respaldo: es un error del análisis y se propaga.

El resultado siempre dice **qué estrategia produjo el valor y por qué**. Un respaldo silencioso ocultaría problemas.

**Coste del respaldo.** Se ejecuta un solo respaldo. `bayesian_optimization` no se puede arrancar con puntos ya evaluados sin modificarla: sortea sus puntos iniciales y elige los siguientes en su propia rejilla. Por eso, cuando el respaldo es `'bayesian'` en una búsqueda 1D de primer nivel, tiene presupuesto propio, el de `BAYESIAN_INITIAL_POINTS` y `BAYESIAN_ITERATIONS`: en el peor caso esa optimización cuesta `MAX_EVALUATIONS` más esos 15 análisis (la caché evita repetir longitudes ya calculadas). En cambio, dentro de `'nested'` (Fase 2), `MAX_EVALUATIONS` es el tope global y el respaldo `'bayesian'` interior sólo se lanza si su cuota fija cabe en el presupuesto restante. Si el respaldo fuera `'crossing'`, comparte siempre el presupuesto `MAX_EVALUATIONS` (si no queda presupuesto, no se ejecuta y el resultado parcial lo dice). Para seguir basta repetir con un presupuesto mayor: la caché devuelve sin coste lo ya evaluado. El resultado final es la mejor evaluación de las dos estrategias, y el número total de análisis queda registrado. El intervalo y las brechas son los de la estrategia que los calculó: no pasan a certificar un punto que encontró la otra.

#### Contratos de datos de optimización

```mermaid
classDiagram
    class FFMConfig {
        +OPTIMIZER
        +OPTIMIZER_FALLBACK
        +MAX_EVALUATIONS
        +as_dict()
    }
    class Evaluation {
        +x
        +t_cc
        +t_sc
        +t_ec
        +status
        +details
    }
    class OptimizationResult {
        +x
        +factor
        +factor_upper
        +winner
        +best_observed
        +evaluations
        +strategy
        +fallback_used
        +fallback_recommended
        +converged
        +stop_reason
        +phase
        +scenario
        +pending
        +search_bounds
        +effective_bounds
        +bracket
        +gaps
        +requests
        +cache_hits
        +launches
        +message
        +lengths()
        +factors()
    }
    class CachedObjective {
        +evaluate(x)
        +bounds
        +stress_profile
        +budget_left
        +evaluations
        +trace_path
    }
    OptimizationResult "1" o-- "many" Evaluation
    CachedObjective ..> Evaluation : crea
    FFMConfig ..> CachedObjective : configura
```

| Contrato | Decisión | Motivo |
|---|---|---|
| Función objetivo | Devuelve `[t_CC, t_SC, t_EC]`, como hoy, o el par formado por esa lista y un diccionario de detalles. El envoltorio acepta las dos formas y entrega a `bayesian_optimization` sólo la lista | Compatibilidad con los ejemplos y con `bayesian_optimization`. Si los detalles se quedaran dentro de la función objetivo, el envoltorio no podría guardarlos |
| Detalles opcionales | `Evaluation.details` es un diccionario libre: `RE` con su signo, `DE`, longitud medida, nombre del job, tiempo y estado del análisis | Las fases siguientes añaden datos sin cambiar firmas |
| Estado de la búsqueda | Además de `converged`: el escenario, el motivo de parada, la fase, si procede el respaldo, qué quedó pendiente y cuál es la evaluación devuelta. Tabla «Resultado de una búsqueda» | Un solo indicador no distingue «cruce refinado sin comprobar el valle» de «presupuesto agotado al refinar» ni de «resolución insuficiente», y de eso depende lanzar o no el respaldo |
| Problema que recibe una estrategia | El objetivo envuelto: evalúa una candidata con caché y presupuesto, y da los límites, el perfil de tensiones si lo hay, el presupuesto que queda y las evaluaciones hechas | La estrategia no conoce Abaqus ni la traza, y se puede probar con una función cualquiera |
| Brechas | Opcionales. Cada una lleva su cota inferior, su tramo, su hipótesis y la estrategia que la calculó, y se refiere a la cota superior de la candidata devuelta | Una brecha de `'crossing'` no vale para un punto que encontró el respaldo, ni la de un punto para otro |
| Sin candidato | Si ninguna evaluación tiene valor finito, `x` y `factor` son `None` | Una carga infinita con una longitud al lado parecería una solución |
| Resultado | `lengths()` y `factors()` devuelven las listas que ya espera `CrackResults.show` | En la Fase 1 se conservan las listas y se añade la opción de marcar la candidata devuelta. Las fases 2 a 4 amplían los campos y las figuras |
| Ruta de la traza | Argumento `trace_path` de `minimize_cc`. Sin él, la traza queda sólo en el resultado | El optimizador no conoce `outRoute`: se la da el ejemplo |
| ODB de la mejor evaluación | Lo decide `minimize_cc`. El envoltorio lleva la cuenta de la mejor evaluación y avisa por `on_best` en cuanto una pasa a serlo; el ejemplo guarda entonces el ODB | Una sola regla para todas las estrategias y para el respaldo, también con empates y con margen de ruido. Ver «Visualización» |
| Generador aleatorio | La estrategia `'bayesian'` guarda el estado del generador global, fija la semilla, llama y lo restaura al terminar, también si hay un error | `bayesian_optimization` sortea con el generador global de `random`. El resto de la sesión de Abaqus/CAE no debe notarlo |
| Valores no finitos | Las estrategias nuevas los registran y no los pasan a sus modelos. La estrategia `'bayesian'` no puede filtrarlos sin modificar el optimizador actual | El optimizador actual no filtra lo que recibe. Ver «Valores no finitos y respaldo» |

#### Resultado de una búsqueda

Lo que lleva `OptimizationResult`. Los nombres y las cadenas son una propuesta; lo que se fija es qué información viaja y que el respaldo depende de un campo propio.

| Campo | Contenido |
|---|---|
| `x`, `factor` | La candidata devuelta y su factor acoplado observado. Los dos valen `None` si ninguna evaluación tiene valor finito |
| `factor_upper` | Cota superior del factor de esa candidata. Coincide con `factor` si no hay margen de ruido |
| `winner`, `best_observed` | Posición, en `evaluations`, de la evaluación devuelta y de la de menor factor observado. Se usa el mismo desempate al ordenar ambos resultados. El margen de ruido puede hacer que difieran |
| `evaluations` | Las evaluaciones, en orden |
| `strategy`, `fallback_used` | Qué estrategia produjo la candidata devuelta y si se ejecutó el respaldo |
| `converged` | `True` sólo si la búsqueda terminó y alcanzó una de sus tolerancias: equivale a `stop_reason == 'tolerance'` |
| `stop_reason` | Por qué se paró: `'tolerance'`, `'budget'`, `'noise'`, `'numerical_limit'`, `'certificate_open'`, `'not_applicable'`, `'inadmissible_path'` o `'no_finite_candidate'` |
| `phase` | En qué fase se paró. En `'crossing'`: `'input'`, `'sweep'`, `'crossing'`, `'slope_probe'`, `'valley'`, `'certificate'` o `'end'` |
| `scenario` | Qué indica la candidata devuelta. En `'crossing'`: `'crossing'`, `'energy_valley'`, `'no_crossing'`, `'lower_end'` o `'undetermined'`. `None` si no hay candidata |
| `fallback_recommended` | `True` si otra estrategia debería continuar. Es lo único que mira `minimize_cc` para lanzar el respaldo |
| `pending` | Lo que quedó sin comprobar: `'valley'`, `'certificate'` |
| `search_bounds`, `effective_bounds` | Los límites pedidos y los límites en los que se buscó, que son menores si parte del intervalo no es admisible |
| `bracket` | En una variable, el cruce: sus dos extremos, los dos con los que empezó el refinamiento y cómo se cerró |
| `gaps` | Las brechas. Cada una lleva su cota inferior, el tramo en el que vale, su hipótesis y la estrategia que la calculó, y se refiere a `factor_upper` |
| `requests`, `cache_hits`, `launches` | Peticiones de la estrategia, aciertos de caché y análisis lanzados, incluidos los fallidos y los del respaldo |
| `message` | Texto para quien lanza el cálculo |

Los motivos de parada, las fases y los escenarios de `'crossing'` son los de la [Fase 1](03-fase1-optimizacion.md), apartados 7.2 y 7.4, y los del prototipo del [Anexo A](anexos/A-benchmark-semianalitico.md), que los escribe en español.

#### Valores no finitos y respaldo

`bayesian_optimization` ajusta sus modelos con los valores tal como los devuelve el objetivo. Un factor no finito lo estropea. Hoy `evaluate_stress_criterion` lo devuelve cuando todo el camino está comprimido; con el arreglo de F0-T1, siempre que el camino entre en compresión. El envoltorio no puede evitarlo sin cambiar la función, así que no se promete:

- Si se ha dado el perfil de tensiones, antes de llamarla el intervalo se recorta a la zona donde $t_{SC}$ es finito, que se conoce sin lanzar análisis. Con el criterio puntual esa zona es un tramo inicial del intervalo. Con un criterio que no garantice que $t_{SC}$ no decrece, se toma el menor intervalo que contiene los puntos finitos del perfil, y los huecos que queden dentro se tratan como dice el punto siguiente. Sin perfil no se recorta nada. El recorte no evita un factor energético infinito, que sólo se conoce al evaluar.
- Si el objetivo devuelve un valor no finito, el envoltorio lo registra y conserva el comportamiento del optimizador actual. Si la llamada acaba o falla por ese valor, el resultado queda como parcial y conserva la mejor candidata finita disponible. Los demás errores de evaluación siguen el tratamiento de la tabla de parada de la Fase 1.
- Una estrategia nueva que falle por valores no finitos no activa el respaldo.

Si en el futuro se quisiera un respaldo bayesiano robusto frente a estos casos, corresponde a la ampliación futura `'bayesian_composite'` (fuera del núcleo de 2 estrategias de la Fase 1).
---

### Subesquema 2D [OBJETIVO] — Geometría de grieta: `src/modCrackGeometry.py`

#### Paso a paso bloque a bloque (Subesquema 2D · 3 bloques)

1. **`2D.1` Parámetros de diseño · 🟢 `[NUEVO]`**
   - **Entra:** el vector candidato `x` generado por `minimize_cc` (de longitud `L` en 1D, o `(θ, L)`, `(s, θ, L)` o longitud de arco `s` en Fases 2–4).
   - **Se define / calcula:** valida forma, dimensión y límites frente a la familia configurada (`CrackFamily`).
   - **Sale:** los parámetros validados listos para construir la geometría de grieta.
   - **Qué ocurre en detalle:** este bloque de validación y normalización multiparámetro no existe en el código actual (donde `example2.py` pasa un escalar `L` directamente sin comprobar familia ni límites dependientes); permite pasar de una única variable en 1D a búsquedas multiparámetro sin cambiar la interfaz de `minimize_cc`.
   - **Paso a paso interno:**
     1. Comprueba que la longitud del vector `x` coincide con el número de parámetros esperados por la `CrackFamily`.
     2. Verifica que cada componente de `x` cae dentro de sus límites admisibles (incluyendo límites dependientes como `[l_min(ext), l_max(ext)]` cuando varía el ángulo o la posición inicial).

2. **`2D.2` Traducción geométrica (`CrackFamily`) · 🟢 `[NUEVO]`**
   - **Entra:** el vector de parámetros `x` validado y la familia seleccionada (`CrackFamily`: rayo desde punto/contorno, par simétrico, múltiples grietas o prefijo de polilínea).
   - **Se define / calcula:** declara tipos (`'angle'`, `'position'`, `'length'`), límites `[l_min(ext), l_max(ext)]` y traduce los parámetros a tuplas `(p1, p2, seg_type)` (punto inicial, punto final y tipo de tramo `'consolidated'` o `'candidate'`).
   - **Sale:** la lista estructurada de segmentos candidatos (y límites dependientes si `'nested'` los pide).
   - **Qué ocurre en detalle:** gracias a esta capa, el optimizador no necesita saber geometría: para él todo es un vector numérico `x`, mientras `CrackFamily` se encarga de construir un rayo desde un punto, un par simétrico, múltiples grietas o un prefijo de polilínea curva.
   - **Paso a paso interno:**
     1. `CrackFamily` evalúa las fórmulas geométricas correspondientes a `x` (por ejemplo `p2 = p1 + L * (cos θ, sin θ, 0)` o interpolación por arco $s$ sobre $\Gamma(s)$).
     2. Genera la lista de tuplas `(p1, p2, seg_type)` para todos los tramos activos.

3. **`2D.3` Construcción y consolidación (`FFM_Crack`) · 🟠 `[AMPLIADO]`**
   - **Entra:** los segmentos generados en `2D.2` (o `coordinates` directas en llamadas clásicas `[p1, p2]`).
   - **Se define / calcula:** **🟢 *(nuevo)*** separa los tramos ya existentes (`consolidated`) de los tramos candidatos nuevos (`candidates`) y expone **🟢 *(nuevo)*** `consolidate()` para mover tramos validados de `candidates` a `consolidated`.
   - **Sale:** un objeto `FFM_Crack` listo para `src/FFMcracking.py` (`Subesquema 2E`).
   - **Qué ocurre en detalle:** adopta el diseño limpio de la grieta dividida en tramos consolidados y candidatos (imprescindible para múltiples grietas y crecimiento incremental en Fase 3), manteniendo retrocompatibilidad total con `FFM_Crack([p1, p2])` de los ejemplos originales.
   - **Paso a paso interno:**
     1. Construye `FFM_Crack` almacenando `consolidated` (tramos consolidados previos, vacía en iniciación) y `candidates` (tramos candidatos a evaluar).
     2. **🟢 *(nuevo)*** En Fase 3, al llamar a `consolidate()`, traslada los tramos aceptados de `candidates` a `consolidated` y vacía `candidates`.

#### Diagrama (Subesquema 2D)

```mermaid
flowchart TD
    D1["2D.1 Parámetros de diseño x"] --> D2["2D.2 CrackFamily (traducción a tramos)"]
    D2 --> D3["2D.3 FFM_Crack (consolidated / candidates)"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    class D1,D2 nuevo
    class D3 ampliado
```


#### Contratos geométricos y de diseño

| Contrato | Decisión | Motivo |
|---|---|---|
| Problema físico | Una evaluación se identifica por el estado de referencia, la familia de grietas y todos sus parámetros, no por una longitud | La misma longitud en otro ángulo, en otra polilínea o después de consolidar un avance es otra grieta |
| Variable de diseño | Un número en 1D; una secuencia en varios parámetros. Los límites siguen la misma forma: `(lo, hi)` o una lista de pares | El issue #7 pide no limitar el número de variables |
---

### Subesquema 2E [OBJETIVO] — Núcleo Abaqus: `src/FFMcracking.py`

#### Paso a paso bloque a bloque (Subesquema 2E · 5 bloques)

1. **`2E.1` Arranque sin grieta (`ensure_uncracked_job` + `stress_profile`) · 🟢 `[NUEVO]`**
   - **Entra:** `OriginalModel` (`FFM_InputModel`), extremos del camino candidato máximo (`p1`, `p2_max`) y `config` (`FFMConfig`).
   - **Se define / calcula:** valida el `-EC-without.odb` mediante huella SHA-256 del `.inp` (ejecutándolo en doble precisión si falta o cambió) y extrae una sola vez las tensiones globales a lo largo del tramo máximo para construir `stress_profile`.
   - **Sale:** el ODB sano validado en disco y el objeto `stress_profile` (con $t_{SC}(L)$, `is_nondecreasing` y rango finito donde $\sigma_{nn} > 0$).
   - **Qué ocurre en detalle:** resuelve dos problemas del código actual: permite conocer toda la rama tensional $t_{SC}(L)$ antes de lanzar ningún análisis con grieta, y garantiza una sola fuente de verdad para que la estrategia de búsqueda y `Compute_crit_factor_FFM` no muestreen $t_{SC}$ dos veces.
   - **Paso a paso interno:**
     1. `ensure_uncracked_job(OriginalModel, config)` comprueba la huella SHA-256 del `.inp` y lanza `-EC-without` en doble precisión si es necesario.
     2. `stress_profile(...)` abre `-EC-without.odb` una única vez, extrae las tensiones del tramo máximo y precalcula $t_{SC}(L)$, `is_nondecreasing` y su intervalo finito.

2. **`2E.2` Simulación candidata aislada en Abaqus · 🟠 `[AMPLIADO]`**
   - **Entra:** `FFM_Crack` (`consolidated` + `candidates`), `OriginalModel` (o **🟢 *(nuevo)*** referencia consolidada en Fase 3) y **🟢 *(nuevo)*** `config` (`FFMConfig`).
   - **Se define / calcula:** inserta la grieta XFEM (restringiendo el dominio **🟢 *(nuevo)*** a elementos sólidos compatibles y corrigiendo el bug multi-instancia), lanza el job candidato **🟢 *(nuevo)*** con nombre aislado y verifica su terminación en `.sta`.
   - **Sale:** el ODB agrietado verificado (abierto bajo `try/finally` garantizando el cierre y restaurando `os.chdir` **🟢 *(nuevo)***).
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** separar nombres de job por papel (sano, referencia consolidada y candidata) evita borrar referencias en Fase 3, y verificar `.sta` + cerrar siempre bajo `try/finally` evita factores erróneos o bloqueos `.lck` si un job falla.
   - **Paso a paso interno:**
     1. Prepara el modelo en `mdb`, añade `MaxpsDamageInitiation(maxsigma)` y `DamageEvolution(maxd)` para mantener XFEM como corte elástico lineal sin daño, e inserta todos los tramos de `FFM_Crack` en el dominio sólido compatible.
     2. **🟢 *(nuevo)*** Lanza el job candidato con nombre aislado, comprueba su estado de finalización en `.sta`/Abaqus y abre el ODB bajo `try/finally` restaurando siempre `os.chdir`.

3. **`2E.3` Extracción global, rotación 2D y nodos `(instancia, etiqueta)` · 🟠 `[AMPLIADO]`**
   - **Entra:** el ODB de referencia (o `stress_profile`), el ODB agrietado y los tramos de `FFM_Crack.candidates`.
   - **Se define / calcula:** extrae las tensiones globales cartesianas del estado de referencia **🟢 *(nuevo)*** una sola vez y las rota con `numpy` a la normal de cada tramo; lee desplazamientos y fuerzas `(U, RF, NFORC)` en los nodos de contorno **🟢 *(nuevo)*** identificados por `(instancia, etiqueta)` en doble precisión.
   - **Sale:** las tensiones locales rotadas por tramo (`[stt, snn, stn]`) y los vectores de contorno `(U1, F1)` y `(U2, F2)` hacia `2E.4` y `Subesquema 2F`.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** rotar las tensiones globales en `numpy` evita depender de `CSYS-1` en el visor de Abaqus y funciona de forma uniforme para grietas inclinadas, múltiples o polilíneas de varios tramos; además, identificar nodos por `(instancia, etiqueta)` corrige la mezcla de etiquetas en ensamblajes multi-instancia (F0-T4).
   - **Paso a paso interno:**
     1. **🟢 *(nuevo)*** Toma las tensiones globales (del `stress_profile` si ya existen) y aplica la matriz de rotación 2D en `numpy` según el ángulo de cada tramo en `candidates`.
     2. Recopila los nodos con carga o desplazamiento impuesto y extrae `U`, `RF` y `NFORC` en doble precisión indexados por el par físico `(instancia, etiqueta)`.

4. **`2E.4` Energía liberada y disipada (`evaluate_RE`, `evaluate_DE`) · 🟠 `[AMPLIADO]`**
   - **Entra:** los vectores de contorno `(U1, F1)` y `(U2, F2)` y **🟢 *(nuevo)*** los tramos de `FFM_Crack.candidates`.
   - **Se define / calcula:** `evaluate_DE` **🟢 *(nuevo)*** mide únicamente los tramos candidatos (ignorando los consolidados); `evaluate_RE` calcula Betti **🟢 *(nuevo)*** con su signo sobre nodos `(instancia, etiqueta)` (lanzando `NegativeEnergyError` si $RE < -\varepsilon_{RE} T$, donde $\varepsilon_{RE}$ es la tolerancia numérica y $T$ la escala de trabajo del contorno).
   - **Sale:** `RE` con signo (energía potencial elástica liberada) y `DE` (energía superficial disipada) hacia `Subesquema 2F`.
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** dejar de tomar el valor absoluto en `DE / RE` evita que una energía liberada negativa por un error del modelo produzca un factor positivo falso. Si $|RE| \le \varepsilon_{RE} T$, la energía liberada no se distingue de cero y se asigna $t_{EC} = \infty$.
   - **Paso a paso interno:**
     1. `evaluate_DE` **🟢 *(nuevo)*** suma las longitudes efectivas de `FFM_Crack.candidates` dentro del sólido y las multiplica por la tenacidad aplicable.
     2. `evaluate_RE` **🟢 *(nuevo)*** evalúa Betti con signo y compara frente a $\varepsilon_{RE} T$: lanza `NegativeEnergyError` si es claramente negativa o la marca como nula si $|RE| \le \varepsilon_{RE} T$.

5. **`2E.5` Cierre y retorno con `details` · 🟠 `[AMPLIADO]`**
   - **Entra:** los factores `[t_CC, t_SC, t_EC]` devueltos por `src/modCriteria.py` (`Subesquema 2F`) y las magnitudes medidas en `2E.2`–`2E.4`.
   - **Se define / calcula:** cierra todos los ODB y `mdb` garantizado por `try/finally` **🟢 *(nuevo)*** y rellena el diccionario **🟢 *(nuevo)*** `details` (`RE`, `DE`, longitud medida, `status` y tiempo de ejecución).
   - **Sale:** `[t_CC, t_SC, t_EC]` y **🟢 *(nuevo)*** `details` hacia `minimize_cc` (`Subesquema 2C`).
   - **Qué ocurre en detalle:** mantiene la firma de retorno de tres factores compatible con los ejemplos existentes, pero **🟢 *(nuevo)*** añade `details` para que la traza JSON y las cotas por celdas de `'crossing'` conozcan $RE$, $DE$ y la longitud efectiva medida.
   - **Paso a paso interno:**
     1. Cierra `odbECwith`, `odbECwithout` y `mdb` en el bloque `finally`.
     2. **🟢 *(nuevo)*** Rellena `details` con las magnitudes escalares de energía, longitud y diagnóstico, y devuelve `[t_CC, t_SC, t_EC]`.

#### Diagrama (Subesquema 2E)

```mermaid
flowchart TD
    E1["2E.1 ensure_uncracked_job + stress_profile"] --> E2["2E.2 Job candidato aislado + verificación .sta"]
    E2 --> E3["2E.3 Extracción global, rotación numpy y (instancia, etiqueta)"]
    E3 --> E4["2E.4 evaluate_RE (con signo) y evaluate_DE"]
    E4 --> E5["2E.5 Cierre try/finally y retorno + details"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    class E1 nuevo
    class E2,E3,E4,E5 ampliado
```


#### Contratos del núcleo y confirmación previa

Cuatro piezas de este ejemplo no existen hoy y tocan el núcleo. Las cuatro **requieren confirmación** de Israel:

| Pieza | Por qué hace falta |
|---|---|
| `ensure_uncracked_job` | Hoy el análisis sin grieta sólo se crea dentro de `Compute_crit_factor_FFM`, que a continuación lanza uno con grieta. En una carpeta limpia no hay de dónde leer el perfil de tensiones antes de la primera evaluación. La función resuelve el análisis sin grieta, o valida el que haya, y no lanza ninguno con grieta. `Compute_crit_factor_FFM` pasa a llamarla |
| `stress_profile` y el argumento `stress_profile=` | Una sola fuente para $t_{SC}$. Si la estrategia usa un perfil y la función objetivo vuelve a muestrear el camino con sus 100 puntos, hay dos valores de $t_{SC}$ para la misma longitud. Con el argumento, la función objetivo devuelve el $t_{SC}$ del perfil y no vuelve a leer las tensiones |
| El argumento `config=` | `PATH_POINTS`, `STRESS_CRITERION`, `ENERGY_CHECK` y `CRACKS_PER_MODEL` actúan dentro del núcleo. Sin el argumento no les llegan |
| El argumento `details=` | La función sigue devolviendo tres factores. Si recibe un diccionario, lo rellena con la energía liberada con su signo, la disipada, la longitud medida y el estado del análisis. Sin ellos no se pueden comprobar el signo de la energía ni la cota por celdas |

Sin esos argumentos, `Compute_crit_factor_FFM` se comporta como hoy. Los nombres son una propuesta.

| Contrato | Decisión | Motivo |
|---|---|---|
| Energía con signo | El núcleo deja de tomar el valor absoluto de $DE/RE$. Sea $T$ la suma de los valores absolutos de los términos de la fórmula de Betti y $\varepsilon_{RE}$ una tolerancia relativa. Si $RE\gt\varepsilon_{RE}T$, calcula el factor. Si $\lvert RE\rvert\le\varepsilon_{RE}T$, la energía liberada no se distingue de cero: factor energético infinito y aviso con el valor. Si $RE\lt-\varepsilon_{RE}T$, error de evaluación mediante una subclase dedicada (`NegativeEnergyError`, opcionalmente con `details` parciales) para que `minimize_cc` lo distinga de un fallo del solver: con carga proporcional y caras libres la energía liberada no puede ser negativa. $\varepsilon_{RE}$ se fija tras F1-T1, con el ruido medido en las grietas más cortas; propuesta de partida, $10^{-8}$. Se implanta en F1-T3 | Hoy una energía liberada negativa da un factor positivo que pasa cualquier comprobación. Sin umbral, devolver infinito taparía un fallo real del modelo como si fuera falta de energía liberada |
| Factor tensional | Una sola fuente. Si se da el perfil, la estrategia y la función objetivo usan el mismo $t_{SC}$: `Compute_crit_factor_FFM` lo toma del perfil | Con dos muestreos distintos, la cota de `'crossing'`, el $t_{CC}$ de la traza y el que recibe `save_if_best` pueden no coincidir |
| Perfil de tensiones | Un objeto con el origen y la dirección del camino, las abscisas y las tensiones leídas, el tramo en el que el factor es finito, si está garantizado que no decrece, las cuerdas de los elementos que corta el camino y la resolución en longitud, y con una función que da $t_{SC}$ para una longitud (admitiendo tolerancia numérica en los extremos `0` y $l_{\max}$, p. ej. $\sim 10^{-5}\,l_{\max}$, para separar el redondeo de precisión simple de `TRUE_DISTANCE` de una salida real de malla). Con él, `Compute_crit_factor_FFM` comprueba que la grieta candidata sale de ese origen y sigue esa dirección, y calcula su longitud sobre el perfil; si no está sobre él o supera los extremos más allá de esa tolerancia, error | Una función que sólo devuelve $t_{SC}(x)$ no deja comprobar la monotonía sobre los puntos leídos, ni recortar el intervalo, ni fijar la tolerancia en longitud. La función objetivo recibe una grieta con coordenadas, no una longitud |
| Configuración en el núcleo | Argumento opcional `config` de `Compute_crit_factor_FFM`. Con `None` usa los valores de hoy | Cuatro banderas actúan dentro del núcleo |

#### Jobs y archivos de trabajo

Tres costumbres del código actual que hay que cambiar antes de la Fase 3 y de cualquier evaluación en paralelo:

| Hoy | Problema | Propuesta |
|---|---|---|
| Antes de cada análisis con grieta se borra todo archivo cuyo nombre contenga `with.` | En la Fase 3 el estado de referencia también tiene grieta, y un nombre parecido se borraría. Dos evaluaciones a la vez se pisarían | Un nombre de job por papel: sin grieta, referencia con la grieta consolidada y candidata. Borrado por nombre exacto del job, no por subcadena |
| `os.chdir` a la carpeta de salida, sin volver | El llamante se queda en otra carpeta. Con una ruta relativa, la segunda llamada falla | Convertir las rutas de entrada a absolutas antes del primer cambio de carpeta. Guardar la carpeta de partida y restaurarla con `try/finally` |
| El nombre del modelo se obtiene quitando los cuatro últimos caracteres del archivo | Falla con una extensión de otra longitud | `os.path.splitext` |
| Tras `waitForCompletion` se abre el ODB sin más | Esa llamada no devuelve nada ni lanza un error si el análisis falla. Un ODB a medias se lee como si estuviera completo y da un resultado erróneo sin aviso | Comprobar, para los dos análisis, que terminaron bien: el estado del job y, en ejecución sin interfaz, la línea final del archivo `.sta`. Comprobar además que el último frame del paso llega al final del paso. Si no, error con el nombre del job |
| El archivo de entrada se importa entero en cada evaluación | Tiempo fijo por candidata, que crece con la malla | Medirlo en F0-T2. Si pesa, conservar el modelo base en memoria y copiarlo para cada candidata |
---

### Subesquema 2F [OBJETIVO] — Criterios intercambiables: `src/modCriteria.py`

#### Paso a paso bloque a bloque (Subesquema 2F · 3 bloques)

1. **`2F.1` Criterio tensional (`STRESS_CRITERION`) · 🟢 `[NUEVO]`**
   - **Entra:** las tensiones locales rotadas (`stt`, `snn`, `stn`), propiedades de resistencia (`sigmac`, `tauc`) y `config.STRESS_CRITERION` (`'point'`, `'average'` o `'quadratic'`).
   - **Se define / calcula:** evalúa la variante tensional seleccionada y verifica admisibilidad (exigiendo $\sigma_{nn} > 0$ donde corresponda).
   - **Sale:** el factor tensional `t_SC` hacia `2F.3`.
   - **Qué ocurre en detalle:** mientras `'point'` y `'quadratic'` garantizan por construcción que $t_{SC}$ no decrece al alargar la grieta, el criterio medio `'average'` puede decrecer localmente; el perfil avisa de esa propiedad para que `minimize_cc` sepa si puede podar con `'crossing'` o debe usar respaldo.
   - **Paso a paso interno:**
     1. Selecciona la ley según `config.STRESS_CRITERION`: puntual ($\min \sigma_{nn} > 0$), promediada ($\bar{\sigma}_{nn}(l)$ sobre el tramo) o cuadrática de modo mixto (combinando $\sigma_{nn}/\sigma_c$ y $\sigma_{nt}/\tau_c$).
     2. Calcula y devuelve `t_SC` (o `float('inf')` si el tramo no es admisible a carga positiva).

2. **`2F.2` Criterio energético (`ENERGY_CHECK`, $G_c(\psi)$) · 🟢 `[NUEVO]`**
   - **Entra:** `RE` con signo, `DE`, propiedades de tenacidad (`Gc1`, `Gc2`), `config.ENERGY_CHECK` y métricas energéticas globales (`ALLSE`, `ALLAE`).
   - **Se define / calcula:** calcula $t_{EC} = \sqrt{DE / RE}$ (si $RE > 0$; si no, `float('inf')`), ejecuta la comprobación cruzada con `ALLSE` (energía de deformación elástica total, condicionada a `ALLAE`, energía artificial de reloj de arena) si `ENERGY_CHECK=True` y, como ampliación, soporta tenacidad por modo $G_c(\psi)$ (función de la mixticidad de modo $\psi$).
   - **Sale:** el factor energético `t_EC` y métricas de energía hacia `2F.3`.
   - **Qué ocurre en detalle:** concentra toda la evaluación energética en un módulo independiente, dejando `FFMcracking.py` enfocado únicamente en interactuar con Abaqus y extraer los campos físicos.
   - **Paso a paso interno:**
     1. Si `RE > 0`, calcula $t_{EC} = \sqrt{DE / RE}$; si `RE` es indistinguible de cero, devuelve `float('inf')`.
     2. Si `config.ENERGY_CHECK=True`, contrasta `RE` con la variación de `ALLSE` (comprobando `ALLAE`) y anota la discrepancia en las métricas.

3. **`2F.3` Acoplamiento (`t_CC = max(t_SC, t_EC)`) · 🟢 `[NUEVO]`**
   - **Entra:** `t_SC` (de `2F.1`), `t_EC` (de `2F.2`) y métricas de energía.
   - **Se define / calcula:** combina ambos criterios exigiendo cumplimiento simultáneo: `t_CC = max(t_SC, t_EC)`.
   - **Sale:** `[t_CC, t_SC, t_EC]` y métricas hacia `2E.5` / `minimize_cc`.
   - **Qué ocurre en detalle:** desacopla la ley física del criterio del resto del código, permitiendo cambiar de criterio tensional o energético con una sola bandera de `FFMConfig`.
   - **Paso a paso interno:**
     1. Calcula `t_CC = max(t_SC, t_EC)`.
     2. Devuelve la terna `[t_CC, t_SC, t_EC]` junto con las métricas de diagnóstico.

#### Diagrama (Subesquema 2F)

```mermaid
flowchart TD
    F1["2F.1 Criterio tensional (point/average/quadratic)"] --> F3["2F.3 t_CC = max(t_SC, t_EC)"]
    F2["2F.2 Criterio energético (ENERGY_CHECK, Gc(ψ))"] --> F3

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    class F1,F2,F3 nuevo
```

---

### Subesquema 2G [OBJETIVO] — Crecimiento incremental: `src/modGrowth.py` (Fase 3 · tras FFMcracking)

#### Paso a paso bloque a bloque (Subesquema 2G · 7 bloques)

1. **`2G.1` Arranque de `modGrowth.py` · 🟢 `[NUEVO]`**
   - **Entra:** la grieta inicial $\Gamma$ (tramos iniciales ya iniciados tras FFMcracking) y el control de carga inicial $t = t_c$ (nivel de carga actual).
   - **Se define / calcula:** inicializa la historia de crecimiento (`history`) y fija la grieta actual de referencia como consolidada.
   - **Sale:** la configuración del primer paso de propagación hacia `2G.2`.
   - **Qué ocurre en detalle:** marca el paso de la iniciación (Fases 1–2) a la propagación incremental (Fase 3), manteniendo el control de carga actual $t$ para comprobar si la grieta recién nacida es estable o sigue propagándose.
   - **Paso a paso interno:**
     1. Crea la lista de episodios `history` con el estado inicial `(Γ, t_c)` y fija `t = t_c` como nivel de carga de control vigente.
     2. Marca los tramos de $\Gamma$ como `consolidated` (grieta previa existente) para el primer paso incremental.

2. **`2G.2` Referencia agrietada e incrementos candidatos · 🟢 `[NUEVO]`**
   - **Entra:** la grieta actual consolidada y los límites `GROWTH_MIN_INCREMENT` (incremento mínimo resoluble, $\sim 3h$ donde $h$ es el tamaño de elemento) y `GROWTH_MAX_INCREMENT` (tope hasta el ligamento restante).
   - **Se define / calcula:** resuelve el modelo con la grieta actual a carga unitaria (job separado `-ref`) y genera los incrementos candidatos $(\Delta a, \theta)$ (avance $\Delta a$ y orientación $\theta$).
   - **Sale:** el estado de referencia agrietado y el intervalo de búsqueda de $\Delta a \in [\text{GROWTH\_MIN\_INCREMENT}, \text{GROWTH\_MAX\_INCREMENT}]$.
   - **Qué ocurre en detalle:** se excluyen los 1–2 elementos adyacentes a la punta XFEM al leer tensiones (donde no hay enriquecimiento singular de punta y existe ruido numérico) y se garantiza que el job de referencia agrietado tenga un nombre distinto del de las candidatas para no borrarse.
   - **Paso a paso interno:**
     1. Lanza (o reutiliza) el job de referencia con la grieta `consolidated` en un nombre de archivo aislado (`-ref`) y extrae su perfil de tensiones descartando la zona de ruido de 1–2 elementos junto a la punta.
     2. Construye el intervalo admisible de incrementos $[\Delta a_{\min}, \Delta a_{\max}]$ respetando `GROWTH_MIN_INCREMENT` y la distancia libre hasta el contorno (`GROWTH_MAX_INCREMENT`).

3. **`2G.3` Dos umbrales: $t^\star$ y Griffith $t_G$ · 🟢 `[NUEVO]`**
   - **Entra:** el estado de referencia agrietado y los incrementos candidatos $(\Delta a, \theta)$.
   - **Se define / calcula:** `minimize_cc` halla el mejor incremento resuelto $(\Delta a^\star, t^\star)$ usando Betti entre dos estados con grieta; por separado se estima el umbral de Griffith $t_G = \sqrt{G_c / G}$ extrapolando la tasa de liberación de energía $G \approx 2 G_{\text{inc}}(\Delta a) - G_{\text{inc}}(2\Delta a)$ (a partir de incrementos incrementales $G_{\text{inc}}$).
   - **Sale:** los dos umbrales $t^\star$ (carga mínima para un salto finito resuelto) y $t_G$ (carga crítica de propagación continua de Griffith) hacia la regla de decisión.
   - **Qué ocurre en detalle:** combinar ambos umbrales permite capturar la dualidad física del criterio acoplado: cuando la grieta ya existe y puede avanzar de forma continua, recupera el criterio clásico de Griffith ($t_G$); cuando la tensión bloquea el avance infinitesimal, predice un nuevo salto finito ($t^\star$).
   - **Paso a paso interno:**
     1. Ejecuta `minimize_cc` sobre $\Delta a$ tomando como estado 1 la grieta consolidada y como estado 2 la grieta con incremento $\Delta a$, obteniendo $(\Delta a^\star, t^\star)$.
     2. Evalúa $G_{\text{inc}}(\Delta a) = RE(\Delta a) / \Delta a$ en $\Delta a$ y $2\Delta a$ cerca de la punta, extrapola $G \approx 2 G_{\text{inc}}(\Delta a) - G_{\text{inc}}(2\Delta a)$ y calcula $t_G = \sqrt{G_c / G}$ (si $G > 0$; si no, $+\infty$).

4. **`2G.4` Decisión a control fijo (`GROWTH_JUMP_RULE`) · 🟢 `[NUEVO]`**
   - **Entra:** $t$ (carga de control actual), $t^\star$, $t_G$ y la regla activa `GROWTH_JUMP_RULE` (`'local'` o `'min_energy'`).
   - **Se define / calcula:** si hay incremento admisible ($t_{CC} \le t$), elige el avance según `'local'` (menor $\Delta a$ admisible) o `'min_energy'` (PMTE-SC: minimiza $G_c \Delta a - t^2 R_1$ a control fijo, donde $R_1$ es la energía liberada a $t=1$); si la punta es subcrítica ($t_G > t$), sube el control a $\min(t^\star, t_G)$.
   - **Sale:** el incremento propuesto $\Delta a$ y el nivel de control actualizado $t$ hacia `2G.5`.
   - **Qué ocurre en detalle:** distingue explícitamente entre muestrear una rama continua estable de Griffith (cuando manda $t_G$ con $dG/da < 0$) y dar un salto discreto a carga constante o creciente.
   - **Paso a paso interno:**
     1. Comprueba si a la carga actual $t$ existen incrementos con $t_{CC}(\Delta a) \le t$. Si los hay, selecciona $\Delta a$ con `'local'` (menor $\Delta a$ válido) o `'min_energy'` (mínimo de $G_c\,\Delta a - t^2\,R_1(\Delta a)$).
     2. Si ningún incremento es admisible a $t$, compara $t^\star$ y $t_G$: actualiza $t \leftarrow \min(t^\star, t_G)$ y adopta el avance correspondiente (salto finito si manda $t^\star$, avance mínimo estable si manda $t_G$).

5. **`2G.5` Comprobación de parada · 🟢 `[NUEVO]`**
   - **Entra:** el incremento propuesto $\Delta a$, la geometría cortada en XFEM y los topes `GROWTH_MAX_STEPS` (máximo de pasos de crecimiento) y `GROWTH_MAX_LOAD` (carga máxima admisible).
   - **Se define / calcula:** verifica que el avance cambie realmente los elementos cortados por XFEM y que no se haya alcanzado contorno/ligamento, paso máximo, carga máxima ni evento no resuelto.
   - **Sale:** si continúa («sí»), pasa a `2G.6`; si se detiene («no»), cierra el bucle en `2G.7`.
   - **Qué ocurre en detalle:** en XFEM, dos longitudes nominales muy próximas pueden cortar exactamente los mismos elementos; comprobar que el corte cambia evita bucles sin progreso físico real.
   - **Paso a paso interno:**
     1. Comprueba si el conjunto de elementos enriquecidos por XFEM crece respecto a la grieta consolidada actual.
     2. Verifica las condiciones de parada (`step >= GROWTH_MAX_STEPS`, `t > GROWTH_MAX_LOAD`, alcance del contorno/ligamento o evento numérico no resuelto): si alguna se cumple sale a `2G.7`; si no, avanza a `2G.6`.

6. **`2G.6` Consolidación y registro (`consolidate()`) · 🟢 `[NUEVO]`**
   - **Entra:** la grieta actual (`FFM_Crack`) y el incremento validado $\Delta a$.
   - **Se define / calcula:** llama a `FFM_Crack.consolidate()` para mover el tramo candidato a `consolidated` y guarda el episodio en `history` (carga `t`, longitud total, umbrales $t^\star$ y $t_G$, energías `RE`/`DE` y clasificación `'continuous'`/`'jump'`).
   - **Sale:** la nueva grieta actual consolidada de vuelta a `2G.2`.
   - **Qué ocurre en detalle:** al consolidar el incremento, el tramo pasa a formar parte de la geometría fija de referencia para el siguiente paso, asegurando que en adelante `evaluate_DE` sólo cobre la energía superficial de los incrementos nuevos.
   - **Paso a paso interno:**
     1. Ejecuta `crack.consolidate()` para trasladar los tramos de `candidates` a `consolidated` y vaciar `candidates`.
     2. Añade el diccionario del episodio actual a `history` y vuelve a `2G.2` para el siguiente paso.

7. **`2G.7` Historia y curva final (`modVisualization.py`) · 🟢 `[NUEVO]`**
   - **Entra:** `history` (serie completa de episodios consolidados).
   - **Se define / calcula:** genera la tabla de historia y la gráfica carga–longitud de crecimiento.
   - **Sale:** las figuras y registros finales de la Fase 3 (`growth-curve.png` y resumen tabular).
   - **Qué ocurre en detalle:** permite contrastar la curva carga–longitud obtenida por el bucle FFM frente a la propagación propia de Abaqus/Standard.
   - **Paso a paso interno:**
     1. Extrae de `history` los pares `(longitud_total, carga_t)` y su clasificación por episodio (`'continuous'` o `'jump'`).
     2. Entrega los datos a `modVisualization.py` (`Subesquema 2H`) para exportar la tabla de episodios y la gráfica carga–longitud.

#### Diagrama (Subesquema 2G)

```mermaid
flowchart TD
    G1["2G.1 Arranque (Γ, t_c)"] --> G2["2G.2 Referencia y Δa"]
    G2 --> G3["2G.3 Umbrales t* y t_G"]
    G3 --> G4["2G.4 Decisión de salto"]
    G4 --> G5{"2G.5 ¿Continúa?"}
    G5 -->|"sí"| G6["2G.6 consolidate()"]
    G6 --> G2
    G5 -->|"no"| G7["2G.7 Curva carga–longitud"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    class G1,G2,G3,G4,G5,G6,G7 nuevo
```

---

### Subesquema 2H [OBJETIVO] — Salidas: `src/modVisualization.py` + `ffm-trace.json`

#### Paso a paso bloque a bloque (Subesquema 2H · 7 bloques)

1. **`2H.1` Registro en `ffm-trace.json` · 🟢 `[NUEVO]`**
   - **Entra:** cada evento de evaluación (`index` ordinal, `x` vector candidato, `source` caché o Abaqus, `status` estado de validez, `[t_CC, t_SC, t_EC]`, `details`), la configuración efectiva `config.as_dict()` (diccionario serializable de `FFMConfig`) y `counters` (`requests`, `cache_hits`, `launches`).
   - **Se define / calcula:** si `EVALUATION_TRACE=True` y `trace_path` está definido, actualiza de forma atómica el JSON (vía archivo temporal en la misma carpeta) usando `allow_nan=False` (valores no finitos como `null` con su `status`).
   - **Sale:** el archivo `ffm-trace.json` siempre completo en disco tras cada evaluación.
   - **Qué ocurre en detalle:** separa explícitamente `requests`, `cache_hits` y `launches` para poder medir cuánto ahorro aporta la estrategia y cuánto la caché, y permite reconstruir o auditar cualquier ejecución aunque Abaqus falle a mitad.
   - **Paso a paso interno:**
     1. Comprueba `if config.EVALUATION_TRACE and trace_path is not None:`: serializa los no finitos (`inf`/`nan`) a `None` (`null` en JSON) conservando el campo `status`.
     2. Escribe la estructura completa (`config`, `counters`, `evaluations`) en un archivo temporal en la misma carpeta con `json.dump(..., allow_nan=False)` y lo renombra atómicamente sobre `trace_path`.

2. **`2H.2` Callback `on_best` desde `minimize_cc` · 🟢 `[NUEVO]`**
   - **Entra:** cada nueva evaluación completada por `CachedObjective`.
   - **Se define / calcula:** aplica la regla única de selección: menor valor de selección (factor acoplado `t_CC` o `factor_upper` con margen $\eta$); en 1D no decreciente favorece al extremo $b$ en empates, y en el resto a la menor longitud.
   - **Sale:** la señal `on_best(evaluation)` (llamada al callback con la evaluación ganadora) hacia `exampleN.py` únicamente cuando esa evaluación pasa a ser la mejor global.
   - **Qué ocurre en detalle:** centralizar esta regla en `minimize_cc` garantiza que el resultado devuelto, la traza JSON y el ODB guardado señalen exactamente a la misma candidata, incluso con margen de ruido o respaldo.
   - **Paso a paso interno:**
     1. Calcula la clave de ordenación de `evaluation` según la regla única (valor de selección + criterio de desempate).
     2. Si supera a la mejor evaluación guardada hasta ese instante, actualiza el mejor interno y ejecuta `on_best(evaluation)`.

3. **`2H.3` Copia sin comparar (`results.save()`) · 🟠 `[AMPLIADO]`**
   - **Entra:** el aviso de `on_best` mientras el ODB candidato sigue en disco.
   - **Se define / calcula:** copia el ODB ganador vía `.tmp` (`pending_path`) a `compFiles/visualization/crack.odb` **🟢 *(nuevo)*** sin volver a comparar factores (y `save_if_best` rechaza además factores no finitos en llamadas directas **🟢 *(nuevo)***).
   - **Sale:** el ODB de la mejor evaluación preservado para posproceso (`snapshot_ready = True`).
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** evita que la regla de desempate o el margen de ruido de `minimize_cc` entren en conflicto con una comparación simplista dentro de `CrackResults`.
   - **Paso a paso interno:**
     1. **🟢 *(nuevo)*** En `results.save()`, copia `self.source` a `self.odb_path + '.tmp'`, cierra si estaba abierto en `session.odbs`, sustituye `self.odb_path` y marca `self.snapshot_ready = True`.
     2. En llamadas directas a `save_if_best(factor)` (compatibilidad con el Ejemplo 1), **🟢 *(nuevo)*** rechaza además `inf`/`nan` antes de copiar.

4. **`2H.4` Punto de entrada `results.show(..., best=...)` · 🟠 `[AMPLIADO]`**
   - **Entra:** `result.lengths()` (lista de longitudes/parámetros), `result.factors()` (lista de factores $t_{CC}$, o **🟢 *(nuevo)*** una traza `ffm-trace.json`), **🟢 *(nuevo)*** `best=(result.x, result.factor)` (par ganador devuelto por `minimize_cc`), **🟢 *(nuevo)*** `result` / `stress_profile` / `config` (para activar la gráfica de ambos criterios cuando `PLOT_CRITERIA_CURVES=True`) y `crack.odb`.
   - **Se define / calcula:** coordina la generación de mapas de campo (`2H.5`) y las gráficas de búsqueda, curvas de criterios $t_{SC}(L)$/$t_{EC}(L)$ y crecimiento (`2H.6`) **🟢 *(nuevo)*** según la configuración y la fase ejecutada.
   - **Sale:** la sesión de visualización lista y las imágenes exportadas en `compFiles/visualization/`.
   - **Qué ocurre en detalle:** mantiene compatibilidad con `results.show()` y `results.show(x_train, y_train)` actuales, **🟢 *(nuevo)*** añadiendo el parámetro opcional `best` y el trazado opcional de las dos ramas $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$ cuando el ejemplo o la configuración lo pidan (`PLOT_CRITERIA_CURVES=True`).
   - **Paso a paso interno:**
     1. Comprueba los argumentos recibidos: si hay longitudes/factores (o **🟢 *(nuevo)*** `result` / ruta de traza), llama al trazador de gráficas (`2H.6`) destacando `best` si se proporcionó y, **🟢 *(nuevo)*** si `config.PLOT_CRITERIA_CURVES` es `True`, genera además `criteria-vs-length.png`.
     2. Si `self.snapshot_ready` es `True`, llama al visualizador de ODB (`2H.5`) sobre `self.odb_path`.

5. **`2H.5` Mapas de campo configurables · 🟠 `[AMPLIADO]`**
   - **Entra:** `crack.odb` (abierto con `readOnly=True`), **🟢 *(nuevo)*** la dirección normal al tramo y la escala de deformada configurada (`uniformScaleFactor`, `150.0` por defecto).
   - **Se define / calcula:** **🟢 *(nuevo)*** selecciona la componente de tensión normal al tramo (generalizando `S22` fijo de grietas horizontales) y exporta el contorno sin deformar y deformado.
   - **Sale:** los PNG de tensiones y apertura de grieta (`crack-s22.png` / componente normal y `crack-opening-s22.png`).
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** en la Fase 2, una grieta inclinada o curva necesita proyectar la tensión normal a cada tramo con la misma transformación que usa la extracción de tensiones.
   - **Paso a paso interno:**
     1. Abre `self.odb_path` en modo sólo lectura, **🟢 *(nuevo)*** configura el sistema local alineado con la grieta (o selecciona `S22` si es horizontal) y exporta el contorno sobre la malla sin deformar.
     2. Aplica `deformationScaling=UNIFORM` con el `uniformScaleFactor` configurado (**🟢 *(nuevo)*** ajustable en lugar de fijo a `150.0`), exporta el contorno deformado y cierra el ODB si `not session.attachedToGui`.

6. **`2H.6` Gráficas de búsqueda, curvas de criterios ($t_{SC}, t_{EC}$ vs $L$), crecimiento y trayectoria · 🟠 `[AMPLIADO]`**
   - **Entra:** los puntos evaluados en 1D/2D (`lengths`, `factors`, **🟢 *(nuevo)*** `best`, **🟢 *(nuevo)*** `result.evaluations` con `t_sc` y `t_ec`, `stress_profile` y `config.PLOT_CRITERIA_CURVES`), **🟢 *(nuevo)*** la historia de episodios de `modGrowth` (`history`) o **🟢 *(nuevo)*** la polilínea $\Gamma(s)$ de `modPhaseField`.
   - **Se define / calcula:** genera la curva 1D de $t_{CC}(L)$ (`length-optimization.png`, marcando `best` **🟢 *(nuevo)***); **🟢 *(nuevo)*** si `PLOT_CRITERIA_CURVES=True` (en `FFMConfig` o pedido en el ejemplo), construye además la gráfica XY nativa de Abaqus **`criteria-vs-length.png`** con **ambos factores $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$** (curva continua de $t_{SC}$ desde `stress_profile` si existe + puntos evaluados de $t_{SC}$, $t_{EC}$ y $t_{CC}$, destacando el cruce/ganador); y en fases posteriores, **🟢 *(nuevo)*** mapas o cortes 2D (Fase 2), historia carga–longitud (Fase 3) y trayectoria sobre el modelo (Fase 4).
   - **Sale:** los gráficos PNG correspondientes en `compFiles/visualization/` (`length-optimization.png`, opcionalmente `criteria-vs-length.png`, y figuras de Fases 2–4).
   - **Qué ocurre en detalle:** **🟢 *(nuevo)*** dibujar $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$ no consume ningún análisis adicional en Abaqus (todos los datos ya están en `OptimizationResult`, `ffm-trace.json` y `stress_profile`), usa únicamente objetos `XYData` nativos de Abaqus/CAE (sin `matplotlib` ni dependencias externas) y permite comprobar visualmente de un vistazo si el mínimo se alcanzó en el cruce o en un valle energético.
   - **Paso a paso interno:**
     1. Descarta valores no finitos para construir la curva 1D (`length-optimization.png`, **🟢 *(nuevo)*** o mapas/cortes 2D) y coloca el marcador rojo sobre `best` (**🟢 *(nuevo)*** el ganador real devuelto por `minimize_cc`).
     2. **🟢 *(nuevo)*** Si `config.PLOT_CRITERIA_CURVES` es `True` (o se solicita en `show`), extrae los pares finitos `(L, t_SC)`, `(L, t_EC)` y `(L, t_CC)` de `result` / `ffm-trace.json` (más el perfil continuo $t_{SC}(L)$ si se pasó `stress_profile`), crea el gráfico XY **FFM criteria vs crack length** y exporta `compFiles/visualization/criteria-vs-length.png`.
     3. **🟢 *(nuevo)*** Si hay historia de `modGrowth` o polilínea $\Gamma(s)$, exporta adicionalmente la gráfica carga–longitud o la vista con la trayectoria superpuesta.

7. **`2H.7` Repetición sin Abaqus (*replay*) · 🟢 `[NUEVO]`**
   - **Entra:** un archivo `ffm-trace.json` grabado previamente.
   - **Se define / calcula:** lee los eventos grabados y regenera las gráficas de optimización o alimenta bancos de pruebas de estrategias sin lanzar Abaqus.
   - **Sale:** las figuras de la búsqueda (sin mapas ODB) o resultados comparativos offline.
   - **Qué ocurre en detalle:** permite seguir validando y comparando optimizadores o dibujando figuras incluso cuando no hay licencia de Abaqus disponible.
   - **Paso a paso interno:**
     1. Carga `ffm-trace.json` con `json.load(...)`, reconstruye las listas de `x` y `factors` y llama a los métodos de graficado 1D/2D (o reproduce evaluaciones sobre caché en pruebas de estrategias sin abrir Abaqus).

#### Diagrama (Subesquema 2H)

```mermaid
flowchart TD
    H1["2H.1 Registro en ffm-trace.json"] --> H2["2H.2 Callback on_best"]
    H2 --> H3["2H.3 results.save()"]
    H3 --> H4["2H.4 results.show(..., best=...)"]
    H4 --> H5["2H.5 Mapas de campo configurables"]
    H4 --> H6["2H.6 Gráficas t_CC, t_SC/t_EC vs L, crecimiento y trayectoria"]
    H1 --> H7["2H.7 Replay sin Abaqus"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    class H1,H2,H7 nuevo
    class H3,H4,H5,H6 ampliado
```


#### Caché y traza

- **Caché.** La clave identifica el problema físico: estado de referencia, familia de grietas y parámetros, éstos redondeados a 12 cifras **significativas**, no a 12 decimales. Así vale igual para una longitud de centésimas de milímetro que para un vector con posición, ángulo y longitud. La clave sólo localiza registros: el análisis se lanza con los parámetros pedidos, sin redondear, y el registro los guarda. Una tolerancia en longitud menor que la resolución de la clave no se admite: la caché juntaría puntos que el criterio de parada pretende distinguir. En la ejecución de referencia del ejemplo 2 la optimización actual repitió 4 de 15 evaluaciones; con caché esos análisis no se lanzan.
- **Contadores.** La traza distingue tres números por ejecución: peticiones de la estrategia, aciertos de caché y análisis con grieta realmente lanzados, incluidos los fallidos y los del respaldo. Anota además si se alcanzó la tolerancia. Sin esa separación no se puede decir cuánto ahorra el algoritmo y cuánto la caché.
- **Traza.** Un archivo JSON con la versión del formato, la configuración efectiva, el problema y una lista ordenada de eventos. Cada petición de la estrategia es un evento, y dice si dio lugar a un análisis nuevo, a un acierto de caché o a un descarte. Sirve para tres cosas: reproducir una ejecución, dibujar las figuras del TFM y **probar optimizadores sin Abaqus** repitiendo una traza grabada.
- **JSON estricto.** `Infinity` y `NaN` no son JSON: se escribe con `allow_nan=False`. Un valor no finito se guarda como nulo junto a un estado que dice por qué: camino comprimido, grieta que no libera energía, análisis fallido. Todos los números se guardan como tipos básicos de Python.
- **Escritura.** `minimize_cc` no conoce la carpeta de salida: el ejemplo le pasa la ruta en `trace_path`, normalmente `<outRoute>/ffm-trace.json`. El archivo se actualiza tras cada evaluación, también si un análisis falla. Se escribe en un archivo temporal de la misma carpeta y con él se sustituye el definitivo. En Python 3 lo hace `os.replace`, de una vez. En Python 2.7 esa función no existe y, en Windows, `os.rename` falla si el destino ya está: se borra el definitivo y se renombra el temporal. Entre esos dos pasos sólo existe el temporal, que ya está completo; por eso quien lee una traza usa el temporal si falta el definitivo. Así siempre hay en disco una versión completa.
- **Sin escritura.** `EVALUATION_TRACE` sólo decide si se escribe en disco. El resultado conserva siempre la lista de evaluaciones. Si la bandera está activa y no se da ruta, la traza queda en el resultado y no se escribe.

**Esquema.** Es el mismo para el barrido de F1-T1, que se hace antes de que exista el envoltorio, para el envoltorio de F1-T3 y para el banco de F1-T7. Los nombres son una propuesta; lo que se fija es que hay un solo esquema y que lleva versión.

```json
{
  "format_version": 1,
  "kind": "optimization",
  "config": {"OPTIMIZER": "crossing"},
  "problem": {"reference": "plate-EC-without.odb", "family": "straight",
              "start": [1.0, 0.0, 0.0], "direction": [1.0, 0.0, 0.0], "bounds": [0.1, 5.0]},
  "counters": {"requests": 1, "cache_hits": 0, "launches": 1},
  "events": [
    {"index": 0, "x": 2.0, "source": "analysis", "status": "ok",
     "t_cc": 3.75, "t_sc": 3.75, "t_ec": 3.74,
     "details": {"RE": 0.057, "DE": 0.8, "measured_length": 2.0, "seconds": 310.0},
     "arrays": "ffm-trace-0000.json"}
  ],
  "result": null
}
```

- `kind` vale `"sweep"` en un barrido como el de F1-T1 y `"optimization"` en una búsqueda. En un barrido, `config` y `result` son nulos.
- `source` dice de dónde sale el valor: `"analysis"`, `"cache"` o `"pruned"`. `status` dice cómo acabó: `"ok"`, `"failed"`, `"infinite_energy"`, `"negative_energy"` (registrado al capturar `NegativeEnergyError`) o `"compressed_path"`. Un valor no finito se escribe como nulo y lo explica `status`. En un evento de caché, `x` indica lo pedido y se guarda también el índice del análisis original. La candidata, sus factores y el ODB corresponden a las coordenadas del registro original.
- `details` es libre. F1-T1 guarda ahí, además, `ALLSE` y `ALLAE` de los dos análisis.
- `arrays` es opcional: el nombre de un archivo hermano con lo que pesa, como el perfil de tensiones con sus abscisas o los campos XFEM del barrido fino. La traza principal sigue siendo ligera y se puede repetir sin esos datos.
- `result` lleva los campos de «Resultado de una búsqueda».
- Un cambio de formato cambia `format_version`, y el lector rechaza una versión que no conoce.

Para registrar `RE` y `DE`, `Compute_crit_factor_FFM` tiene que exponerlos. Se propone hacerlo sin cambiar lo que devuelve: un argumento opcional `details=None` que, si recibe un diccionario, se rellena. Es un cambio en la función central y **requiere confirmación**.

#### Visualización

`CrackResults.save_if_best` copia el ODB del análisis con grieta cuando el factor mejora. Hoy se llama dentro de la función objetivo de `example2.py`. Con `minimize_cc` eso deja de bastar: con margen de ruido la mejor evaluación no es la de menor factor observado, y en un empate `save_if_best` se queda con la primera que llegó. Por eso la mejor evaluación se decide en un solo sitio, el envoltorio de `minimize_cc`, con una regla que vale para todas las estrategias y para el respaldo:

1. Gana la evaluación de menor valor de selección: el factor acoplado o, si hay margen de ruido, su cota superior.
2. En la búsqueda unidimensional con un único perfil de tensiones **no decreciente** (`stress_profile.non_decreasing`), un empate favorece a $b$, la candidata más corta con predominio tensional claro, si participa en el empate (si $t_{SC}$ puede decrecer, p. ej. con `'average'`, no aplica esta regla y pasa directamente a la 3, conservando el invariante de `on_best`).
3. En los demás empates gana la grieta de menor longitud. Para distinguir geometrías de igual longitud en la Fase 2, se ordenan sus parámetros de forma estable dentro de cada familia y se conserva la identidad de la familia.

La regla no depende del orden de evaluación, y la candidata devuelta es siempre la última que pasó a ser la mejor: el prototipo del [Anexo A](anexos/A-benchmark-semianalitico.md) lo comprueba en cada ejecución. El envoltorio avisa por `on_best` en ese momento, cuando el ODB con grieta es todavía el de esa evaluación, y el ejemplo lo copia. Para eso hacen falta tres cambios pequeños en `modVisualization.py`: un método que guarda sin comparar; que `save_if_best` deje de aceptar factores no finitos, y que `show` admita que se le diga cuál es el punto devuelto, para marcarlo. Con ese dato, `show` marca la candidata devuelta y puede indicar su factor observado. En las llamadas existentes sin ese dato se mantiene el marcador del menor factor. `save_if_best` sigue sirviendo al ejemplo 1 y a quien llame directamente a `bayesian_optimization`.

| Situación | Qué ocurre |
|---|---|
| Caché | Una candidata repetida no lanza análisis ni puede pasar a ser la mejor. Ya se consideró la primera vez |
| Poda con $t_{SC}$ | La candidata descartada no se resuelve. No puede ser la mejor: su factor ya supera al mejor conocido |
| Respaldo | La segunda estrategia evalúa a través del mismo envoltorio. La copia es la de la mejor evaluación de las dos |
| Empate | Decide la regla, no el orden. En una meseta de $t_{SC}$ gana el extremo del cruce |
| Margen de ruido | La mejor es la de menor cota superior, que puede no ser la de menor factor observado. El resultado da las dos |
| Repetición de trazas | No hay ODB. Se dibuja la curva de la optimización; los mapas de tensiones no |
| Factor no numérico | Nunca pasa a ser la mejor. Hoy `save_if_best` guarda el primer factor que recibe sin mirarlo: si no es un número, ninguna mejora posterior pasa la comparación y el ODB guardado no es el del mejor |

Dos condiciones. Las evaluaciones van en serie, porque el ODB con grieta tiene un único nombre de archivo: evaluar en paralelo exigiría un nombre por candidata. Y una prueba comprueba que el resultado, la traza y el ODB guardado señalan a la misma candidata, también con empates y con margen de ruido.

Lo que `modVisualization.py` tiene fijo hoy, y qué fase lo amplía:

| Fijo en el código | Límite | Ampliación |
|---|---|---|
| Componente `S22` del sistema global | Sólo es la tensión normal a la grieta si ésta es horizontal | Fase 2: componente normal al tramo, con la misma transformación que usa la extracción de tensiones |
| Escala de la deformada, 150 | Elegida para el desplazamiento del ejemplo | Fase 2: argumento con ese valor por defecto |
| Nombre del ODB, `<archivo>-EC-with.odb` | Supone un único análisis con grieta por carpeta | Fase 3: el nombre del job es un dato. Ver «Jobs y archivos de trabajo» |
| Gráfica de longitud frente a factor | Una sola variable y sólo muestra $t_{CC}(L)$ | Fase 1: bandera opcional `PLOT_CRITERIA_CURVES` para exportar también **ambos criterios $t_{SC}(L)$ y $t_{EC}(L)$ junto con $t_{CC}(L)$ frente a $L$** (`criteria-vs-length.png`, sin análisis extra). Fase 2: dos parámetros, como mapa o como cortes. Fase 3: historia carga–longitud. Fase 4: trayectoria sobre el modelo |
---

### Subesquema 2I [OBJETIVO] — Complemento opcional (Fase 4 diferida): `src/modPhaseField.py`

> [!NOTE]
> Este módulo es un **complemento opcional diferido al final del proyecto** (ver [AGENTS.md](file:///C:/Users/manue/OneDrive/Escritorio/MIA/TFM/FFMcracking/AGENTS.md#L246-L251)): únicamente actúa como generador alternativo de **forma de grietas** ($\Gamma(s)$) alimentando al mismo núcleo FFMcracking.

#### Paso a paso bloque a bloque (Subesquema 2I · 4 bloques)

1. **`2I.1` Origen de trayectoria (`PATH_GENERATOR`) · 🟢 `[NUEVO]`**
   - **Entra:** `PATH_GENERATOR` (bandera que elige `'principal_stress'` o `'phase_field'`), el ODB sano o el campo de daño $d(x, y)$ (escalar entre 0 = sano y 1 = roto, calculado fuera de `src/` vía UMAT o FEniCSx).
   - **Se define / calcula:** lee coordenadas sin deformar, conectividad de elementos y valores nodales/elementales de $d$ (o traza direcciones de tensión principal máxima).
   - **Sale:** el campo discreto listo para extraer la línea de fractura.
   - **Qué ocurre en detalle:** el cálculo no lineal de *phase field* no entra en `src/` para respetar la política de cero dependencias y evitar tiempos prohibitivos en Python puro; `modPhaseField.py` sólo recibe el campo resultante para procesarlo con `numpy`.
   - **Paso a paso interno:**
     1. Lee `config.PATH_GENERATOR`: si vale `'phase_field'`, carga la malla y el campo escalar de daño $d(x, y)$ externo; si vale `'principal_stress'`, toma el tensor de tensiones del ODB sano.
     2. Construye la estructura de malla 2D (coordenadas nodales y conectividad) en arrays NumPy para localizar la zona de máxima solicitación o daño.

2. **`2I.2` Extracción y adelgazamiento de cresta · 🟢 `[NUEVO]`**
   - **Entra:** el campo de daño $d(x, y)$ y las banderas `PATH_DAMAGE_THRESHOLD` (umbral mínimo de daño, `0.5` por defecto) y `PATH_MIN_LENGTH` (longitud mínima para descartar ramas espurias).
   - **Se define / calcula:** localiza máximos transversales donde $d \ge \text{PATH\_DAMAGE\_THRESHOLD}$, adelgaza la banda difusa hasta su eje, descarta ramas menores que `PATH_MIN_LENGTH` y separa simetrías o bifurcaciones.
   - **Sale:** las ramas ordenadas de vértices desde el concentrador.
   - **Qué ocurre en detalle:** un simple contorno de nivel devolvería los dos bordes de la banda difusa de daño, no su eje central. Buscar máximos transversales y adelgazar evita falsas bifurcaciones y localiza la línea media real de la grieta.
   - **Paso a paso interno:**
     1. Filtra los puntos/elementos donde $d \ge \text{PATH\_DAMAGE\_THRESHOLD}$ y extrae los máximos locales en dirección transversal a la banda.
     2. Adelgaza la nube de puntos a una polilínea de un solo trazo ordenada desde el punto de inicio en el concentrador, separando ramas si hay bifurcación o simetría y descartando las más cortas que `PATH_MIN_LENGTH`.

3. **`2I.3` Simplificación RDP y parametrización · 🟢 `[NUEVO]`**
   - **Entra:** cada rama ordenada y `PATH_SIMPLIFY_TOLERANCE` (tolerancia geométrica del algoritmo de simplificación).
   - **Se define / calcula:** aplica **una sola vez** el algoritmo de Ramer–Douglas–Peucker (RDP) para reducir vértices y parametriza la polilínea por longitud de arco $s$ (distancia acumulada a lo largo de la curva).
   - **Sale:** la polilínea simplificada $\Gamma(s)$ (lista ordenada de vértices parametrizada por $s$).
   - **Qué ocurre en detalle:** simplificar una sola vez sobre la trayectoria completa garantiza que todos los prefijos $\Gamma(s)$ queden estrictamente anidados (si se simplificara cada longitud por separado, los vértices cambiarían y $t_{SC}(s)$ podría perder su monotonicidad).
   - **Paso a paso interno:**
     1. Ejecuta RDP sobre la rama completa con tolerancia `PATH_SIMPLIFY_TOLERANCE`, eliminando vértices intermedios colineales o redundantes.
     2. Calcula la longitud acumulada $s_i$ en cada vértice restante para indexar cualquier prefijo $\Gamma(s)$ mediante interpolación lineal sobre el último tramo.

4. **`2I.4` Entrega de prefijos $\Gamma(s)$ a `modCrackGeometry.py` · 🟢 `[NUEVO]`**
   - **Entra:** $\Gamma(s)$ (polilínea parametrizada por $s$) desde `2I.3`.
   - **Se define / calcula:** construye la familia de prefijos en `modCrackGeometry.py` (`Subesquema 2D`) y ejecuta `minimize_cc` (`Subesquema 2C`) con XFEM sin cohesión (misma ley de criterio para todas las familias y aviso del cortante $\sigma_{nt}$ si aparece modo mixto significativo).
   - **Sale:** la grieta iniciada $\Gamma$ (prefijo ganador $\Gamma(s_c)$) y su carga crítica $t_c$ hacia `modGrowth.py` (`Subesquema 2G`) o hacia las salidas (`Subesquema 2H`).
   - **Qué ocurre en detalle:** permite comparar en igualdad de condiciones el salto y la carga de iniciación sobre trayectorias rectas, de tensiones principales y de *phase field* usando exactamente el mismo criterio acoplado.
   - **Paso a paso interno:**
     1. Envuelve $\Gamma(s)$ en una `CrackFamily` que, para cualquier longitud de arco candidata $s$, devuelve los tramos rectos que forman el prefijo $\Gamma(s)$.
     2. Lanza `minimize_cc` sobre $s$ y obtiene el salto de iniciación $\Gamma$ y su multiplicador crítico $t_c$ (registrando si el cortante $\sigma_{nt}$ supera el umbral de aviso).

#### Diagrama (Subesquema 2I)

```mermaid
flowchart TD
    I1["2I.1 Origen de trayectoria (PATH_GENERATOR)"] --> I2["2I.2 Extracción y adelgazamiento de cresta"]
    I2 --> I3["2I.3 Simplificación RDP y parametrización Γ(s)"]
    I3 --> I4["2I.4 Entrega de prefijos a modCrackGeometry.py"]

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    class I1,I2,I3,I4 nuevo
```
---

### 1.3 Resumen de módulos (Actual vs. Objetivo)

| Módulo | Estado | Responsabilidad | Fase |
|---|---|---|---|
| `FFMcracking.py` | 🟠 existe (ampliado) | Clases de datos, orquestador `Compute_crit_factor_FFM`, lectura y escritura en Abaqus | se amplía en todas |
| `modOptimization.py` | 🟠 existe (ampliado) | Estrategias de optimización y despachador | 1 |
| `modVisualization.py` | 🟠 existe (ampliado) | Figuras a partir de los ODB y de la traza | se amplía en 1, 2, 3 y 4 |
| `modConfig.py` | 🟢 nuevo | Banderas, validación y registro de la configuración usada | 1 |
| `modCrackGeometry.py` | 🟢 nuevo | Parametrización de la grieta candidata: de un vector de parámetros a segmentos | 2 |
| `modCriteria.py` | 🟢 nuevo | Variantes del criterio tensional y del energético | 2 |
| `modGrowth.py` | 🟢 nuevo | Bucle de crecimiento tras la iniciación | 3 |
| `modPhaseField.py` | 🟢 nuevo | Obtención y extracción de la trayectoria | 4 |

Los nombres siguen la convención actual (`mod` + nombre). Si se aborda el issue #10 sobre PEP 8, el renombrado se hace de una vez para todos los módulos y en un pull request propio.

---

## 2. Compatibilidad con Python 2.7 y 3.10

Lista de comprobación para cualquier archivo nuevo de `src/`:

| Regla | Detalle |
|---|---|
| Cabecera | `# -*- coding: utf-8 -*-` y `from __future__ import division, print_function` |
| Cadenas | `.format()`; nada de f-strings |
| Clases | Heredan de `object`; `super(Clase, self)` |
| Sintaxis prohibida | Anotaciones de tipo, argumentos sólo por nombre, `nonlocal`, `match`, `yield from`, operador morsa |
| Biblioteca estándar ausente en 2.7 | `pathlib`, `enum`, `dataclasses`, `statistics`, `functools.lru_cache`, `math.inf`, `math.isclose`, `math.isfinite`, `time.perf_counter`, `os.replace`, `os.makedirs(exist_ok=...)` |
| Infinito y no número | `float('inf')`, `float('nan')`; comprobaciones con `math.isinf` y `math.isnan` |
| Archivos | `json` para las trazas. Evitar `csv`, cuyo modo de apertura cambia entre versiones. Para abrir con codificación, `io.open(..., encoding='utf-8')`: el `open` de 2.7 no admite ese argumento |
| Cadenas leídas de JSON | En 2.7 son `unicode`. Antes de pasar a Abaqus un nombre de paso, de job o una ruta se convierten con `str()`. Por comprobar en Abaqus 2020–2023 |
| Diccionarios | `list(d.keys())[0]`, no `d.keys()[0]` |
| Importaciones de Abaqus | Los módulos nuevos no usan `from abaqus import *` ni `from abaqusConstants import *`: pisan nombres como `open`, `sum`, `max` o `min`. Importan sólo lo que usan |
| Dónde se ejecuta cada lectura | Lo que usa `session` y `XYDataFromPath` necesita el núcleo de CAE, con `abaqus cae noGUI`: no funciona con `abaqus python`. El visor se toma por `session.currentViewportName`, no por el nombre fijo `'Viewport: 1'` |
| NumPy | Usar sólo funciones básicas y estables. Evitar `np.random.default_rng`, `np.trapz` y los alias `np.float` o `np.int` |
| Aleatoriedad | `random.Random(seed)` propio, no el generador global. La excepción es la estrategia `'bayesian'`, que no puede evitarlo: guarda el estado con `random.getstate()` y lo restaura con `random.setstate()` |

Las pruebas sin Abaqus deben pasar tanto con `abaqus python` como con un Python 3 normal.

## 3. Mapa de impacto de los cambios

La regla 3 de `AGENTS.md` obliga a consultar antes de cambiar lógica que afecte a varios scripts. Esta tabla lo anticipa.

| Cambio | Afecta a | ¿Requiere confirmación? |
|---|---|---|
| Añadir `modConfig.py` | Nada existente | No |
| Añadir `minimize_cc` y estrategias nuevas a `modOptimization.py` | Nada existente: `bayesian_optimization` no cambia | No |
| Cambiar `example2.py` para usar `minimize_cc` | Ejemplo 2, su README y la wiki | **Sí** |
| Argumento opcional `details` en `Compute_crit_factor_FFM` | Función central; ambos ejemplos la llaman | **Sí** |
| Argumento opcional `on_best` de `minimize_cc` | Nada existente: la función es nueva | No |
| Nueva función de perfil de tensiones en `FFMcracking.py` | Nada existente si es función nueva | No |
| Separar el análisis sin grieta en `ensure_uncracked_job` | `Compute_crit_factor_FFM`, que pasa a llamarla | **Sí** |
| Argumentos opcionales `config` y `stress_profile` en `Compute_crit_factor_FFM` | Función central. Sin ellos se comporta como hoy | **Sí** |
| Nombres de job por papel, borrado por nombre exacto y restauración de la carpeta de trabajo | `Compute_crit_factor_FFM`, `remove_files` y `CrackResults`, que hoy da por hecho el nombre del ODB | **Sí** |
| Lectura de resultados: `dataDouble` en `NFORC`, ODB en sólo lectura y cierre garantizado | `Compute_crit_factor_FFM` y sus funciones de extracción | **Sí** |
| Comprobar que los dos análisis terminaron bien antes de leerlos | `Compute_crit_factor_FFM` | **Sí** |
| Energía liberada con signo: sin valor absoluto, factor infinito si no se distingue de cero y error si es claramente negativa (F1-T3) | `Compute_crit_factor_FFM`. Cambia el resultado sólo en casos que hoy pasan inadvertidos | **Sí** |
| En `CrackResults`: método que guarda sin comparar, `save_if_best` sin factores no numéricos, `show` con `best` opcional y gráfica configurable de $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$ (`PLOT_CRITERIA_CURVES`, F1-T3) | `modVisualization.py`. Los dos ejemplos siguen funcionando igual | No. Es un módulo propio de este trabajo |
| Ampliar `FFM_Crack` a varios segmentos | Ambos ejemplos, `generate_crack`, `evaluate_DE`, pruebas | **Sí** |
| Añadir `modCrackGeometry.py` | Nada existente | No |
| Añadir `modCriteria.py` y delegar desde `Compute_crit_factor_FFM` | Función central; criterios intercambiables | **Sí** (al delegar desde el núcleo) |
| Añadir `modGrowth.py` (Fase 3) | Nada existente (reutiliza `minimize_cc` y jobs aislados) | No |
| Añadir `modPhaseField.py` (Fase 4 diferida) | Nada existente (complemento opcional de forma) | No |
| Menú selector nativo de `.inp` en GUI (`F2-T13`) | Punto de entrada en Abaqus/CAE (se omite en `noGUI`) | **Sí** (al integrarlo en ejemplos) |
| Cambiar el valor por defecto de `OPTIMIZER` | Resultado del ejemplo 2 | **Sí** (decisión D1) |
| Renombrar módulos por PEP 8 | Todo | **Sí**, en pull request propio |

## 4. Documentación que acompaña a cada cambio

| Si cambia… | Hay que actualizar… |
|---|---|
| El optimizador o sus opciones | `wiki/*/03-*/04-*`, guía del ejemplo 2 en ambos idiomas, README del ejemplo |
| La forma de definir la grieta | `wiki/*/03-*/01-*`, guías de los ejemplos, README principal |
| Los criterios | `wiki/*/01-*/02-*` y `wiki/*/03-*/02-*`, `03-*` |
| El crecimiento incremental o el menú `.inp` en GUI (`F2-T13`) | `wiki/*/04-*`, guías de ejemplos en ambos idiomas y README principal |
| Reglas, trampas o valores de referencia | `AGENTS.md` |
| La estructura de módulos | `wiki/*/02-*/01-*`, `AGENTS.md` sección 3 y `graphify update .` |
| La hoja de ruta | `wiki/*/05-*/02-*` |

La wiki es bilingüe: cada cambio se hace en `wiki/es` y en `wiki/en`.
