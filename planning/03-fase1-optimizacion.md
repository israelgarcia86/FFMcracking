# 03. Fase 1 — Optimización

[← Índice del plan](README.md) · Anterior: [02b Fase 0](02b-fase0-correcciones.md) · Siguiente: [04 Fase 2 →](04-fase2-generalizacion.md)

Punto 1 de la hoja de ruta: *estudiar el cambio de la optimización bayesiana por una basada en gradientes o algo similar*. La optimización actual se mantiene como respaldo y se elige con una bandera ([02](02-arquitectura-y-configuracion.md)).

## 1. Objetivo y entregables

**Objetivo.** Encontrar la longitud de salto $l_c$ y el factor crítico $t_c$ con menos análisis, de forma reproducible y con un criterio de parada, y dejar preparado el camino para optimizar varios parámetros.

| Entregable | Nivel |
|---|---|
| Medida del ruido de la función objetivo en Abaqus | Mínimo |
| `modConfig.py`, despachador `minimize_cc` y respaldo automático | Mínimo |
| Estrategia determinista `'crossing'` (modos monótono y no monótono), con pruebas sin Abaqus | Mínimo |
| Validación en Abaqus del ejemplo 2 y decisión sobre el valor por defecto | Mínimo |
| Estudio de la información de gradiente, con conclusión de uso o descarte | Objetivo |
| Estrategia `'bayesian_composite'` con criterio de parada (issue #9, para $\ge 3$ parámetros) | Ampliación / Trabajo futuro |
| Estrategias para varios parámetros | Ampliación, ligada a la Fase 2 |
| Evaluaciones en paralelo | Ampliación |

## 2. Punto de partida

### 2.1 Qué hace el optimizador actual

`bayesian_optimization` evalúa 5 longitudes aleatorias y después 10 más, elegidas con una mejora esperada calculada a partir de dos procesos gaussianos, uno para $t_{SC}$ y otro para $t_{EC}$. Está descrito en `wiki/es/03-modulos/04-modulo-optimizacion.md` y en [García y Mantič (2025)](10-referencias.md#garcia2025), que justifican los dos modelos separados porque cada criterio es suave y su máximo no.

#### Qué hace Abaqus vs. qué hace `'bayesian'` (`src/modOptimization.py`)

Antes de entrar en las matemáticas del optimizador, conviene fijar **qué se calcula realmente en Abaqus** cada vez que el algoritmo evalúa una longitud $L$:
- Abaqus **no** evalúa el criterio acoplado ni decide si la pieza rompe: únicamente resuelve un problema **elástico lineal** bajo la carga de referencia (p. ej. $U_2 = 0.01$).
- Con el modelo **sin grieta** (`-EC-without.odb`, resuelto una vez) se obtienen tensiones `S` (para $t_{SC}$) y los desplazamientos/reacciones del contorno `U`, `RF`/`NFORC` (**Estado 1**).
- En cada evaluación del optimizador con una grieta XFEM de longitud $L$ (`-EC-with.odb`), Abaqus vuelve a resolver la placa elástica lineal con ese corte geométrico (sin daño cohesivo gracias a `maxsigma` y `maxd`) y entrega los nuevos `U` y `RF`/`NFORC` del contorno (**Estado 2**). Con Estado 1 y Estado 2, **Python** calcula la energía liberada $RE(L)$ por Betti, la disipada $DE(L) = G_{c1}\cdot L$, el factor energético $t_{EC}(L) = \sqrt{DE/RE}$ y finalmente $t_{CC}(L) = \max(t_{SC}(L), t_{EC}(L))$.

Como cada longitud nueva requiere resolver Abaqus en 2D/3D (minutos de cálculo), `'bayesian'` construye un **mapa probabilístico barato** de las dos curvas para elegir en qué longitud merece la pena gastar la siguiente simulación.

#### Conceptos clave de `'bayesian'` (núcleo RBF, matriz de covarianzas, Procesos Gaussianos y *Expected Improvement*)

1. **¿Qué es un núcleo (*kernel*) y qué hace `rbf_kernel`?**
   Un *kernel* es una **regla matemática de similitud** entre dos longitudes de grieta $x_1$ y $x_2$: le dice al modelo cuánto deben parecerse los resultados de dos grietas según lo cerca que estén. `src/modOptimization.py` usa el núcleo gaussiano o RBF (*Radial Basis Function*):
   $$k(x_1, x_2) = \exp\!\left(-\frac{(x_1 - x_2)^2}{2\,\ell^2}\right) \qquad (\text{con } \ell = \texttt{length\_scale} = 1.0 \text{ fijo})$$
   - Si $x_1 = x_2$, $k = 1.0$ (similitud total: es el mismo punto).
   - Si $|x_1 - x_2|$ es pequeño respecto a $\ell$, $k$ está cerca de $1$ (ambas longitudes comparten mucha información).
   - Si $|x_1 - x_2| \gg \ell$, $k \to 0$ (un punto no nos dice casi nada sobre el otro).
   - El parámetro $\ell$ controla la **suavidad**: un $\ell$ pequeño hace curvas locales y nerviosas; un $\ell$ grande obliga a curvas muy suaves. Al estar fijo en `1.0`, el optimizador actual depende de las unidades de longitud del modelo.

2. **¿Por qué tenemos una matriz de covarianzas $K$ ($n \times n$)?**
   Cuando ya hemos medido $n$ longitudes en Abaqus ($L_1, \dots, L_n$; al principio $n = 5$), evaluamos el kernel entre **todos los pares de puntos medidos** para construir la **matriz de covarianzas** $K_{ij} = k(L_i, L_j)$ (y sumamos `noise = 1e-6` en la diagonal por estabilidad numérica):
   - La **diagonal** vale $K_{ii} = 1.0$ (cada punto tiene correlación 1 consigo mismo).
   - Dos puntos **cercanos** (p. ej. $L_1 = 0.55$ y $L_2 = 1.05$) tienen covarianza alta ($K_{12} = 0.88$): son casi redundantes entre sí.
   - Dos puntos **lejanos** (p. ej. $L_1 = 0.55$ y $L_5 = 4.70$) tienen covarianza casi nula ($K_{15} = 0.00$).

   **¿Para qué sirve invertir $K$ (`K_inv`)?** Para **descontar redundancias** al pesar los datos. Si dos puntos medidos están muy juntos, sin $K^{-1}$ contarían doble al predecir; multiplicar por $K^{-1}$ reparte el peso de forma justa según la geometría real de los puntos medidos. *(Además explica una limitación de la tabla 2.2: si se evalúa dos veces exactamente la misma longitud, dos filas de $K$ son idénticas y $K$ se vuelve casi singular al invertirla explícitamente.)*

![Qué es el núcleo RBF y cómo se construye la matriz de covarianzas K](figuras/esquema-gp-kernel-covarianza.png)

3. **¿Cómo genera un Proceso Gaussiano (GP) la curva completa a partir de unos pocos puntos? (`gaussian_process`)**
   Un GP no ajusta «una única curva» como una regresión polinómica, sino una **familia infinita de curvas suaves posibles** que pasan todas por los puntos ya medidos en Abaqus (panel A de la figura siguiente). Para cualquier nueva longitud `x_pred`, el código calcula el vector de similitudes con los datos medidos $k_* = [k(\texttt{x\_pred}, L_1), \dots, k(\texttt{x\_pred}, L_n)]$ y $k_{**} = k(\texttt{x\_pred}, \texttt{x\_pred}) = 1$, obteniendo **dos magnitudes**:
   - **Media $\mu(\texttt{x\_pred})$:** $\texttt{mean} = k_*^{\top} K^{-1} \mathbf{y}$ — es el **promedio** de todas las curvas compatibles con los datos (una combinación ponderada de los valores medidos $\mathbf{y}$).
   - **Varianza $\sigma^2(\texttt{x\_pred})$ (y desviación $\sigma = \sqrt{\text{variance}}$):** $\texttt{variance} = k_{**} - k_*^{\top} K^{-1} k_*$ — mide cuánto se **abren/dispersan** esas curvas posibles en `x_pred`:
     - Justo en un punto ya medido ($L_i$), la familia de curvas se «pellizca» a través del dato real $\implies \sigma \approx 0$.
     - En un hueco grande entre dos puntos medidos, las curvas compatibles pueden subir o bajar libremente $\implies \sigma$ crece («el modelo sabe que no sabe»).

4. **¿Qué magnitudes genera cada uno de los DOS Procesos Gaussianos y cómo se combinan?**
   Como $t_{CC}(l) = \max(t_{SC}(l), t_{EC}(l))$ tiene un pico brusco en el cruce que un solo GP suave deformaría, el código entrena **dos GP independientes** con las mismas longitudes `x_train` pero distinto vector de salidas $\mathbf{y}$ (paneles B y C de la figura siguiente):
   - **GP 1 (`y_train_f1` = factores tensionales $t_{SC,i}$):** genera para cada longitud $l$ la predicción de la **rama tensional**, es decir, su media $\mu_{SC}(l)$ y su incertidumbre $\sigma_{SC}(l)$. *(En la Fase 1 este GP deja de hacer falta porque `stress_profile` nos da $t_{SC}(l)$ exacta sin incertidumbre.)*
   - **GP 2 (`y_train_f2` = factores energéticos $t_{EC,i}$):** genera para cada longitud $l$ la predicción de la **rama energética** (la cara, que requiere grieta XFEM en Abaqus), es decir, su media $\mu_{EC}(l)$ y su incertidumbre $\sigma_{EC}(l)$.
   - **Combinación en `expected_improvement`:** a partir de ambos GP construye una única predicción del factor acoplado $t_{CC}(l)$:
     - Media combinada: $\texttt{mean} = \max(\mu_{SC}, \mu_{EC})$.
     - Incertidumbre combinada (aproximación heurística): calcula los bordes inferiores $\mu_{SC}-\sigma_{SC}$ y $\mu_{EC}-\sigma_{EC}$, toma el máximo de ambos (`low_conf_interval`) y define $\texttt{std\_dev} = |\texttt{mean} - \texttt{low\_conf\_interval}|$.

![Cómo un Proceso Gaussiano genera las curvas a partir de 5 puntos y qué magnitudes predice cada GP](figuras/esquema-gp-curvas-y-magnitudes.png)

5. **¿Qué es la regla de decisión *Expected Improvement* (EI)?**
   En cada iteración se prueban **100 longitudes candidatas** (`x_candidates = np.linspace(bounds[0], bounds[1], 100)`). Para decidir en cuál gastar la siguiente simulación de Abaqus, se calcula cuánto esperamos **mejorar por debajo del mejor valor real observado `best_y`** si el valor real en `x_pred` sigue una normal $\mathcal{N}(\texttt{mean}, \texttt{std\_dev}^2)$:
   $$\mathrm{EI}(\texttt{x\_pred}) = \underbrace{(\texttt{best\_y} - \texttt{mean} - \xi)\,\Phi(z)}_{\text{Explotación (media baja)}} \;+\; \underbrace{\texttt{std\_dev}\,\phi(z)}_{\text{Exploración (alta incertidumbre)}}$$
   donde $z = (\texttt{best\_y} - \texttt{mean} - \xi)/\texttt{std\_dev}$ (con `xi = 0.01`, pequeño margen de mejora mínima), $\Phi(z)$ (`norm_cdf`) es la distribución normal acumulada y $\phi(z)$ (`norm_pdf`) es la densidad normal. El algoritmo elige `next_x = argmax(EI)` —equilibrando buscar donde la media ya es baja y mirar huecos con mucha duda— y lo evalúa en Abaqus.

![Cómo decide el optimizador 'bayesian' actual (2 Procesos Gaussianos + Expected Improvement)](figuras/esquema-bayesian-gp-ei.png)

#### Paso a paso bloque a bloque de `'bayesian'` (`B1` a `B6`)

1. **`B1` Muestreo inicial aleatorio (`n_initial = 5`)**
   - **Entra:** la función objetivo `obj_func` (que llama a `Compute_crit_factor_FFM`), el intervalo `bounds = (L_min, L_max)` y `n_initial` (por defecto `5`).
   - **Se define / calcula:** sortea `5` longitudes uniformes al azar en `bounds` (`x_train`), ejecuta Abaqus para cada una y separa las salidas en tres listas: `y_train` ($t_{CC}$), `y_train_f1` ($t_{SC}$) y `y_train_f2` ($t_{EC}$); inicializa `best_x` y `best_y = min(y_train)`.
   - **Sale:** los 5 puntos iniciales y el mejor valor actual (`best_x`, `best_y`) hacia `B2`.
   - **Qué ocurre en detalle:** sin estos puntos iniciales los GP no tienen datos con los que interpolar. Como `random.uniform` usa el generador global sin semilla fija, cada ejecución parte de 5 longitudes distintas.
   - **Paso a paso interno:**
     1. Genera `x_train = [random.uniform(*bounds) for _ in range(n_initial)]`.
     2. Evalúa `obj_func(x)` (5 simulaciones en Abaqus) y separa `t_CC`, `t_SC` y `t_EC`.
     3. Fija `best_y = min(y_train)` y `best_x` como su longitud asociada.

2. **`B2` Rejilla de candidatas y ajuste de los 2 GP (`gaussian_process`)**
   - **Entra:** `x_train`, `y_train_f1` ($t_{SC}$), `y_train_f2` ($t_{EC}$) y `bounds`.
   - **Se define / calcula:** crea la rejilla fija `x_candidates` de `100` puntos equiespaciados en `bounds` y, para cada candidata `x_pred`, construye la matriz `K` con `rbf_kernel(length_scale=1.0)`, suma regularización `noise = 1e-6`, calcula `K_inv = np.linalg.inv(K)` y obtiene $(\mu_{SC}, \sigma_{SC})$ y $(\mu_{EC}, \sigma_{EC})$.
   - **Sale:** las medias y desviaciones predichas de ambas ramas en los 100 puntos hacia `B3`.
   - **Qué ocurre en detalle:** aquí se aprecia una de las principales limitaciones del código actual: se invierte explícitamente `K` en cada punto y se entrena un GP para $t_{SC}$ aunque en realidad $t_{SC}$ ya se conoce gratis del modelo sin grieta.
   - **Paso a paso interno:**
     1. Crea `x_candidates = np.linspace(bounds[0], bounds[1], 100)`.
     2. Para cada `x_pred`, llama a `gaussian_process` sobre `y_train_f1` y sobre `y_train_f2`.

3. **`B3` Combinación de ramas y cálculo de *Expected Improvement* (`expected_improvement`)**
   - **Entra:** $(\mu_{SC}, \sigma_{SC})$, $(\mu_{EC}, \sigma_{EC})$, `best_y` (mejor factor acoplado real) y `xi = 0.01`.
   - **Se define / calcula:** combina las predicciones en `mean = max(mean_f1, mean_f2)` y `std_dev = |mean - max(mean_f1 - std_dev_f1, mean_f2 - std_dev_f2)|`, calcula `z`, `norm_cdf(z)`, `norm_pdf(z)` y `ei` en las 100 candidatas, y selecciona `next_x = x_candidates[np.argmax(ei_values)]`.
   - **Sale:** la longitud candidata ganadora `next_x` hacia `B4`.
   - **Qué ocurre en detalle:** la curva verde inferior de la figura anterior muestra `ei_values`: vale casi `0` en puntos ya evaluados (sin duda) y alcanza su pico donde coinciden baja media predicha y alta incertidumbre.
   - **Paso a paso interno:**
     1. Evalúa `ei` para cada uno de los 100 puntos de `x_candidates`.
     2. Escoge `next_x` con el máximo `ei`.

4. **`B4` Evaluación de `next_x` en Abaqus y actualización del conjunto**
   - **Entra:** `next_x` y `obj_func`.
   - **Se define / calcula:** lanza `obj_func(next_x)` (1 simulación elástica lineal con grieta XFEM de longitud `next_x` en Abaqus + Betti en Python), añade `(next_x, next_y, next_y_f1, next_y_f2)` a las listas de entrenamiento y actualiza `(best_x, best_y)` si `next_y < best_y`.
   - **Sale:** las listas ampliadas y el nuevo `(best_x, best_y)` hacia `B5`.
   - **Qué ocurre en detalle:** en la versión original sin caché, si `argmax(ei_values)` volvía a señalar una longitud de la rejilla ya evaluada, lanzaba de nuevo la misma simulación en Abaqus (en la Fase 1 el envoltorio `CachedObjective` intercepta esas repeticiones).
   - **Paso a paso interno:**
     1. Ejecuta `[next_y, next_y_f1, next_y_f2] = obj_func(next_x)`.
     2. Añade los datos a `x_train`, `y_train`, `y_train_f1`, `y_train_f2` y actualiza `best_x, best_y` si mejora.

5. **`B5` Contador fijo de iteraciones (`n_iterations = 10`)**
   - **Entra:** el número de iteraciones completadas y `n_iterations` (por defecto `10`).
   - **Se define / calcula:** comprueba si ya se han ejecutado las `10` iteraciones guiadas por EI.
   - **Sale:** si faltan iteraciones, vuelve a `B2` (reajustando ambos GP con el punto nuevo); si ya completó las 10 (15 evaluaciones en total), sale a `B6`.
   - **Qué ocurre en detalle:** no comprueba convergencia ni cota de error; se detiene siempre al agotar exactamente `n_iterations`.
   - **Paso a paso interno:**
     1. Comprueba el contador del bucle `for _ in range(n_iterations):`.
     2. Retorna a `B2` o sale hacia `B6`.

6. **`B6` Salida de `'bayesian'`**
   - **Entra:** `best_x`, `best_y`, `x_train` y `y_train`.
   - **Se define / calcula:** devuelve directamente la tupla `(best_x, best_y, x_train, y_train)` al llamante (o al envoltorio de `minimize_cc` cuando actúa como respaldo).
   - **Sale:** la mejor longitud observada y su factor acoplado junto con todo el historial evaluado.
   - **Qué ocurre en detalle:** al conservar `bayesian_optimization` intacta, en la Fase 1 sirve como referencia histórica exacta y como red de seguridad (*fallback*) cuando `'crossing'` agota presupuesto antes de cerrar.
   - **Paso a paso interno:**
     1. Ejecuta `return best_x, best_y, x_train, y_train`.

#### Diagrama de flujo de `'bayesian'` (`B1`–`B6`)

```mermaid
flowchart TD
    B1["B1. Muestreo aleatorio inicial (5 pts en Abaqus)"]:::prep
    B2["B2. Rejilla de 100 pts y ajuste de 2 GP (t_SC y t_EC)"]:::work
    B3["B3. Combinar ramas y elegir next_x = argmax(EI)"]:::work
    B4["B4. Evaluar next_x en Abaqus y actualizar datos"]:::work
    B5{"B5. ¿Completadas las<br/>10 iteraciones?"}:::decision
    B6["B6. Devolver (best_x, best_y, x_train, y_train)"]:::out

    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> B5
    B5 -->|"no · repetir"| B2
    B5 -->|"sí · fin"| B6

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

### 2.2 Limitaciones observadas

| Observación | Función | Consecuencia |
|---|---|---|
| Arranque aleatorio sin semilla | `bayesian_optimization` | Dos ejecuciones con los mismos datos dieron 3.7411 y 3.7688 |
| Número fijo de iteraciones, sin criterio de parada | `bayesian_optimization` | No se sabe si el resultado ha convergido (issue #9) |
| Candidatos en una rejilla fija de 100 puntos | `bayesian_optimization` | Resolución limitada y puntos repetidos: 4 de 15 análisis en la ejecución del 21 de noviembre |
| Escala del núcleo fija en 1.0, sin normalizar y con media a priori nula | `rbf_kernel`, `gaussian_process` | El comportamiento depende de las unidades y del tamaño del intervalo |
| Desviación combinada heurística | `expected_improvement` | No es la incertidumbre del máximo de dos gaussianas |
| Con desviación nula se toma $z=0$ | `expected_improvement` | La mejora esperada no tiende a su límite correcto |
| $t_{SC}$ se aproxima con un proceso gaussiano | `expected_improvement` | Se modela con incertidumbre algo que se conoce exactamente |
| Inversión explícita de la matriz de covarianzas | `gaussian_process` | Con puntos repetidos la matriz queda casi singular |
| Los valores infinitos entran en el ajuste | `bayesian_optimization` | Un solo valor no finito estropea los dos modelos |

### 2.3 Qué dicen las dos ejecuciones documentadas

El [Anexo A](anexos/A-benchmark-semianalitico.md) compara las ejecuciones del 21 de noviembre y del 4 de diciembre con el modelo semianalítico. Dos cosas son seguras: el mínimo no supera el valor observado el 21 de noviembre, 3.74112…, y la ejecución del 4 de diciembre devolvió un valor al menos un 0.738 % por encima de él. La comparación con el modelo sugiere además que las dos quedaron sobre la rama tensional. Es una hipótesis: de esas ejecuciones sólo se conserva el factor acoplado, no sus dos componentes. Ninguna está contrastada como mínimo. En el ejemplo 1 sí se ha comprobado, con los ODB que ya existían: en $L=3.5$ manda la tensión, y el factor energético vale 3.275.

### 2.4 Por qué fallaron los métodos de gradiente

Israel señala tres causas. El artículo las recoge como características de la función objetivo.

| Causa | Origen |
|---|---|
| No suavidad | $t_{CC}$ es el máximo de dos funciones. En el caso habitual el óptimo está justo en el pico |
| No convexidad | $t_{EC}$ puede tener mínimos interiores y, con varios parámetros, varios valles |
| Ruido | El análisis con grieta introduce error numérico a pequeña escala |

Un método de gradiente aplicado directamente a $t_{CC}$ oscila alrededor del pico, puede quedarse en un mínimo local y deriva ruido. La propuesta de esta fase no intenta arreglar ese método: cambia el problema que se le plantea.

## 3. La estructura que se puede explotar

La formulación del problema se presenta en [Fundamentos, §3.3](01-fundamentos-comunes.md#33-cumplimiento-simultáneo-e-iniciación).

> [!NOTE]
> **¿Por qué buscamos el mínimo de un máximo ($\min_l \max(t_{SC}, t_{EC})$)?**
>
> Buscamos el **factor de carga más pequeño** ($t_c$) que rompe la pieza, pero el problema tiene dos niveles distintos:
> 1. **El `max` por dentro (para una longitud fija $l$):** para que nazca una grieta de longitud $l$ deben cumplirse **las dos condiciones a la vez**: $t \ge t_{SC}(l)$ **y** $t \ge t_{EC}(l)$. Por ejemplo, en el Ejemplo 1 ($L = 3.5$), la tensión exige $t_{SC} = 3.90$ y la energía $t_{EC} = 3.28$: con $t = 3.28$ se cumple la energía pero todavía no la tensión, así que hace falta subir hasta el **mayor** de los dos: $t_{CC}(3.5) = \max(3.90, 3.28) = 3.90$.
> 2. **El `min` por fuera (eligiendo la longitud $l$):** al ir aumentando la carga desde $t = 0$, la grieta salta por primera vez con aquella longitud $l_c$ que necesite **menos** carga total para cumplir ambas condiciones simultáneamente:
>    $$t_c = \min_{l > 0} t_{CC}(l) = \min_{l > 0} \Big[\max\big(t_{SC}(l),\ t_{EC}(l)\big)\Big]$$
>    En la placa con taladro, en $L = 0.5$ manda la energía ($\max \approx 5.8$), en $L = 3.5$ manda la tensión ($\max = 3.90$), y el **mínimo de esa curva superior** ocurre en el cruce $l_c \approx 2.03$, donde $t_c \approx 3.74$.
>
> **¿Y los otros `max` que aparecen en la estrategia `'crossing'`?** Cumplen tres papeles sencillos:
> - **$F_{\sup}(l) = \max(t_{SC}(l),\ e^{\eta} t_{EC}(l))$:** es el mismo criterio acoplado, «inflando» $t_{EC}$ con el margen de ruido $\eta$ para obtener una cota superior segura.
> - **Cota inferior de celda $L_{[u,v]} = \max\!\left(t_{SC}(u),\ e^{-\eta(v)}\sqrt{DE(u)/RE(v)}\right)$:** como $t_{CC}(l)$ no puede bajar ni del suelo tensional ni del suelo energético en $[u, v]$, nos quedamos con el suelo más alto (`max`) porque es la cota inferior más ajustada.
> - **Brecha $\max(0,\ (F_{\sup} - L)/L)$:** simplemente evita devolver una brecha negativa cuando la cota inferior $L$ ya supera a $F_{\sup}$.

1. **$t_{SC}(l)$ se conoce entera con un análisis — y la importancia de usar el criterio puntual.** Es barata porque sale de una única simulación sin grieta. Con el **criterio puntual** de Leguillon ($t_{SC}(l) = \sigma_c / \min_{x \in [0, l]} \sigma_{nn}(x)$), $t_{SC}(l)$ **nunca decrece con $l$, sea cual sea la geometría** (taladro, entalla, polilínea curva o varios concentradores). Conviene no confundir $\sigma_{nn}(x)$ con $t_{SC}(l)$: la tensión $\sigma_{nn}(x)$ sí puede subir y bajar libremente según la geometría, pero al alargar la grieta los tramos están **anidados** ($[0, l_1] \subset [0, l_2]$). Por ejemplo, si en $[0, 1]$ la tensión cae de $100$ a $50$ y en $(1, 2]$ vuelve a subir a $120$ por otro concentrador, el mínimo en $[0, 2]$ **sigue siendo $50$** (porque el punto de $50$ sigue dentro de la grieta): el denominador nunca puede crecer y $t_{SC}(l)$ sólo puede subir o quedarse en meseta. **Por eso el criterio puntual (y también el criterio combinado/cuadrático puntual de la Fase 2) es tan valioso para optimizar:** garantiza de forma independiente de la geometría la poda exacta (punto 3), la reducción del problema al primer cruce (punto 4) y las cotas sin análisis (punto 5). Cuando en la Fase 2 se elige el criterio promediado (`STRESS_CRITERION = 'average'`, donde la media sí puede subir y hacer bajar $t_{SC}$), `'crossing'` detecta automáticamente el descenso antes de lanzar ningún análisis con grieta (`Subárbol C1.2`) y conmuta a su **modo no monótono determinista** (desactiva la poda estricta, aplica el filtro barato $\min_{l'\ge l_0} t_{SC}(l') \ge b$ y refina los valles con sección áurea/Brent), reservando `'bayesian'` como respaldo sólo si agota el presupuesto sin cerrar.
2. **Cada rama es más regular que su máximo.** En el continuo, $t_{EC}$ es suave. $t_{SC}$ es continua y no decreciente; puede tener quiebros donde cambia el punto que da el mínimo de tensión. El pico de $t_{CC}$ aparece al tomar el máximo. La $t_{EC}$ que calcula Abaqus puede no ser suave: es lo que mide F1-T1.
3. **Poda exacta.** Si en una longitud $l_0$ ya se cumple $t_{SC}(l_0)\ge t_{EC}(l_0)$, ninguna longitud mayor puede mejorar: para $l\ge l_0$, $t_{CC}(l)\ge t_{SC}(l)\ge t_{SC}(l_0)=t_{CC}(l_0)$. Sólo necesita que $t_{SC}$ no decrezca. Con un criterio tensional sin esa garantía, como el promediado de la Fase 2, queda una regla más débil, que sirve de filtro: ninguna longitud $l\ge l_0$ puede mejorar un valor $b$ ya encontrado si $\min_{l'\ge l_0}t_{SC}(l')\ge b$. Ese mínimo sale del mismo perfil y no cuesta análisis. Con el criterio puntual las dos reglas coinciden. El resto de la estrategia `'crossing'` sí necesita que $t_{SC}$ no decrezca (apartado 7.3).
4. **Reducción del problema.** Si en $l_{min}$ manda la energía y $l^\star$ es la primera longitud en la que las dos ramas se igualan, el mínimo está en $[l_{min}, l^\star]$ y ahí $t_{CC}=t_{EC}$. El problema se reduce a **minimizar $t_{EC}$ en un intervalo acotado por una raíz**. Dentro de ese intervalo el mínimo puede estar en el propio cruce o en un mínimo interior de $t_{EC}$; hay que comparar los dos.
5. **Cota de la carga sin análisis.** Si $a$ es una longitud en la que manda la energía, el mínimo en $[a, l_{max}]$ no baja de $t_{SC}(a)$, porque ahí $t_{CC}\ge t_{SC}\ge t_{SC}(a)$. Cualquier valor ya evaluado queda, como mucho, a esa distancia del mínimo de ese tramo. Es la base del criterio de parada del apartado 7.
6. **Cota en todo el intervalo, con una hipótesis más.** Al alargar una grieta por el mismo camino, con las mismas cargas y las caras libres, la energía liberada $RE$ no decrece: los desplazamientos admisibles con la grieta corta lo siguen siendo con la larga, y la energía potencial de equilibrio no puede subir. Entonces, entre dos longitudes ya evaluadas $u\lt v$, $t_{CC}(l)\ge\max\{t_{SC}(u),\ \sqrt{DE(u)/RE(v)}\}$, porque en esa celda la energía disipada no baja de la de $u$ y la liberada no sube de la de $v$. Es una cota inferior en cada celda y, tomando la menor, en todo el intervalo. Necesita también que la energía disipada no decrezca con la longitud, que se cumple si la grieta larga contiene a la corta. Apartado 7.2.
7. **Gradiente físico.** $dRE/dl=G(l)$, la tasa de liberación de energía en la punta, por unidad de espesor y con una sola punta que avanza. El apartado 5.1 relaciona esta tasa con la pendiente de $t_{EC}$.
8. **Escala.** En un concentrador más débil que una grieta, $t_{EC}\to\infty$ cuando $l\to0$: si $RE\sim l^{2\lambda}$, hace falta $\lambda>1/2$, y un taladro tiene $\lambda=1$. Conviene trabajar con $\ln l$ y con los logaritmos de los factores: las leyes de potencia de las grietas cortas pasan a ser rectas y la función de cruce sólo diverge de forma logarítmica. En un incremento desde una grieta que ya existe, como en la Fase 3, $t_{EC}$ tiende a un valor finito.

**Dónde buscar el mínimo.** Los perfiles de $t_{SC}$ y $t_{EC}$ determinan qué longitudes hay que comparar.

| Caso | Condición y consecuencia |
|---|---|
| **Cruce** | Si $t_{EC}$ decrece desde el extremo izquierdo hasta el cruce y $t_{SC}$ no decrece en el intervalo, el cruce es un mínimo global del intervalo. Con pendientes opuestas, $t_{CC}$ tiene un mínimo con un quiebro. Una meseta tensional a la derecha puede dar otras longitudes con el mismo valor. |
| **Mínimo de la rama energética** | Si un mínimo local de $t_{EC}$ queda por encima de $t_{SC}$, también es un mínimo local de $t_{CC}$. Si es interior y derivable, $G(l)=G_{inc}(l)$ por la relación del apartado 5.1. |
| **Varios candidatos** | Se comparan los valores de $t_{CC}$ en los cruces y mínimos locales pertinentes y en los extremos del intervalo admisible. |

![Escenarios del mínimo de la carga acoplada](figuras/escenarios-minimo.png)

Lo que la estructura **no** da por sí sola:

- Que la raíz que se encuentre sea el primer cruce. Entre dos puntos evaluados puede haber más de uno. La estrategia lo trata como una hipótesis declarada y acota su efecto con el punto 5.
- Que no haya cruce porque el barrido no lo vea. Entre dos puntos donde manda la energía puede haber dos cruces.
- Que un cambio de signo encierre una raíz. Si $t_{EC}$ es escalonada, puede encerrar un salto de una rama a la otra sin que haya una longitud en la que se igualen. El resultado habla entonces de transición entre ramas, no de raíz.

Función de cruce propuesta:

$$h(l)=\ln t_{SC}(l)-\ln t_{EC}(l)$$

Es negativa donde manda la energía y positiva donde manda la tensión. Una alternativa equivalente en signo es $t_{SC}^2\,G_{inc}-G_c$.

Cómo responde esta estructura a las tres causas del apartado 2.4:

| Causa | Respuesta |
|---|---|
| No suavidad | No se deriva ni se interpola $t_{CC}$. Se busca la raíz de $h$ y, si hace falta, el mínimo de $t_{EC}$, que son más regulares |
| No convexidad | Barrido inicial, poda exacta y comparación explícita de candidatos. Con varios parámetros, exploración global antes del refinamiento |
| Ruido | Se mide antes de elegir tolerancias. Métodos de intervalo, que sólo usan signos y comparaciones. La tolerancia nunca baja de la resolución medida |

## 4. Métodos considerados

Síntesis de los dosieres [R2](anexos/investigacion/R2-optim-estructura-cc.md) y [R3](anexos/investigacion/R3-optim-metodos-generales.md). Las cifras de evaluaciones del Anexo A son del modelo semianalítico, con la misma condición de parada para todos: el intervalo que acota la solución mide 0.01 o menos. Los métodos de raíz cuentan además los dos extremos del intervalo inicial.

### 4.1 Una variable

| Método | Derivadas | Trata el pico | Ruido | Evaluaciones | Fuente |
|---|---|---|---|---|---|
| Bisección sobre $h$ | No | Sí | Robusta si los signos son fiables | $\lceil\log_2(\text{ancho}/\text{tol})\rceil$ más los dos extremos: 11 en el Anexo A | — |
| Illinois | No | Sí | Interpolación sensible | 10 en el Anexo A | [Dowell y Jarratt (1971)](10-referencias.md#dowell1971) |
| Brent para raíces | No | Sí | Robusta si los signos son fiables | 7 en el Anexo A | [Brent (1973)](10-referencias.md#brent1973) |
| ITP | No | Sí | Igual que bisección | No más que bisección, con su parámetro de holgura nulo | [Oliveira y Takahashi (2021)](10-referencias.md#oliveira2021) |
| Sección áurea sobre $t_{CC}$ | No | Sí | Moderada | 15 en el Anexo A | [Kiefer (1953)](10-referencias.md#kiefer1953) |
| Brent para mínimos sobre $t_{CC}$ | No | La parábola se degrada en el pico | Moderada | Variable | [Brent (1973)](10-referencias.md#brent1973) |
| Newton acotado sobre $h$ con $G$ | Sí | Sí | Sensible al error de $G$ | Por medir en F1-T8. No está garantizado que sean menos que con Brent | [01](01-fundamentos-comunes.md) |
| Bayesiana actual | No | Sí, con dos modelos | Regularización fija | 15 | [García y Mantič (2025)](10-referencias.md#garcia2025) |

### 4.2 Varias variables

| Familia | Idea | Necesita gradiente | Valoración para este proyecto | Fuente |
|---|---|---|---|---|
| Epígrafe + SQP | $\min z$ sujeto a $t_{SC}\le z$, $t_{EC}\le z$ | Sí, o diferencias finitas | Elimina el máximo, no la no convexidad ni el ruido. Implementación larga | [Nocedal y Wright (2006)](10-referencias.md#nocedal2006), [Polak (1997)](10-referencias.md#polak1997) |
| Dirección de norma mínima | Con las dos ramas activas, descender por la combinación convexa de gradientes de norma mínima. Fórmula cerrada para dos funciones | Sí | Barata de programar. Útil como refinamiento local si hay gradientes | [Clarke (1983)](10-referencias.md#clarke1983) |
| Suavizado del máximo | Sustituir el máximo por una función suave y aplicar cuasi-Newton | Sí | Introduce sesgo y no arregla el ruido | [Kreisselmeier y Steinhauser (1979)](10-referencias.md#kreisselmeier1979) |
| Métodos no suaves | *Bundle*, muestreo de gradientes, BFGS no suave | Subgradientes | Demasiadas evaluaciones para 10–30 análisis | [Mäkelä (2002)](10-referencias.md#makela2002), [Burke y coautores (2005)](10-referencias.md#burke2005) |
| Búsqueda directa | Nelder–Mead, búsqueda por patrones, MADS | No | Simple y tolerante. Lenta y sin garantía global | [Nelder y Mead (1965)](10-referencias.md#nelder1965), [Audet y Dennis (2006)](10-referencias.md#audet2006) |
| Modelos por componente | Modelar cada rama y usar el máximo conocido para dar el paso (*manifold sampling*) | No | Es la familia sin derivadas pensada para este tipo de función. Compleja de implementar completa | [Khan, Larson y Wild (2018)](10-referencias.md#khan2018), [Larson y Menickelly (2024)](10-referencias.md#larson2024) |
| Bayesiana compuesta | Modelar sólo la parte cara y componer con la función exterior conocida | No | Encaja con $t_{SC}$ conocida. Opción global natural | [Astudillo y Frazier (2019)](10-referencias.md#astudillo2019) |
| Anidada | Bucle exterior sobre ángulo y posición; cruce en longitud dentro | No | Interpretable y coherente con la doble minimización de la literatura. Cara | [Yosibash y coautores (2006)](10-referencias.md#yosibash2006) |

Para el ruido, [Moré y Wild (2011](10-referencias.md#more2011), [2012)](10-referencias.md#more2012) dan la regla para estimar su nivel y elegir el paso de las diferencias finitas: con error $\varepsilon$ y curvatura $M_2$, el paso óptimo progresivo es del orden de $\sqrt{\varepsilon/M_2}$. Si $\varepsilon$ acota el error absoluto de la función y $M_2$ su segunda derivada, el error de la diferencia progresiva no pasa de $M_2d/2+2\varepsilon/d$ y el paso que lo minimiza es $2\sqrt{\varepsilon/M_2}$. Con diferencias centradas el exponente pasa a $1/3$. Por debajo de ese paso la derivada numérica es ruido. Sobre un salto de la función no hay derivada que recuperar, se elija el paso que se elija.

### 4.3 Qué hace la literatura del criterio acoplado

| Enfoque | Cómo localiza el mínimo | Fuente |
|---|---|---|
| Asintótico | Fórmula cerrada del cruce. Válido si $l_c$ es pequeña frente a la geometría; aquí $l_c\approx2R$ y no lo es | [Leguillon (2002)](10-referencias.md#leguillon2002) |
| Semianalítico | Curvas analíticas y resolución de una ecuación | [Sapora y coautores (2018)](10-referencias.md#sapora2018), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| Elementos finitos completos | Barrido de longitudes y cruce de curvas | [Doitrand, Martin y Leguillon (2020)](10-referencias.md#doitrand2020) |
| Un modelo por longitud | La línea de la grieta se parte en 60 tramos y se construyen 60 modelos, cada uno con una costura (*seam*) sobre los primeros tramos. Un análisis por modelo y la curva completa. El artículo y la descripción del código lo llaman liberación sucesiva de nodos; el script público construye y malla un modelo por longitud | [Jiménez-Alfaro y coautores (2026)](10-referencias.md#jimenezalfaro2026), código AbaFracCC, leído el 8 de diciembre |
| Tres cálculos y ley de escala | Un análisis sin grieta y dos con grieta, con los que se ajusta una ley de efecto de tamaño. Sus autores dan un error menor del 1.5 % en sus cuatro casos | [Martin y Carrère (2023)](10-referencias.md#martin2023), leído por un asistente |
| Optimización bayesiana | Modelos sustitutos separados por criterio | [García y Mantič (2025)](10-referencias.md#garcia2025) |

No se ha encontrado un trabajo que aplique Newton, simplex o algoritmos genéticos a la minimización del criterio sobre la longitud. La búsqueda no es exhaustiva.

## 5. Información de gradiente

### 5.1 Qué ofrece la física

Para una sola punta que avanza por un camino fijo, a carga de referencia y por unidad de espesor, $G(l)=dRE/dl$ donde existe la derivada. Si el salto parte de longitud cero y $RE(0)=0$, la tasa incremental es la media de la diferencial a lo largo del salto. Aquí $a$ es la variable de integración.

$$G_{inc}(l)=\frac{RE(l)}{l}=\frac{1}{l}\int_0^l G(a)\,da.$$

Con tenacidad constante y $G_{inc}>0$, se tiene $t_{EC}^2=G_c/G_{inc}$. Derivar $RE/l$ da $G'_{inc}=(G-G_{inc})/l$. La pendiente relativa del umbral energético resulta

$$\frac{d\ln t_{EC}}{dl}
=\frac{t'_{EC}}{t_{EC}}
=\frac{1}{2l}\left(1-\frac{G(l)}{G_{inc}(l)}\right).$$

El umbral energético baja si $G>G_{inc}$, tiene pendiente nula si son iguales y sube si $G<G_{inc}$. La Fase 3 aplica esta relación al estado de la punta tras la iniciación. [Fase 3, §4.1](05-fase3-crecimiento-de-grieta.md#41-qué-pasa-justo-después-del-salto).

| Derivada | Expresión | Coste |
|---|---|---|
| $t_{SC}$ respecto de $l$ | Del perfil de tensiones sin grieta | Nulo |
| $t_{EC}$ respecto de $l$ | $\dfrac{t_{EC}}{2}\left(\dfrac1l-\dfrac{G}{RE}\right)$ | Hay que obtener $G$ |
| La función de cruce $h$ respecto de $l$ | $\dfrac{t_{SC}'}{t_{SC}}-\dfrac{1}{2l}+\dfrac{G}{2\,RE}$ | El primer término vale cero mientras manda un mínimo de tensión anterior, y no existe donde cambia el punto que manda |
| Respecto del ángulo o del punto de inicio | No hay una expresión de punta: cambia todo el camino | Diferencias finitas, un análisis por parámetro |

### 5.2 Qué ofrece Abaqus

Según el dosier [R4](anexos/investigacion/R4-abaqus-capacidades.md), con la documentación de Abaqus 2025:

| Vía para obtener $G$ | Disponible en el modelo 2D actual | Observación |
|---|---|---|
| Integral de contorno con XFEM | **No** | Documentada sólo para elementos 3D y grieta estacionaria |
| Grieta estacionaria con enriquecimiento de punta | **No** | No se enumeran elementos 2D |
| Salida `ENRRTXFEM` del enfoque XFEM-LEFM con VCCT | **Por comprobar** | Da la tasa de liberación de energía en la punta. Habría que definir la grieta con un criterio de fractura de tenacidad inalcanzable en lugar del daño actual |
| Diferencias de $RE$ entre longitudes ya evaluadas | Sí | Sin coste extra. Limitada por el ruido |
| Apertura de grieta cerca de la punta (`CRKDISP`) | Por comprobar | Sin enriquecimiento de punta la precisión local es limitada |
| Grieta convencional con malla adaptada e integral $J$ | Sí, pero con otra malla | Sirve como referencia de validación, no dentro del bucle |

### 5.3 Decisión

El gradiente es un **objeto de estudio**, no un requisito de la estrategia principal. La tarea F1-T8 decide si se usa:

- Si $G$ obtenida por alguna vía coincide con la pendiente de $RE$ medida en el barrido dentro del ruido, se evalúa en un prototipo de estudio si Newton acotado e interpolación de Hermite de $RE$ mejoran realmente a `'crossing'` a igualdad de precisión (sin añadir estrategias públicas adicionales en Fase 1 salvo decisión posterior con Israel).
- Si no, se documenta el motivo y la estrategia determinista principal (`'crossing'`) sigue sin derivadas.

Tres salvaguardas, se use la vía que se use:

- Newton sólo propone el siguiente punto. Si la derivada es dudosa, hay un quiebro de $t_{SC}$ o el paso no reduce bastante el intervalo, se biseca.
- $G$ se contrasta con una referencia independiente, como la integral $J$ en una malla conforme. Comparar una diferencia de energías con la pendiente de esas mismas energías no valida nada.
- La interpolación de Hermite no debe producir una energía liberada que decrezca con la longitud.

Para ángulo y posición se usan diferencias finitas con el paso que indique el ruido medido.

## 6. Estrategias que se implementan

Para mantener la arquitectura simple, generalizable y mantenible, la Fase 1 se centra en **únicamente dos estrategias** seleccionables mediante `OPTIMIZER` / `OPTIMIZER_FALLBACK`:

| Valor de `OPTIMIZER` | Papel | Qué hace | Tarea |
|---|---|---|---|
| **`'crossing'`** | **Principal determinista** | Válida para cualquier geometría y criterio: con $t_{SC}$ no decreciente (puntual o cuadrático), barrido corto, poda exacta, raíz de $h$ con Brent, sonda de pendiente, valles y cotas; si $t_{SC}$ decrece (`'average'`), cambia automáticamente a modo no monótono determinista (barrido completo + filtro barato + refinamiento de valles por sección áurea/Brent) | F1-T5 |
| **`'bayesian'`** | **Respaldo (*fallback*)** | El optimizador bayesiano actual (`bayesian_optimization`), sin modificar. Se mantiene como valor por defecto inicial hasta validar (decisión D1) y como respaldo automático si `'crossing'` agota el presupuesto antes de cerrar | F1-T2 |

> **Por qué no se exponen 5 estrategias en Fase 1:**
> - La **sección áurea** no se expone como estrategia pública aparte (`'golden'`): ya vive integrada como rutina interna dentro de `'crossing'` para refinar valles (con ruido $\eta$ o en modo no monótono).
> - El **gradiente** (`F1-T8`) queda estrictamente como estudio de viabilidad para responder a la pregunta de la hoja de ruta, sin añadir otra bandera pública.
> - **`'bayesian_composite'`** (`§8` / `F1-T9`) se conserva documentada únicamente como **ampliación / trabajo futuro** (para optimización simultánea de $\ge 3$ parámetros o evaluación en paralelo). En Fase 2, los problemas de 2 parámetros reutilizan la misma estrategia `'crossing'` dentro de `'nested'` (`§9`).

Por qué `'crossing'` es la apuesta principal:

- Usa exactamente la estructura del problema. Sus dos parámetros tienen un significado directo: los puntos del barrido inicial y el margen de ruido, que se mide.
- Es determinista: dos ejecuciones dan lo mismo.
- Tiene criterio de parada y devuelve, con el punto, el intervalo del cruce y cuánto puede quedar el mínimo por debajo de él en cada tramo.
- En el modelo semianalítico, el procedimiento completo gasta 8 evaluaciones, frente a las 15 actuales. El método de Brent solo, desde los extremos del intervalo y sin barrido ni comprobaciones, gasta 7: son dos procedimientos distintos.

Qué no promete:

- No mejora mucho la precisión de la carga en este ejemplo, porque $t_c$ es poco sensible a $l_c$.
- No certifica el mínimo global si $t_{EC}$ tiene un valle estrecho entre puntos del barrido. Ningún muestreo finito puede hacerlo sin hipótesis adicionales. Con la hipótesis de que la energía liberada no decrece con la longitud sí se puede acotar el mínimo de todo el intervalo, pero cerrar esa cota cuesta análisis (apartado 7.2).
- No detecta por sí sola que haya varios cruces. Da una cota de su efecto.
- No resuelve por debajo del ruido de la energía. Si $t_{EC}$ es un diente de sierra y se ha declarado un margen de ruido, localiza el cruce hasta los bordes de la banda de ruido y lo dice: seguir sería perseguir un artefacto. Sin margen lo persigue, y puede agotar el presupuesto.


### 6.1 Esquema general de la mejora de optimización (Fase 1)

Antes de entrar en el detalle matemático de cada estrategia, este esquema general muestra **qué ocurre paso a paso** cuando se lanza una optimización en la Fase 1 a través del punto de entrada único `minimize_cc` (arquitectura en [02, Subesquema 2C](02-arquitectura-y-configuracion.md)).

**Hilo conductor (Ejemplo 2 — placa con taladro):** placa 2D elástica lineal con taladro de radio $R = 1.0$ (`OpenHoleLongDEF-fmesh-00.inp`), resistencia crítica a tracción $\sigma_c = 70.0$, tenacidad en modo I $G_{c1} = 0.4$ e intervalo de longitudes de grieta candidatas $L \in [0.1, 5.0]$. Buscamos la longitud de salto $l_c$ y el factor de carga mínimo $t_c = \min_L \max(t_{SC}(L), t_{EC}(L))$ (en la ejecución de referencia, $l_c \approx 2.03$ y $t_c \approx 3.74$, frente a 15 análisis en el optimizador actual).

> **Leyenda de estado respecto al código actual (`main`):**
> - 🟢 **`[NUEVO]`** — pieza o estrategia añadida en la Fase 1.
> - 🟠 **`[AMPLIADO]`** — pieza existente en `main` extendida con nuevos argumentos o controles.
> - ⚪ **`[SIN CAMBIOS]`** — pieza existente que se mantiene intacta como referencia o respaldo.

#### Paso a paso bloque a bloque (Esquema general · bloques `O1` a `O7`)

1. **`O1` Preparación sin grieta y perfil de tensiones (`ensure_uncracked_job` + `stress_profile`) · 🟢 `[NUEVO]`**
   - **Entra:** el modelo de entrada `model_1` (archivo `.inp`, paso `Loading` y material), los extremos del camino candidato máximo (`p1 = (1.0, 0.0, 0.0)` y `p2_max = (6.0, 0.0, 0.0)`) y `config` (instantánea validada de `FFMConfig`, [02, Subesquema 2B](02-arquitectura-y-configuracion.md)).
   - **Se define / calcula:** resuelve o valida mediante huella SHA-256 el cálculo elástico sin grieta (`-EC-without.odb`) y lee una sola vez las tensiones normales $\sigma_{nn}(s)$ sobre todo el tramo $[0, L_{\max}]$ para construir `profile` (el perfil tensional reutilizable $t_{SC}(l)$) y medir la resolución de malla (mayor cuerda de elemento cortada en $[L_{\min}, L_{\max}]$).
   - **Sale:** el objeto `profile` (función barata $t_{SC}(l)$, dominio donde es finita, bandera de monotonía `non_decreasing` y resolución en longitud) hacia `O2` y `O3`.
   - **Qué ocurre en detalle:** hoy el optimizador bayesiano vuelve a muestrear las tensiones en Abaqus en cada evaluación y además entrena un Proceso Gaussiano para aproximar $t_{SC}(l)$. Al extraer `profile` una única vez antes de empezar a optimizar, $t_{SC}(l)$ pasa a ser exacta, gratuita y coherente entre la estrategia, la traza y el núcleo `Compute_crit_factor_FFM`.

2. **`O2` Configuración y envoltorio (`FFMConfig` + `CachedObjective`) · 🟢 `[NUEVO]`**
   - **Entra:** la función objetivo `objective(x)`, los límites `bounds` (p. ej. `(0.1, 5.0)`), `config` (`FFMConfig`), `profile`, la ruta de traza `trace_path` (p. ej. `compFiles/ffm-trace.json`) y la devolución de llamada `on_best` (que guarda el ODB de la mejor evaluación).
   - **Se define / calcula:** valida las banderas antes de lanzar nada y envuelve `objective` en `CachedObjective`, que gestiona: (a) caché por clave física redondeada a 12 cifras significativas (`EVALUATION_CACHE`), (b) contador de presupuesto (`MAX_EVALUATIONS`), (c) escritura atómica de `ffm-trace.json` tras cada evaluación (`EVALUATION_TRACE`), y (d) selección unificada de la mejor candidata (`on_best`).
   - **Sale:** el objeto `problem` (objetivo envuelto listo para cualquier estrategia, sin que ésta necesite conocer Abaqus ni el sistema de archivos) hacia `O3`.
   - **Qué ocurre en detalle:** separa por completo la ingeniería del sistema (caché, presupuesto, JSON estricto, guardado del ODB) de la lógica matemática de los optimizadores. Así todas las estrategias comparten la misma contabilidad de análisis (`requests`, `cache_hits`, `launches`) y se pueden probar también sin Abaqus repitiendo una traza grabada.

3. **`O3` Selector de estrategia y dimensión (`minimize_cc`) · 🟢 `[NUEVO]`**
   - **Entra:** `problem` (con `bounds`, `profile` y presupuesto) y `config.OPTIMIZER` (bandera que elige la estrategia primaria).
   - **Se define / calcula:** inspecciona el número de variables de diseño en `bounds` (1 variable en Fase 1; 2 o más en Fase 2) y comprueba que la estrategia elegida en `OPTIMIZER` sea compatible con esa dimensión.
   - **Sale:** la ejecución delegada en la estrategia correspondiente en `O4`:
     - `'crossing'` → **estrategia determinista principal** (árbol principal y subárboles de la **sección 7**, `C1`–`C7`, con modo monótono y modo no monótono).
     - `'bayesian'` → **respaldo / legado** (`bayesian_optimization` intacta, **⚪ `[SIN CAMBIOS]`**, [02, Subesquema 1B](02-arquitectura-y-configuracion.md)).
     - Varios parámetros en Fase 2 (`'nested'`, que usa `'crossing'` en el bucle interior) → **árbol multiparámetro `MP1`–`MP7`** (sección 9). *(La ampliación futura `'bayesian_composite'` para $\ge 3$ parámetros se documenta aparte en la sección 8.)*
   - **Qué ocurre en detalle:** permite cambiar de algoritmo cambiando una sola palabra en `FFMConfig(OPTIMIZER=...)` sin tocar el script del problema ni las funciones de Abaqus.

4. **`O4` Estrategia primaria de búsqueda · 🟢 `[NUEVO]` / ⚪ `[SIN CAMBIOS]`**
   - **Entra:** `problem` (límites, perfil de tensiones `profile` y presupuesto disponible) y los parámetros propios de la estrategia (p. ej. `CROSSING_SWEEP_POINTS`, `CROSSING_NOISE_MARGIN`, `LENGTH_TOLERANCE`, `FACTOR_TOLERANCE`).
   - **Se define / calcula:** decide qué longitud candidata `x` (p. ej. $L = 1.45$) conviene evaluar a continuación aprovechando la estructura de $t_{SC}$ y $t_{EC}$ (o la mejora esperada en bayesiana), comprueba sus criterios de parada y acota el error mediante brechas.
   - **Sale:** en cada iteración, una candidata `x` hacia `O5`; cuando termina (por tolerancia, ruido, límite numérico, no aplicabilidad o presupuesto agotado), entrega su resultado parcial o final hacia `O6`.
   - **Qué ocurre en detalle:** es el único bloque que cambia al conmutar `OPTIMIZER`. En `'crossing'` necesita unos 8 análisis en el modelo suave frente a los 15 fijos actuales; además devuelve información rica sobre por qué se detuvo y si conviene lanzar un respaldo.

5. **`O5` Evaluación con caché, Abaqus y traza (`CachedObjective.evaluate`) · 🟠 `[AMPLIADO]`**
   - **Entra:** una candidata `x` propuesta por `O4`.
   - **Se define / calcula:** primero busca la clave de `x` en caché. Si ya existe, devuelve el registro sin gastar presupuesto ni llamar a Abaqus (`cache_hits += 1`). Si es nueva, consume 1 unidad de presupuesto (`launches += 1`), llama a `Compute_crit_factor_FFM` (que inserta la grieta XFEM, corre Abaqus, lee `RE` con signo y `DE`, y toma $t_{SC}$ directamente de `profile`), escribe el evento en `ffm-trace.json` y, si mejora a la mejor candidata según la regla común, dispara `on_best` para copiar el ODB.
   - **Sale:** el registro `Evaluation` (`x`, `t_cc`, `t_sc`, `t_ec`, `status`, `details`) de vuelta a `O4`.
   - **Qué ocurre en detalle:** en la ejecución histórica del Ejemplo 2, el optimizador bayesiano repitió 4 de las 15 longitudes; aquí la caché intercepta al instante cualquier repetición. Además, si la energía liberada es claramente negativa ($RE < -\varepsilon_{RE} T$) o Abaqus falla, el error se registra en la traza y se propaga sin enmascararlo.

6. **`O6` Decisión de respaldo (`OPTIMIZER_FALLBACK`) · 🟢 `[NUEVO]`**
   - **Entra:** el resultado devuelto por la estrategia primaria (`O4`) y las banderas `OPTIMIZER_FALLBACK` y `MAX_EVALUATIONS`.
   - **Se define / calcula:** comprueba únicamente tres condiciones: (1) que el resultado primario tenga `fallback_recommended == True` (en `'crossing'`, principalmente por agotar el presupuesto antes de cerrar la búsqueda en barrido, cruce o valle, o por falta de requisitos de entrada), (2) que `OPTIMIZER_FALLBACK` no sea `None` ni coincida con `OPTIMIZER` (habitualmente `'bayesian'`), y (3) que el respaldo disponga de presupuesto (cuota fija `5 + 10` para `'bayesian'` en 1D de primer nivel; presupuesto restante de `MAX_EVALUATIONS` dentro de `'nested'` en Fase 2).
   - **Sale:** si las tres condiciones se cumplen (y no se ha lanzado ya un respaldo), ejecuta **una sola vez** la estrategia de respaldo pasando por el mismo bucle `O4 ↔ O5` (reutilizando la caché) y fusiona las evaluaciones de ambas; en caso contrario, pasa directamente a `O7`.
   - **Qué ocurre en detalle:** evita tanto los fallos silenciosos como los respaldos innecesarios: por ejemplo, si `'crossing'` se detiene porque ha llegado al límite de ruido de la malla (`resolución insuficiente`), no pide respaldo porque otra estrategia tampoco podría resolver por debajo del ruido.

7. **`O7` Empaquetado de `OptimizationResult` y salida · 🟢 `[NUEVO]`**
   - **Entra:** todas las evaluaciones acumuladas (con sus tres factores `t_cc`, `t_sc`, `t_ec`), el ganador final según la regla de selección (menor $F_{\sup}$ con desempate estable), los contadores (`requests`, `cache_hits`, `launches`), las brechas y el motivo de parada.
   - **Se define / calcula:** construye el objeto `OptimizationResult` (contrato en [02, Subesquema 2C](02-arquitectura-y-configuracion.md)), escribe el bloque `"result"` final en `ffm-trace.json` y expone `result.lengths()`, `result.factors()` y las series `t_sc`/`t_ec` para `CrackResults.show`.
   - **Sale:** `OptimizationResult` hacia el script del ejemplo (`example2.py`) y hacia `src/modVisualization.py` (que, si el ejemplo activa `PLOT_CRITERIA_CURVES=True`, exporta además la gráfica de **ambos criterios $t_{SC}(L)$ y $t_{EC}(L)$ frente a $L$** en `criteria-vs-length.png` sin análisis extra).
   - **Qué ocurre en detalle:** garantiza que el punto devuelto por consola, la traza en JSON, el ODB guardado en `compFiles/visualization/crack.odb` y las gráficas de criterios apunten exactamente a la misma candidata, indicando siempre qué estrategia la produjo y con qué certeza (brechas y escenario).

#### Diagrama general (Fase 1 · Optimización)

```mermaid
flowchart TD
    O1["O1. Preparación sin grieta y perfil t_SC"]:::nuevo
    O2["O2. Configuración y envoltorio"]:::nuevo
    O3["O3. Selector de estrategia y dimensión"]:::nuevo
    O4["O4. Estrategia de búsqueda<br/>('crossing' §7 · 'bayesian' legado · 'nested' §9)"]:::ampliado
    O5["O5. Evaluación con caché, Abaqus y traza"]:::ampliado
    O6{"O6. ¿Pide respaldo<br/>con presupuesto?"}:::nuevo
    O7["O7. Resultado final (OptimizationResult)"]:::nuevo

    O1 --> O2
    O2 --> O3
    O3 --> O4
    O4 -->|"candidata x"| O5
    O5 -->|"Evaluation"| O4
    O4 -->|"fin de estrategia"| O6
    O6 -->|"sí · una vez (OPTIMIZER_FALLBACK)"| O4
    O6 -->|"no"| O7

    classDef nuevo fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef ampliado fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
```


## 7. La estrategia `'crossing'` en detalle

#### Intuición, conceptos clave y proceso visual de `'crossing'`

Para entender de un vistazo **cómo funciona `'crossing'` paso a paso** y **por qué es más rápida, determinista y fiable que `'bayesian'`**, el proceso completo se apoya en **cuatro bloques conceptuales** ilustrados en cuatro figuras:

##### 0. ¿Por qué buscamos el cruce, por qué NO asumimos que $t_{EC}$ decrece siempre y qué pasa si no hay cruce?
- **Por qué el mínimo de $\max(t_{SC}, t_{EC})$ suele ser el cruce (panel 1):** como `max` siempre se queda con la curva que va **por arriba**, cuando $t_{EC}(l)$ baja desde arriba y $t_{SC}(l)$ sube desde abajo, la envolvente superior $t_{CC}(l) = \max(t_{SC}, t_{EC})$ forma una **«V»** cuyo punto más bajo es exactamente el **vértice donde se cruzan** ($t_{SC} = t_{EC}$). Las ramas que quedan por debajo no cuentan en el máximo.
- **No asumimos que $t_{EC}(l)$ sea siempre decreciente:** $t_{EC}(l)$ empieza muy alta cerca de $l \to 0$ porque una grieta diminuta libera casi cero energía, pero después **puede perfectamente volver a subir** y formar valles o varios mínimos locales. Por eso `'crossing'` nunca se fía sólo del cruce: comprueba valles a su izquierda con la sonda de pendiente (`C5`) y acota el resto con la cota por celdas (`C6`), que sólo exige que $DE$ y $RE$ por separado no decrezcan (aunque su cociente $t_{EC} = \sqrt{DE/RE}$ suba y baje).
- **Qué pasa si NO hay cruce en $[l_{\min}, l_{\text{fin}}]$:**
  - *Siempre manda la tensión ($t_{SC} \ge t_{EC}$ en todo el rango, panel 2):* en la primera evaluación del barrido ($l_{\min}$) ya sale clase `tensión`; como $t_{SC}$ no decrece, `'crossing'` **termina en 1 solo análisis** devolviendo $l_{\min}$ (`scenario = 'lower_end'`).
  - *Siempre manda la energía ($t_{EC} > t_{SC}$ en todo el rango, panel 3):* no hay cruce que refinar (`C4` se salta) y el decisor `C3` pasa directamente a **`C5` (valles)** para refinar los mínimos locales de $t_{EC}$ con sección áurea / Brent (`scenario = 'no_crossing'`), conmutando a `C4` si al refinar apareciese un punto donde sí manda la tensión.

![Intuición de 'crossing': por qué el mínimo del máximo suele ser el cruce y qué pasa si no hay cruce](figuras/esquema-crossing-casos-sin-cruce-y-v.png)

##### 1. Visión global: $t_{SC}(l)$ gratis, escala logarítmica y poda exacta (`C1`–`C2`)
- **Separación de costes:** en vez de aproximar $t_{SC}(l)$ con un Proceso Gaussiano, `stress_profile` la obtiene entera y exacta de **una sola simulación sin grieta** (`-EC-without.odb`). Dentro de `'crossing'`, cada simulación cara en Abaqus sólo sirve para meter una grieta XFEM de longitud $L$, resolver el equilibrio elástico lineal y obtener $RE(L) \to t_{EC}(L)$ en Python.
- **¿Por qué escala logarítmica ($\ln l$)?** Para grietas cortas junto a un taladro o entalla, $t_{EC}(l)$ crece como una ley de potencia ($t_{EC} \propto l^{-\alpha}$). En escala lineal esos cambios quedan apelotonados junto a $l_{\min}$; en **escala logarítmica** ($\ln l$), las leyes de potencia pasan a ser rectas y el barrido inicial (`n0 = 4` puntos) reparte mucho mejor las evaluaciones en todo el rango.
- **¿Qué es la poda exacta?** Con el criterio puntual (o cuadrático puntual), $t_{SC}(l)$ nunca decrece en ninguna geometría. Por eso, en cuanto el barrido encuentra un primer punto $b$ donde manda la tensión ($t_{SC}(b) \ge t_{EC}(b)$), **ninguna grieta más larga $l > b$ puede mejorar el resultado**, porque $t_{CC}(l) \ge t_{SC}(l) \ge t_{SC}(b) = t_{CC}(b)$. Toda la región $l > b$ se descarta sin gastar análisis.
- **Función de cruce $h(l)$:** en vez de minimizar el pico no derivable de $\max(t_{SC}, t_{EC})$, definimos la función sin unidades:
  $$h(l) = \ln t_{SC}(l) - \ln t_{EC}(l)$$
  donde $h(l) < 0$ indica que manda la energía, $h(l) > 0$ que manda la tensión y $h(l_c) = 0$ es el **cruce exacto** ($t_{SC} = t_{EC}$). Como muestra el panel inferior de la figura siguiente, en escala $\ln l$ la curva $h(l)$ es casi una recta.

![Cómo trabaja la estrategia determinista 'crossing' (C1–C7)](figuras/esquema-crossing-mecanismo.png)

##### 2. Refinamiento del cruce: qué hace el método de Brent y cómo actúa la banda de ruido $\pm\eta$ (`C4`)
- **¿Qué es el método de Brent para raíces?** Es un algoritmo clásico sin derivadas que mantiene **siempre** un intervalo $[a, b]$ con signos opuestos ($h(a) < 0$ y $h(b) > 0$, garantizando que el cruce está dentro). En cada paso intenta dar un **salto rápido por interpolación** (secante entre $a$ y $b$, o interpolación cuadrática inversa con 3 puntos), que cae mucho más cerca de la raíz que partir por la mitad; pero si un salto saliera del intervalo o no avanzara lo suficiente, Brent cae automáticamente a **bisección segura** (punto medio). Así combina la velocidad superlineal de la interpolación con la garantía absoluta de convergencia de la bisección (~3 análisis desde $[a_0, b_0]$ en un cruce suave). *(Si en $a$ se tiene $t_{EC}(a) = \infty$, no se puede interpolar y se usa media geométrica $\sqrt{a \cdot b}$.)*
- **¿Qué es la banda de ruido $\pm\eta$ (`CROSSING_NOISE_MARGIN`)?** En una malla XFEM real, la energía $t_{EC}(l)$ puede presentar pequeños saltos en diente de sierra al cruzar aristas de elementos. Si $\eta$ acota el error en $\ln t_{EC}(l)$, cualquier punto con $|h(l)| \le \eta$ se etiqueta como **`incierto`**: su signo ya no es fiable porque está mezclado con el ruido. En cuanto aparece un punto incierto dentro de $[a, b]$, `'crossing'` **deja de usar Brent** y aplica **bisección únicamente sobre los dos bordes** $[a, \text{primer incierto}]$ y $[\text{último incierto}, b]$ hasta que midan menos que $\mathrm{tol}_l$ o $t_{SC}$ varíe menos que $\mathrm{tol}_t$, evitando perseguir falsos mínimos generados por la malla.

![Refinamiento del cruce en 'crossing': método de Brent y protección frente al ruido de malla](figuras/esquema-crossing-brent-y-ruido.png)

##### 3. Protección frente a no convexidad: sonda de pendiente, sección áurea en valles y cota por celdas (`C5`–`C6`)
- **¿Qué hace la sonda de pendiente ($a - \Delta$)?** En un problema no convexo (**Escenario B**), el mínimo global puede no estar en el cruce sino en un **valle de $t_{EC}(l)$** a su izquierda. Tras refinar el cruce $[a, b]$, `'crossing'` asegura un punto evaluado justo a la izquierda de $a$, a distancia $\Delta = \max(\mathrm{tol}_l, 0.05 \cdot a)$ (coste $\le 1$ análisis). Si $t_{EC}(a - \Delta) < t_{EC}(a)$, $t_{EC}$ estaba subiendo hacia el cruce: delata inmediatamente la presencia de un valle a la izquierda.
- **¿Cómo funciona la sección áurea sobre una terna `(izq, centro, der)`?** Para refinar cualquier mínimo local detectado, `'crossing'` parte de una **terna** de tres puntos ya evaluados donde el central es el más bajo. La **sección áurea** coloca un único punto nuevo dentro del lado más ancho usando la razón áurea $\varphi = (\sqrt{5} - 1)/2 \approx 0.618$, compara su valor con `centro` (teniendo en cuenta el margen de ruido $\eta(\text{nuevo}) + \eta(\text{centro})$) y descarta el tercio peor, encogiendo la terna sin derivadas ni parábolas sensibles al ruido. *(Sin ruido $\eta = 0$, usa Brent para mínimos sobre la misma terna.)* Si al bajar por el valle aparece un punto de clase `tensión` más corto que $b$, abandona el valle y refina ese nuevo cruce.
- **Modo no monótono determinista (`'average'` en Fase 2):** si en `C1` el perfil $t_{SC}(l)$ decrece en algún tramo (p. ej. criterio promediado), `'crossing'` desactiva la poda estricta y las cotas tensionales de $a$/$a_0$, recorre todo el dominio finito con el filtro barato $\min_{l' \ge l_0} t_{SC}(l') \ge F_{\text{mejor}}$ y resuelve los valles con esta misma rutina de sección áurea/Brent.
- **¿Cómo funciona la cota inferior por celdas $L_{[u,v]}$ y `CROSSING_CERTIFY`?** Como al alargar una grieta con caras libres ni la energía disipada $DE(l)$ ni la liberada $RE(l)$ decrecen, en cualquier punto interior $l \in [u, v]$ entre dos evaluaciones reales se cumple $DE(l) \ge DE(u)$ y $RE(l) \le RE(v)$, por lo que $t_{CC}(l)$ **no puede perforar jamás el suelo**:
  $$L_{[u,v]} = \max\!\left(t_{SC}(u),\ e^{-\eta(v)}\sqrt{\frac{DE(u)}{RE(v)}}\right)$$
  La distancia relativa entre nuestro mejor valor $F_{\sup}(\text{mejor})$ y el suelo más bajo de todas las celdas es la **brecha global** (calculada **gratis** en cada ejecución). Si el usuario activa `CROSSING_CERTIFY = True`, `'crossing'` evalúa el **centro geométrico** $m = \sqrt{u \cdot v}$ de la celda más débil: al partir $[u, v]$ en $[u, m]$ y $[m, v]$, ambos suelos suben de golpe y la brecha se va cerrando hasta certificar el mínimo global en todo el intervalo.

![Protección frente a no convexidad en 'crossing': sonda de pendiente, valles con sección áurea y cota por celdas](figuras/esquema-crossing-valles-y-celdas.png)

### 7.1 Flujo

Para que el algoritmo sea fácil de seguir sin perder ningún caso límite, el flujo de `'crossing'` se divide en un **árbol principal de 7 bloques (`C1` a `C7`)** y en **6 subárboles dedicados** (en el mismo orden en que se recorren).

**Guía rápida de las variables que usa `'crossing'`:**
- $l_{\min}, l_{\max}$: extremos del intervalo de longitudes de grieta pedido por el usuario (en el Ejemplo 2: `0.1` y `5.0`).
- $l_{\text{fin}}$: mayor longitud dentro de $[l_{\min}, l_{\max}]$ donde el factor tensional $t_{SC}(l)$ sigue siendo finito (antes de entrar en compresión).
- $t_{SC}(l)$ y $t_{EC}(l)$: factores de carga del criterio tensional (barato, del perfil sano) y del criterio energético (caro, requiere análisis con grieta XFEM).
- $h(l) = \ln t_{SC}(l) - \ln t_{EC}(l)$: **función de cruce** sin unidades; es negativa donde manda la energía, positiva donde manda la tensión y vale $0$ en el cruce.
- $\eta(l)$ (`CROSSING_NOISE_MARGIN`): cota máxima del error numérico esperado en $\ln t_{EC}(l)$ debido al ruido de la malla (`0` si no hay ruido declarado).
- $F(l) = \max(t_{SC}(l), t_{EC}(l))$ y $F_{\sup}(l) = \max(t_{SC}(l), e^{\eta(l)} t_{EC}(l))$: factor acoplado observado (la carga mínima que satisface **ambas** condiciones en esa $l$; ver nota del apartado 3) y su **cota superior** conservadora cuando hay margen de ruido $\eta$.
- $b$ y $a$: $b$ es la longitud evaluada **más corta** donde manda la tensión (todo lo mayor que $b$ se poda); $a$ es la longitud evaluada **más larga** a la izquierda de $b$ donde manda la energía. El par $[a, b]$ encierra el cruce. ($a_0, b_0$ guardan el par inicial con el que empezó el refinamiento.)
- $\mathrm{tol}_l$ (`LENGTH_TOLERANCE`) y $\mathrm{tol}_t$ (`FACTOR_TOLERANCE`): tolerancia absoluta en longitud y tolerancia relativa en carga.

#### Árbol principal de `'crossing'` — Paso a paso bloque a bloque (`C1` a `C7`)

1. **`C1` Validación, detección de modo y dominio admisible (detalle en Subárbol `C1`)**
   - **Entra:** límites $[l_{\min}, l_{\max}]$, perfil de tensiones `profile` (o evaluador de $t_{SC}$), tolerancias ($\mathrm{tol}_l$, $\mathrm{tol}_t$), presupuesto (`MAX_EVALUATIONS`), número de puntos de barrido (`n0`) y margen de ruido $\eta$.
   - **Se define / calcula:** comprueba validez de entradas, verifica si $t_{SC}(l)$ es **no decreciente** (`modo monótono`, garantizado con criterio puntual o cuadrático en cualquier geometría) o decrece en algún tramo (`modo no monótono`, p. ej. con el criterio promediado `'average'` en Fase 2), y recorta el dominio al tramo con $t_{SC}$ finito $[l_{\min}, l_{\text{fin}}]$.
   - **Sale:** el dominio efectivo $[l_{\min}, l_{\text{fin}}]$ y el modo de trabajo (`monótono` o `no monótono`) hacia `C2`, o una salida temprana hacia `C7` (error de entrada o «camino no admisible en tensión»).
   - **Qué ocurre en detalle:** actúa como escudo antes de gastar ni un solo análisis con grieta en Abaqus y permite que la **misma estrategia determinista** resuelva tanto criterios puntuales/cuadráticos (con poda exacta y Brent) como criterios promediados no monótonos (con barrido completo, filtro barato y refinamiento de valles).

2. **`C2` Barrido inicial logarítmico (detalle en Subárbol `C2`)**
   - **Entra:** el dominio efectivo $[l_{\min}, l_{\text{fin}}]$, el modo (`monótono` o `no monótono`), `n0` (`CROSSING_SWEEP_POINTS`, por defecto `4`) y la función de evaluación envuelta `evaluar(l)`.
   - **Se define / calcula:** genera `n0` longitudes espaciadas en escala logarítmica desde $l_{\min}$ hasta $l_{\text{fin}}$ y las evalúa de menor a mayor. En **modo monótono**, clasifica cada punto (`energía`, `tensión`, `incierto`) y **se detiene en el primer punto de clase `tensión`** (poda exacta). En **modo no monótono**, completa el barrido descartando sin análisis sólo los tramos donde $\min_{l'\ge l_0} t_{SC}(l') \ge F_{\text{mejor}}$ (filtro barato).
   - **Sale:** el conjunto inicial de evaluaciones (y, en modo monótono con cambio de rama, el intervalo de cruce $[a, b]$) hacia `C3`, o una salida directa hacia `C7` si en modo monótono manda la tensión en $l_{\min}$, si no hay energías finitas, si sólo hay puntos inciertos o si se agotó el presupuesto.
   - **Qué ocurre en detalle:** en la placa con taladro ($[0.1, 5.0]$ con `n0 = 4`), el barrido prueba longitudes crecientes como $0.10, 0.37, 1.36, 5.00$: en $0.10, 0.37, 1.36$ manda la energía y en $5.00$ manda la tensión, dejando el cruce acotado al instante en $[a, b] = [1.36, 5.00]$ y descartando cualquier longitud mayor.

3. **`C3` Decisor central del bucle (prioridades 1 a 6)**
   - **Entra:** el historial completo de evaluaciones ordenadas por longitud, los extremos actuales $a$ y $b$, y las banderas de estado (si el cruce actual está refinado, si se sondeó la pendiente junto a $a$, si quedan valles candidatos y si `CROSSING_CERTIFY` está activo).
   - **Se define / calcula:** evalúa siempre en **orden estricto de prioridad del 1 al 6** cuál es la siguiente tarea pendiente:
     1. *¿Hay $b$ pero no hay $a$ a su izquierda?* → salir hacia `C7` con motivo «resolución insuficiente».
     2. *¿El cruce $[a, b]$ actual aún no se ha refinado?* → enviar a `C4`.
     3. *¿No se ha sondeado todavía la pendiente a la izquierda de este $a$?* → enviar a `C5`.
     4. *¿Queda algún mínimo local (valle de $F_{\sup}$) a la izquierda de $a$ que pueda mejorar al mejor punto?* → enviar a `C5`.
     5. *¿`CROSSING_CERTIFY == True` y la brecha global por celdas supera $\mathrm{tol}_t$?* → enviar a `C6`.
     6. *No queda nada pendiente* → enviar a `C7` para empaquetar el resultado final.
   - **Sale:** la orden hacia `C4`, `C5`, `C6` o la salida definitiva `C7`.
   - **Qué ocurre en detalle:** es el «cerebro» del bucle. Al volver aquí tras cada bloque (`C4`, `C5` o `C6`), garantiza que si durante el refinamiento de un valle o durante la certificación aparece de repente un punto de clase `tensión` más corto que el $b$ anterior, el algoritmo abandona esa tarea y atiende **inmediatamente** ese nuevo cruce más corto (prioridad 2).

4. **`C4` Refinamiento del cruce `[a, b]` (detalle en Subárbol `C4`)**
   - **Entra:** el intervalo de cruce actual $[a, b]$ (donde manda la energía en $a$ y la tensión en $b$), $\mathrm{tol}_l$, $\mathrm{tol}_t$, $\eta$ y el presupuesto restante.
   - **Se define / calcula:** estrecha $[a, b]$ hasta cerrar por tolerancia en carga, por tolerancia en longitud, por banda de ruido o por límite numérico, usando **Brent** sobre $h(l)$ cuando el cruce es limpio, media geométrica si $t_{EC}(a) = \infty$, y **bisección de los bordes** si aparecen puntos inciertos por ruido.
   - **Sale:** los extremos refinados $[a, b]$ (junto con el tipo de cierre del cruce) de vuelta a `C3` (o salida anticipada a `C7` si se agota el presupuesto).
   - **Qué ocurre en detalle:** en el modelo semianalítico de la placa con taladro, partiendo de $[1.36, 5.00]$, Brent converge al cruce $l_c \approx 2.03$ en apenas 3 evaluaciones adicionales (7–8 en total sumando el barrido y la sonda).

5. **`C5` Sonda de pendiente y refinamiento de valles de $t_{EC}$ (detalle en Subárbol `C5`)**
   - **Entra:** el extremo energético $a$ del cruce refinado, todas las evaluaciones a su izquierda, $\mathrm{tol}_l$, $\mathrm{tol}_t$ y $\eta$.
   - **Se define / calcula:** primero asegura un punto evaluado justo a la izquierda de $a$ (sonda a distancia $\Delta = \max(\mathrm{tol}_l, 0.05 \cdot a)$) para comprobar si $t_{EC}$ está subiendo hacia el cruce; después detecta y refina cualquier mínimo local (valle) de $F_{\sup}$ mediante sección áurea (con margen $\eta$) o Brent para mínimos (sin margen).
   - **Sale:** las nuevas evaluaciones de sonda/valle de vuelta a `C3` (o salida a `C7` si se agota el presupuesto).
   - **Qué ocurre en detalle:** cubre el **Escenario B** (mínimo interior de la rama energética a la izquierda del cruce). Si $t_{EC}$ decrece suavemente hasta el cruce (como en el Ejemplo 2), la sonda cuesta como máximo 1 análisis, confirma que no hay valle y devuelve el control a `C3` para terminar.

6. **`C6` Certificación opcional por cota de celdas (detalle en Subárbol `C6`)**
   - **Entra:** todas las evaluaciones ordenadas (con sus $RE$ y $DE$ en `details`), `CROSSING_CERTIFY`, $\mathrm{tol}_l$, $\mathrm{tol}_t$ y $\eta$.
   - **Se define / calcula:** si `CROSSING_CERTIFY == True` y los datos no contradicen que $RE$ y $DE$ sean no decrecientes, localiza la celda $[u, v]$ con menor cota inferior y evalúa su centro geométrico $\sqrt{u \cdot v}$ para ir cerrando la brecha global en todo el intervalo.
   - **Sale:** la nueva evaluación de la celda más débil de vuelta a `C3` (o aviso de certificación sin cerrar / sin presupuesto hacia `C7`).
   - **Qué ocurre en detalle:** está desactivada por defecto (`CROSSING_CERTIFY = False`) porque cerrar la brecha global al 1 % multiplica los análisis por ~2.4. Aun desactivada, la brecha global se **calcula gratis** en `C7` siempre que se cumpla la hipótesis física.

7. **`C7` Salida, brechas y señal de respaldo (detalle en Subárbol `C7`)**
   - **Entra:** todas las evaluaciones acumuladas, los extremos $a, b, a_0, b_0$, la fase alcanzada y la razón de salida (normal, ruido, límite numérico, no aplicable o presupuesto agotado).
   - **Se define / calcula:** elige la candidata ganadora `mejor` (menor $F_{\sup}$ con desempate estable), calcula las tres brechas ($[a, l_{\text{fin}}]$, $[a_0, l_{\text{fin}}]$ y global por celdas), asigna `scenario`, `stop_reason`, `phase`, `converged`, `pending` y fija `fallback_recommended`.
   - **Sale:** el `OptimizationResult` completo de `'crossing'` hacia `O6` (en `minimize_cc`).
   - **Qué ocurre en detalle:** concentra en un único punto toda la lógica de interpretación de salida, garantizando que el resultado siempre explique con total claridad qué ocurrió, qué parte del intervalo está certificada y si otra estrategia debe tomar el relevo.

#### Diagrama principal de `'crossing'`

```mermaid
flowchart TD
    C1["C1. Validación y dominio admisible<br/>(Subárbol C1)"]:::prep
    C2["C2. Barrido inicial logarítmico<br/>(Subárbol C2)"]:::sweep
    C3{"C3. Decisor central<br/>(prioridades 1 a 6)"}:::decision
    C4["C4. Refinamiento del cruce [a, b]<br/>(Subárbol C4)"]:::work
    C5["C5. Sonda de pendiente y valles<br/>(Subárbol C5)"]:::work
    C6["C6. Certificación por celdas (opcional)<br/>(Subárbol C6)"]:::opt
    C7["C7. Salida, brechas y respaldo<br/>(Subárbol C7)"]:::out

    C1 -->|"dominio válido"| C2
    C1 -->|"error / sin dominio"| C7
    C2 -->|"búsqueda activa"| C3
    C2 -->|"salida directa o sin presupuesto"| C7
    C3 -->|"2 · cruce sin refinar"| C4
    C3 -->|"3–4 · sonda o valle"| C5
    C3 -->|"5 · certificar celdas"| C6
    C3 -->|"1 o 6 · terminar"| C7
    C4 --> C3
    C5 --> C3
    C6 --> C3

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef sweep fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef opt fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

Tres cosas transversales que se cumplen en todo el diagrama:

- **Cada evaluación vuelve a `C3`.** Si en un punto nuevo manda la tensión y queda a la izquierda del cruce que se tenía, hay un cruce más corto sin refinar, y se atiende antes que lo demás. Puede ocurrir al refinar un valle (`C5`) o al certificar (`C6`).
- **Un error de evaluación detiene la búsqueda en cualquier fase.** Un análisis que no termina bien o un factor energético nulo, negativo o no numérico no son un valor. Se propagan como error y **no** piden el respaldo.
- **Si aparece un descenso de $t_{SC}$ sin perfil previo** (un $t_{SC}$ nuevo que contradice a los ya conocidos), la estrategia conmuta al modo no monótono (desactiva la poda estricta y las cotas tensionales de $a$/$a_0$ y completa la búsqueda determinista refinando los valles en `C5`).

---

#### Subárbol C1 — Validación y dominio admisible

##### Paso a paso bloque a bloque (Subárbol `C1` · bloques `C1.1` a `C1.4`)

1. **`C1.1` Comprobación de entradas numéricas**
   - **Entra:** $l_{\min}$, $l_{\max}$, $\mathrm{tol}_l$ (`LENGTH_TOLERANCE` o resolución de malla del perfil), $\mathrm{tol}_t$ (`FACTOR_TOLERANCE`), presupuesto (`MAX_EVALUATIONS`), `n0` (`CROSSING_SWEEP_POINTS`) y margen de ruido $\eta$ (`CROSSING_NOISE_MARGIN`).
   - **Se define / calcula:** valida los rangos y tipos de todos los parámetros antes de realizar ninguna operación con logaritmos o con Abaqus.
   - **Sale:** parámetros validados hacia `C1.2`, o `ValueError` inmediato (sin pedir respaldo, porque una entrada inválida no es un fallo del optimizador).
   - **Qué ocurre en detalle:** evita errores crípticos a mitad de un cálculo de varias horas (por ejemplo, $\ln(0)$ si $l_{\min} = 0$, o un bucle infinito si $\mathrm{tol}_l$ fuera menor que la resolución con la que la caché distingue longitudes).
   - **Paso a paso interno:**
     1. Comprueba `0 < l_min < l_max` y que `tol_l` y `tol_t` sean positivos y finitos.
     2. Comprueba que `MAX_EVALUATIONS >= 1` y `n0 >= 2` sean enteros (rechaza flotantes como `1.5`), y que `0 <= eta <= 1`.
     3. Verifica que `tol_l` sea distinguible por la precisión de la clave de caché (12 cifras significativas); si no, lanza error de entrada.

2. **`C1.2` Verificación de positividad y selección de modo (`monótono` / `no monótono`)**
   - **Entra:** `profile` (perfil de tensiones del modelo sano, obtenido en `O1`).
   - **Se define / calcula:** recorre las abscisas del perfil completo (antes de recortar) para comprobar que $t_{SC}(l) > 0$ en todos los puntos y si ningún valor es estrictamente menor que el mayor de los anteriores (`non_decreasing`).
   - **Sale:** el modo de ejecución (`monótono = True` si nunca decrece; `monótono = False` si decrece en algún tramo, p. ej. con `'average'`) hacia `C1.3`, o `ValueError` si hay $t_{SC} \le 0$.
   - **Qué ocurre en detalle:** pasar de $t_{SC} = \infty$ (compresión) a un valor finito (tracción) también cuenta como decrecer. Si `monótono == True` (criterio puntual o cuadrático en cualquier geometría), se activan la poda exacta, Brent sobre $h$ y las cotas tensionales; si `monótono == False`, `'crossing'` sigue ejecutándose de forma determinista desactivando sólo las suposiciones de monotonía y resolviendo por barrido completo + filtro barato + refinamiento de valles (`C5`).
   - **Paso a paso interno:**
     1. Comprueba que ningún punto del perfil tenga $t_{SC} \le 0$ (si ocurre, es un defecto del criterio tensional y lanza error).
     2. Recorre la curva completa manteniendo el máximo acumulado; fija `monotono = True` si nunca decrece y `monotono = False` si encuentra algún descenso.

3. **`C1.3` Recorte del intervalo a la zona con $t_{SC}$ finito**
   - **Entra:** $[l_{\min}, l_{\max}]$ y el perfil monótono $t_{SC}(l)$.
   - **Se define / calcula:** busca la mayor longitud representable $l_{\text{fin}} \le l_{\max}$ donde $t_{SC}(l_{\text{fin}})$ sigue siendo finito (aproximando desde el lado admisible la frontera donde la tensión $\sigma_{nn}$ cruza por cero hacia compresión).
   - **Sale:** el intervalo efectivo $[l_{\min}, l_{\text{fin}}]$ hacia `C1.4` (si $t_{SC}(l_{\min}) = \infty$, no queda intervalo y se marca `'inadmissible_path'`).
   - **Qué ocurre en detalle:** si en una geometría la placa pasa a compresión a partir de $L = 3.2$, recortar a $[0.1, 3.2^-]$ evita gastar análisis con grieta en longitudes donde el criterio tensional es imposible de cumplir ($t_{SC} = \infty$).
   - **Paso a paso interno:**
     1. Evalúa $t_{SC}(l_{\min})$; si ya es `inf`, declara todo el camino no admisible en tensión (`inadmissible_path`, sin respaldo).
     2. Si $t_{SC}(l_{\max})$ es finito, fija $l_{\text{fin}} = l_{\max}$; si no, localiza la raíz lineal de $\sigma_{nn}(s) = 0$ en el tramo de transición y toma el punto representable inmediatamente anterior del lado finito.

4. **`C1.4` Entrega al barrido o salida temprana**
   - **Entra:** el estado de `C1.1`–`C1.3` y $[l_{\min}, l_{\text{fin}}]$.
   - **Se define / calcula:** enruta la ejecución hacia el barrido inicial (`C2`) si el dominio es válido y no vacío, o hacia `C7` con el motivo exacto en caso contrario.
   - **Sale:** `[l_min, l_fin]` hacia `C2`, o salida temprana hacia `C7`.
   - **Qué ocurre en detalle:** garantiza que al llegar a `C2` siempre existe un dominio finito bien planteado y unas tolerancias consistentes.
   - **Paso a paso interno:**
     1. Guarda `search_bounds = (l_min, l_max)` y `effective_bounds = (l_min, l_fin)` para incluirlos después en `OptimizationResult`.
     2. Transfiere el control a `C2`.

##### Diagrama (Subárbol `C1`)

```mermaid
flowchart TD
    C11["C1.1 Comprobación de entradas"]:::prep
    C12["C1.2 Positividad y monotonía de t_SC"]:::prep
    C13["C1.3 Recorte al dominio finito [l_min, l_fin]"]:::prep
    C14{"C1.4 ¿Dominio válido?"}:::decision
    TO_C2(["Ir a C2 · Barrido inicial"]):::work
    TO_C7(["Ir a C7 · Salida temprana"]):::out

    C11 -->|"válidas"| C12
    C11 -->|"inválidas"| TO_C7
    C12 -->|"monótono / no monótono"| C13
    C13 --> C14
    C14 -->|"sí"| TO_C2
    C14 -->|"no (t_SC = inf)"| TO_C7

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

---

#### Subárbol C2 — Barrido inicial en escala logarítmica

##### Paso a paso bloque a bloque (Subárbol `C2` · bloques `C2.1` a `C2.4`)

1. **`C2.1` Generación de la malla inicial en escala logarítmica**
   - **Entra:** $[l_{\min}, l_{\text{fin}}]$ y `n0` (`CROSSING_SWEEP_POINTS`, por defecto `4`).
   - **Se define / calcula:** construye `n0` longitudes equiespaciadas en $\ln l$ desde $l_{\min}$ hasta $l_{\text{fin}}$: $l_k = l_{\min} \cdot (l_{\text{fin}} / l_{\min})^{k / (n_0 - 1)}$ para $k = 0, \dots, n_0 - 1$.
   - **Sale:** la lista ordenada creciente `[l_0, l_1, ..., l_{n0-1}]` hacia `C2.2`.
   - **Qué ocurre en detalle:** para grietas cortas, las ramas $t_{EC}(l)$ siguen leyes de potencia ($t_{EC} \propto l^{-\alpha}$), que en escala logarítmica se convierten en líneas rectas. Espaciar en $\ln l$ concentra mejor los puntos en las grietas cortas (donde $t_{EC}$ cambia más rápido) sin descuidar las largas.
   - **Paso a paso interno:**
     1. Calcula los `n0` valores en progresión geométrica fijando exactamente $l_0 = l_{\min}$ y $l_{n_0-1} = l_{\text{fin}}$ (sin errores de redondeo en los extremos).

2. **`C2.2` Evaluación secuencial y clasificación con margen $\eta$**
   - **Entra:** cada longitud $l_k$ de la lista, el margen de ruido $\eta(l_k)$ y `evaluar(l_k)` (que consulta caché y presupuesto).
   - **Se define / calcula:** evalúa $t_{SC}(l_k)$ y $t_{EC}(l_k)$, calcula $h(l_k) = \ln t_{SC}(l_k) - \ln t_{EC}(l_k)$, $F(l_k)$, $F_{\sup}(l_k)$ y clasifica el punto:
     - Sin margen ($\eta = 0$): `tensión` si $t_{SC} \ge t_{EC}$; `energía` si $t_{SC} < t_{EC}$.
     - Con margen ($\eta > 0$): `energía` si $h < -\eta$; `tensión` si $h > \eta$; `incierto` si $|h| \le \eta$.
   - **Sale:** el registro clasificado de cada punto evaluado hacia `C2.3` (o salida por presupuesto agotado en fase `'sweep'` hacia `C7`, que pide respaldo).
   - **Qué ocurre en detalle:** si $t_{EC}(l_k) = \infty$ (grieta tan corta que no libera energía medible), se clasifica como `energía` sin romper el cálculo. En cambio, si $t_{EC} \le 0$, `NaN`, o falla Abaqus, se lanza error de evaluación inmediatamente.
   - **Paso a paso interno:**
     1. Comprueba presupuesto antes de lanzar cada $l_k$ (salvo si está en caché).
     2. Llama a `evaluar(l_k)` y obtiene `t_sc`, `t_ec` y `details` (`RE`, `DE`, longitud medida).
     3. Calcula $h(l_k)$, $F_{\sup}(l_k)$ y la etiqueta `clase(l_k)`.

3. **`C2.3` Poda exacta al primer punto de clase `tensión`**
   - **Entra:** el punto recién clasificado $(l_k, \text{clase}(l_k))$.
   - **Se define / calcula:** si `clase(l_k) == 'tensión'`, **detiene el barrido inmediatamente** (fijando $b = l_k$ y tomando como $a$ el punto de clase `energía` más largo a su izquierda, si existe); si no, continúa con $l_{k+1}$.
   - **Sale:** el conjunto de puntos evaluados y el par inicial $(a, b)$ hacia `C2.4`.
   - **Qué ocurre en detalle:** como $t_{SC}$ no decrece, ninguna longitud $l > b$ puede tener un $t_{CC}(l)$ menor que $t_{CC}(b) = t_{SC}(b)$. Por eso parar en cuanto aparece el primer punto de tensión ahorra análisis de forma **matemáticamente exacta**.
   - **Paso a paso interno:**
     1. Si `clase(l_k) == 'tensión'`, fija `b = l_k` y rompe el bucle del barrido.
     2. Actualiza `a` como el mayor punto evaluado con `clase == 'energía'` menor que `b` (si existe).

4. **`C2.4` Comprobación de salidas tempranas tras el barrido**
   - **Entra:** los resultados del barrido (`a`, `b`, puntos `inciertos` y finitud de $t_{EC}$).
   - **Se define / calcula:** comprueba tres casos directos que no requieren entrar en el bucle `C3`:
     - Si $l_{\min}$ ya es `tensión` → el mínimo global del intervalo es $l_{\min}$ (`scenario = 'lower_end'`, `converged = True`).
     - Si ningún punto tuvo $t_{EC}$ finito → no hay solución finita (`stop_reason = 'no_finite_candidate'`).
     - Si no hay ningún punto `tensión` ($b = \text{None}$) y algún punto es `incierto` → la señal queda dentro del ruido (`stop_reason = 'noise'`, sin respaldo).
   - **Sale:** salida directa hacia `C7` si se da alguno de los tres casos; en caso contrario, pasa el testigo al decisor central `C3`.
   - **Qué ocurre en detalle:** resuelve al instante los casos degenerados o triviales (por ejemplo, si el problema está totalmente dominado por el criterio tensional desde la longitud mínima).
   - **Paso a paso interno:**
     1. Evalúa las tres guardas en el orden exacto del pseudocódigo (apartado 7.2).
     2. Si ninguna se dispara, entrega el estado a `C3` (que verá un cruce $[a, b]$ listo para `C4`, o ausencia de $b$ para buscar valles de $t_{EC}$ en `C5`).

##### Diagrama (Subárbol `C2`)

```mermaid
flowchart TD
    C21["C2.1 Generar n0 puntos en ln(l)"]:::sweep
    C22["C2.2 Evaluar l_k y clasificar (h, η)"]:::work
    C23{"C2.3 ¿clase == 'tensión'<br/>o fin de lista?"}:::decision
    C24{"C2.4 ¿Salida directa<br/>(l_min / inf / ruido)?"}:::decision
    TO_C3(["Ir a C3 · Decisor central"]):::work
    TO_C7(["Ir a C7 · Salida directa"]):::out

    C21 --> C22
    C22 -->|"sin presupuesto"| TO_C7
    C22 --> C23
    C23 -->|"no · siguiente l_k"| C22
    C23 -->|"sí · podar resto"| C24
    C24 -->|"no · seguir"| TO_C3
    C24 -->|"sí"| TO_C7

    classDef sweep fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

---

#### Subárbol C4 — Refinamiento del cruce `[a, b]`

##### Paso a paso bloque a bloque (Subárbol `C4` · bloques `C4.1` a `C4.5`)

1. **`C4.1` Comprobación de criterios de cierre del cruce**
   - **Entra:** el intervalo actual $[a, b]$, $F_{\sup}(a)$, $F_{\sup}(b)$, $t_{SC}(a)$, $\mathrm{tol}_t$ y $\mathrm{tol}_l$.
   - **Se define / calcula:** memoriza $(a_0, b_0) \leftarrow (a, b)$ la primera vez que entra en este cruce y comprueba las dos condiciones de cierre exacto:
     - Cierre por **carga**: $[\min(F_{\sup}(a), F_{\sup}(b)) - t_{SC}(a)] / t_{SC}(a) \le \mathrm{tol}_t$.
     - Cierre por **longitud**: $b - a \le \mathrm{tol}_l$.
   - **Sale:** si se cumple alguna, marca el cruce como cerrado (`cierre = 'carga'` o `'longitud'`) y sale hacia `C4.5`; si no, avanza a `C4.2`.
   - **Qué ocurre en detalle:** la cota de carga se basa en que todo punto del tramo $[a, l_{\text{fin}}]$ tiene factor acoplado $\ge t_{SC}(a)$. Cuando la diferencia relativa entre el mejor extremo del cruce y $t_{SC}(a)$ cae por debajo de `FACTOR_TOLERANCE` (p. ej. $10^{-3}$), ya sabemos que el error posible en carga en todo $[a, l_{\text{fin}}]$ no supera el $0.1\%$.
   - **Paso a paso interno:**
     1. Al iniciar el refinamiento de un cruce, guarda `a0, b0 = a, b` (base para la brecha en $[a_0, l_{\text{fin}}]$).
     2. Evalúa primero el cierre relativo por carga; si no se cumple, evalúa el cierre absoluto por longitud `b - a <= tol_l`.

2. **`C4.2` Selección del nuevo punto candidato `m`**
   - **Entra:** $[a, b]$, los valores $h(a)$, $h(b)$, $t_{EC}(a)$, los puntos de clase `incierto` que existan dentro de $(a, b)$, $\mathrm{tol}_l$ y $\mathrm{tol}_t$.
   - **Se define / calcula:** elige la regla de propuesta según el régimen del cruce:
     - **Caso ruido (hay puntos `inciertos` entre $a$ y $b$):** mira los dos tramos laterales $[a, \text{primer incierto}]$ y $[\text{último incierto}, b]$; conserva sólo los que miden más que $\mathrm{tol}_l$ y donde $t_{SC}$ varía más que $\mathrm{tol}_t$. Si no queda ninguno, cierra por `'ruido'`; si queda alguno, toma `m` como punto medio del lado donde más cambia $t_{SC}$.
     - **Caso infinito/redondeo ($t_{EC}(a) = \infty$ o $h(a) \ge 0$ por redondeo):** no se puede interpolar $h$, así que toma la media geométrica $m = \sqrt{a \cdot b}$ (bisección en $\ln l$).
     - **Caso regular:** aplica el método de **Brent** para raíces sobre $h(l)$ en $[a, b]$ (combina interpolación cuadrática inversa/secante con bisección segura).
   - **Sale:** la longitud propuesta `m` hacia `C4.3` (o cierre `'ruido'` hacia `C4.5`).
   - **Qué ocurre en detalle:** así el algoritmo es rapidísimo cuando la curva es suave (convergencia superlineal de Brent) pero totalmente inmune a saltos, energías infinitas o ruido de la malla XFEM.
   - **Paso a paso interno:**
     1. Comprueba si existen puntos `inciertos` en $(a, b)$ y, en ese caso, aplica la lógica de banda de ruido.
     2. Si no hay puntos inciertos y $t_{EC}(a)$ es finito con $h(a) < 0$, ejecuta un paso de Brent sobre $h$ en $[a, b]$; si no, calcula `m = sqrt(a * b)`.

3. **`C4.3` Guarda de paso de cierre y progreso numérico**
   - **Entra:** el punto propuesto `m`, los extremos $[a, b]$ y $\mathrm{tol}_l$.
   - **Se define / calcula:** si Brent alcanzó la raíz exacta por un solo lado o propuso un punto indistinguible de $a$ o $b$ con el intervalo aún abierto, activa el **paso de cierre** $m = b - \mathrm{tol}_l$ (probando a $\mathrm{tol}_l$ de $b$ por el lado energético); si aun así no se distingue de $a$ ni de $b$, prueba el punto medio $(a + b)/2$; si tampoco se distingue en precisión de coma flotante, cierra por `'numérico'`.
   - **Sale:** un punto `m` garantizado distinto de $a$ y $b$ (con la marca booleana `es_paso_de_cierre`) hacia `C4.4`, o cierre `'numérico'` hacia `C4.5`.
   - **Qué ocurre en detalle:** resuelve una trampa sutil de coma flotante detectada en la revisión del prototipo: si Brent clava la raíz exacta en $b$ y por redondeo $b - (b - \mathrm{tol}_l) > \mathrm{tol}_l$, sin esta guarda el bucle repetiría el mismo punto indefinidamente.
   - **Paso a paso interno:**
     1. Detecta si Brent devolvió un extremo o si `m` coincide con `a` o `b`.
     2. Sustituye por `m = b - tol_l` marcando `es_paso_de_cierre = True` (o punto medio si no se distingue).
     3. Si el resultado sigue coincidiendo con `a` o `b`, sale con cierre `'numérico'`.

4. **`C4.4` Evaluación de `m` y actualización de `[a, b]`**
   - **Entra:** `m`, `es_paso_de_cierre` y `evaluar(m)`.
   - **Se define / calcula:** comprueba presupuesto, evalúa `m` (caché/Abaqus), clasifica el punto (`energía`, `tensión` o `incierto`) y estrecha el intervalo: si es `energía`, $a \leftarrow m$; si es `tensión`, $b \leftarrow m$; si es `incierto`, se añade a la lista de inciertos en $(a, b)$.
   - **Sale:** si `es_paso_de_cierre == True` y `clase(m) == 'energía'`, sale inmediatamente hacia `C4.5` con cierre `'longitud'` (sin volver a medir el ancho); en caso contrario, vuelve a `C4.1` para la siguiente iteración (o a `C7` si se agotó el presupuesto en fase `'crossing'`, pidiendo respaldo).
   - **Qué ocurre en detalle:** en cada iteración que evalúa un punto `energía` o `tensión`, el intervalo $[a, b]$ se encoge estrictamente manteniendo el invariante físico de signos opuestos en los extremos.
   - **Paso a paso interno:**
     1. Comprueba presupuesto disponible; si no queda, aborta hacia `C7` (`phase = 'crossing'`, `fallback_recommended = True`).
     2. Ejecuta `evaluar(m)` y actualiza `a`, `b` o la banda de puntos inciertos.
     3. Aplica la salida explícita del paso de cierre si corresponde; si no, retorna a `C4.1`.

5. **`C4.5` Cierre del cruce y retorno a `C3`**
   - **Entra:** los extremos finales $[a, b]$, el historial del cruce y la etiqueta de cierre (`'carga'`, `'longitud'`, `'ruido'` o `'numérico'`).
   - **Se define / calcula:** marca este cruce $[a, b]$ como refinado y registra su etiqueta de cierre para el resultado final.
   - **Sale:** devuelve el control al decisor central `C3` (que normalmente pasará ahora a la sonda de pendiente en `C5`).
   - **Qué ocurre en detalle:** terminar `C4` no implica acabar el algoritmo todavía: falta verificar si existe un valle de $t_{EC}$ a la izquierda de $a$.
   - **Paso a paso interno:**
     1. Guarda `(a, b, a0, b0, cierre_cruce)` en el estado del optimizador.
     2. Devuelve el control a `C3`.

##### Diagrama (Subárbol `C4`)

```mermaid
flowchart TD
    C41{"C4.1 ¿Cierra por carga<br/>o por longitud?"}:::decision
    C42["C4.2 Proponer m<br/>(ruido / geométrica / Brent)"]:::work
    C43["C4.3 Guarda de paso de cierre<br/>y progreso numérico"]:::prep
    C44["C4.4 Evaluar m y actualizar [a, b]"]:::work
    C45(["C4.5 Cruce cerrado → volver a C3"]):::out
    TO_C7(["Sin presupuesto → ir a C7"]):::out

    C41 -->|"sí"| C45
    C41 -->|"no"| C42
    C42 -->|"sin lados (ruido)"| C45
    C42 -->|"m propuesto"| C43
    C43 -->|"indistinguible (numérico)"| C45
    C43 -->|"m válido"| C44
    C44 -->|"sin presupuesto"| TO_C7
    C44 -->|"paso de cierre energético"| C45
    C44 -->|"seguir refinando"| C41

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

---

#### Subárbol C5 — Sonda de pendiente y refinamiento de valles de $t_{EC}$

##### Paso a paso bloque a bloque (Subárbol `C5` · bloques `C5.1` a `C5.4`)

1. **`C5.1` Sonda de pendiente a la izquierda del cruce**
   - **Entra:** el extremo energético $a$ del cruce recién refinado, $l_{\min}$, $\mathrm{tol}_l$ y las evaluaciones existentes a la izquierda de $a$.
   - **Se define / calcula:** calcula el desplazamiento de sonda $\Delta = \max(\mathrm{tol}_l, 0.05 \cdot a)$. Si ya existe algún punto evaluado $p$ a distancia entre $\mathrm{tol}_l$ y $\Delta$ a la izquierda de $a$, no gasta ningún análisis; si no, evalúa $p = \max(l_{\min}, a - \Delta)$ (siempre que $a - p \ge \mathrm{tol}_l$).
   - **Sale:** marca la sonda de este $a$ como realizada y devuelve el control a `C3` (si se agotó el presupuesto aquí, sale a `C7` con el cruce ya válido, `pending = ['valley']` y **sin** pedir respaldo).
   - **Qué ocurre en detalle:** sirve para descubrir si $t_{EC}$ estaba **creciendo** al acercarse al cruce (lo cual delata un valle más bajo pegado a su izquierda que los puntos gruesos del barrido no vieron). La sonda sólo añade un punto: decidir si ese punto forma un mínimo local lo hace `C5.2`.
   - **Paso a paso interno:**
     1. Calcula `Delta = max(tol_l, 0.05 * a)` y busca si ya hay un punto evaluado en `[a - Delta, a - tol_l]`.
     2. Si no existe y `a - max(l_min, a - Delta) >= tol_l`, evalúa `p` (coste máximo: 1 análisis).
     3. Vuelve a `C3` (si en `p` mandara la tensión, `C3` detectaría al instante un cruce más corto!).

2. **`C5.2` Detección y filtrado de valles candidatos**
   - **Entra:** todos los puntos evaluados ordenados hasta $a$ (o todos si no hay $b$), sus valores $F_{\sup}$, $\mathrm{tol}_l$, $\mathrm{tol}_t$ y, si está disponible, la cota inferior por celdas.
   - **Se define / calcula:** identifica los mínimos locales de $F_{\sup}$ (un punto no mayor que su vecino izquierdo, menor que el derecho y menor que alguno de los dos), descarta los ya refinados (con sus vecinos empatados para no repetir mesetas), descarta los que ya tienen ambos vecinos a distancia $\le \mathrm{tol}_l$ y, si hay cota por celdas, descarta aquellos cuyas dos celdas adyacentes no permiten mejorar al mejor punto en más de $\mathrm{tol}_t$.
   - **Sale:** la terna `(izq, centro, der)` del valle prometedor de menor valor hacia `C5.3`, o retorno a `C3` si no queda ningún valle por refinar.
   - **Qué ocurre en detalle:** empezar por el valle de menor valor y comprobar todos los mínimos locales (no sólo el mejor del barrido) evita que un valle secundario menos profundo oculte uno más hondo (un error del 17 % corregido durante el desarrollo del prototipo).
   - **Paso a paso interno:**
     1. Recorre los puntos evaluados en la zona energética formando ternas de vecinos consecutivos.
     2. Aplica los cuatro filtros (mínimo local, no refinado, ancho $> \mathrm{tol}_l$, cota por celdas favorable).
     3. Elige el valle superviviente con menor $F_{\sup}$ y entrega su terna `(izq, centro, der)` a `C5.3`.

3. **`C5.3` Refinamiento del valle sobre su terna `(izq, centro, der)`**
   - **Entra:** la terna `(izq, centro, der)`, $\mathrm{tol}_l$, $\eta$ y el presupuesto restante.
   - **Se define / calcula:** estrecha la terna manteniendo siempre en `centro` el mejor valor distinguible:
     - Con margen de ruido ($\eta > 0$): usa **sección áurea** sobre la terna; compara el nuevo punto contra `centro` en logaritmos usando la suma de márgenes $\eta(\text{nuevo}) + \eta(\text{centro})$. Si es claramente menor, pasa a ser `centro`; si es claramente mayor, acerca el extremo correspondiente; si cae dentro de la banda de incertidumbre, cierra el valle por `'ruido'`.
     - Sin margen ($\eta = 0$): usa **Brent para mínimos** sobre la misma terna de partida.
   - **Sale:** cada evaluación nueva se comprueba en `C5.4`; al cumplirse `der - izq <= tol_l` (o cierre por ruido/numérico), marca el valle como refinado y vuelve a `C3` (o a `C7` si se agotó el presupuesto en fase `'valley'`, pidiendo respaldo).
   - **Qué ocurre en detalle:** trabajar siempre sobre una terna ya evaluada garantiza que el refinamiento nunca empeora el mejor punto que ya teníamos y conserva todas las evaluaciones para la comparación global final.
   - **Paso a paso interno:**
     1. Comprueba `der - izq <= tol_l` y presupuesto antes de proponer el siguiente punto `x_new`.
     2. Evalúa `x_new` (con el criterio completo $t_{SC}$ y $t_{EC}$) y clasifica su rama.
     3. Comprueba la guarda de nuevo cruce en `C5.4`; si sigue en rama energética, actualiza la terna `(izq, centro, der)`.

4. **`C5.4` Guarda de aparición de un nuevo cruce**
   - **Entra:** el punto `x_new` recién evaluado dentro de un valle y su clase (`energía` / `tensión` / `incierto`).
   - **Se define / calcula:** comprueba si `clase(x_new) == 'tensión'` y `x_new < b` (o si aún no existía ningún $b$).
   - **Sale:** si se cumple, **abandona inmediatamente el valle** y vuelve a `C3` (donde $b \leftarrow x_{\text{new}}$ y la prioridad 2 lanzará `C4` sobre el nuevo cruce más corto); si no, continúa en `C5.3`.
   - **Qué ocurre en detalle:** cubre el caso en que dos cruces quedaban escondidos entre dos puntos energéticos del barrido: al bajar hacia el aparente valle, el algoritmo tropieza con la zona donde manda la tensión y conmuta automáticamente a refinar ese primer cruce.
   - **Paso a paso interno:**
     1. Si `clase(x_new) == 'tensión'` y (`b is None` o `x_new < b`): actualiza `b = x_new`, abandona el bucle del valle y retorna a `C3`.

##### Diagrama (Subárbol `C5`)

```mermaid
flowchart TD
    C51["C5.1 Sonda de pendiente<br/>(a − Δ, coste ≤ 1)"]:::prep
    C52{"C5.2 ¿Queda valle candidato<br/>que pueda ganar?"}:::decision
    C53["C5.3 Refinar terna<br/>(áurea con η / Brent sin η)"]:::work
    C54{"C5.4 ¿x_new es 'tensión'<br/>a la izquierda de b?"}:::decision
    TO_C3(["Volver a C3 · Decisor central"]):::out
    TO_C7(["Sin presupuesto → ir a C7"]):::out

    C51 -->|"tras sonda (si era paso 3)"| TO_C3
    C51 -->|"sin presupuesto (sonda)"| TO_C7
    C52 -->|"no"| TO_C3
    C52 -->|"sí · terna (izq, c, der)"| C53
    C53 -->|"cerrado (tol_l / ruido)"| TO_C3
    C53 -->|"sin presupuesto (valle)"| TO_C7
    C53 --> C54
    C54 -->|"sí · abandonar valle"| TO_C3
    C54 -->|"no · seguir terna"| C53

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

---

#### Subárbol C6 — Certificación opcional por cota de celdas (`CROSSING_CERTIFY`)

##### Paso a paso bloque a bloque (Subárbol `C6` · bloques `C6.1` a `C6.4`)

1. **`C6.1` Verificación de la hipótesis física de monotonía de $RE$ y $DE$**
   - **Entra:** todas las evaluaciones con `details` (`RE`, `DE`), ordenadas por longitud, y el margen de ruido $\eta$.
   - **Se define / calcula:** comprueba para **todos los pares** $u < v$ (no sólo vecinos) que la energía disipada $DE$ no decrece y que no se viola la monotonía de $RE$ más allá del ruido: $RE(u) \cdot e^{-2\eta(u)} \le RE(v) \cdot e^{2\eta(v)}$.
   - **Sale:** confirmación de hipótesis válida hacia `C6.2`, o desactivación de la cota global (devuelve el control a `C3` con motivo `'certificate_open'` si se pidió certificar).
   - **Qué ocurre en detalle:** comparar todos los pares evita que pequeños descensos ocultos dentro del margen $\eta$ entre vecinos se acumulen a lo largo del intervalo sin ser detectados.
   - **Paso a paso interno:**
     1. Recorre todos los pares $u < v$ de evaluaciones válidas.
     2. Si $DE(u) > DE(v)$ o $RE(u) e^{-2\eta(u)} > RE(v) e^{2\eta(v)}$, invalida la cota por celdas.

2. **`C6.2` Cálculo de la cota inferior por celda y de la brecha global**
   - **Entra:** las celdas consecutivas $[u, v]$ de puntos evaluados y el $F_{\sup}(\text{mejor})$ actual.
   - **Se define / calcula:** para cada celda $[u, v]$ calcula su cota inferior garantizada $L_{[u,v]} = \max\left(t_{SC}(u),\ e^{-\eta(v)} \sqrt{DE(u) / RE(v)}\right)$ (y a la derecha del último punto evaluado, $t_{SC}$ de ese punto). Toma la menor cota $L_{\text{global}} = \min L_{[u,v]}$ y calcula la brecha relativa $\max(0, (F_{\sup}(\text{mejor}) - L_{\text{global}}) / L_{\text{global}})$.
   - **Sale:** la brecha global y la celda $[u^*, v^*]$ con menor cota inferior hacia `C6.3`.
   - **Qué ocurre en detalle:** el cálculo de esta cota es **gratuito** (cero análisis de Abaqus) y demuestra cuánto podría bajar en el peor caso el mínimo real en cualquier punto no visitado de todo $[l_{\min}, l_{\text{fin}}]$.
   - **Paso a paso interno:**
     1. Evalúa $L_{[u,v]}$ en cada intervalo entre dos evaluaciones consecutivas.
     2. Identifica la celda más débil $[u^*, v^*]$ y calcula `brecha_global`.

3. **`C6.3` Comprobación de cierre de certificación (`brecha ≤ tol_t` o `ancho ≤ tol_l`)**
   - **Entra:** la celda más débil $[u^*, v^*]$, `brecha_global`, $\mathrm{tol}_t$ y $\mathrm{tol}_l$.
   - **Se define / calcula:** comprueba si `brecha_global <= tol_t` (certificación cerrada) o si `v* - u* <= tol_l` (ya no se puede partir más y queda `'certificate_open'`).
   - **Sale:** si se cumple alguna condición de parada, devuelve el control a `C3`; si no, pasa a `C6.4` para dividir la celda.
   - **Qué ocurre en detalle:** evita partir indefinidamente una celda que ya alcanzó la resolución mínima de la malla.
   - **Paso a paso interno:**
     1. Evalúa `brecha_global <= tol_t` (éxito) o `v* - u* <= tol_l` (`'certificate_open'`).
     2. Si ninguna se cumple, transfiere $[u^*, v^*]$ a `C6.4`.

4. **`C6.4` Evaluación del centro geométrico de la celda más débil**
   - **Entra:** la celda más débil $[u^*, v^*]$ y el presupuesto restante (`budget_left`).
   - **Se define / calcula:** comprueba presupuesto y evalúa el centro geométrico $m = \sqrt{u^* \cdot v^*}$ para partir $[u^*, v^*]$ en dos celdas más pequeñas y elevar su cota inferior.
   - **Sale:** la nueva evaluación de vuelta a `C3` (o a `C7` si se agotó el presupuesto en fase `'certificate'`, manteniendo válido el punto devuelto y **sin** pedir respaldo).
   - **Qué ocurre en detalle:** cada evaluación parte por la mitad la región más incierta del intervalo; si descubre un punto de tensión más corto o un valle nuevo, al volver a `C3` el algoritmo reacciona automáticamente.
   - **Paso a paso interno:**
     1. Comprueba presupuesto; si falta, sale a `C7` con `pending = ['certificate']` y `fallback_recommended = False`.
     2. Evalúa `m = sqrt(u* * v*)` y retorna a `C3`.

##### Diagrama (Subárbol `C6`)

```mermaid
flowchart TD
    C61{"C6.1 ¿RE y DE<br/>no decrecen?"}:::decision
    C62["C6.2 Cota L_[u,v] por celda<br/>y brecha global"]:::opt
    C63{"C6.3 ¿brecha ≤ tol_t<br/>o ancho ≤ tol_l?"}:::decision
    C64["C6.4 Evaluar centro √(u·v)"]:::work
    TO_C3(["Volver a C3 · Decisor central"]):::out
    TO_C7(["Sin presupuesto → ir a C7"]):::out

    C61 -->|"no (hipótesis rota)"| TO_C3
    C61 -->|"sí"| C62
    C62 --> C63
    C63 -->|"sí (cerrada o abierta)"| TO_C3
    C63 -->|"no · seguir certificando"| C64
    C64 -->|"evaluado"| TO_C3
    C64 -->|"sin presupuesto"| TO_C7

    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef opt fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

---

#### Subárbol C7 — Empaquetado de salida, brechas y señal de respaldo

##### Paso a paso bloque a bloque (Subárbol `C7` · bloques `C7.1` a `C7.3`)

1. **`C7.1` Selección del ganador y cálculo final de las tres brechas**
   - **Entra:** todas las evaluaciones realizadas, `a`, `b`, `a0`, `b0`, `l_fin` y las cotas por celdas (si la hipótesis de `C6.1` se cumple).
   - **Se define / calcula:** elige `mejor` como la evaluación finita de menor cota superior $F_{\sup}$ (a igualdad, favorece a $b$ si participa en el empate sobre perfil 1D no decreciente; en otro caso, la grieta más corta), anota también `best_observed` (menor $F$ observado) y calcula las tres brechas respecto a $F_{\sup}(\text{mejor})$: en $[a, l_{\text{fin}}]$, en $[a_0, l_{\text{fin}}]$ y global por celdas.
   - **Sale:** el ganador (`x`, `factor`, `factor_upper`, `winner`, `best_observed`) y el diccionario `gaps` hacia `C7.2`.
   - **Qué ocurre en detalle:** garantiza que la candidata devuelta y las brechas que la certifican se refieran **siempre al mismo punto** y coincidan con el último punto que disparó `on_best` (el ODB guardado en disco).
   - **Paso a paso interno:**
     1. Si no existe ninguna evaluación con valor finito, fija `x = None`, `factor = None`, `factor_upper = None`.
     2. En caso contrario, ordena las evaluaciones finitas por la regla de desempate común y calcula las tres brechas con $\max(0, (F_{\sup}(\text{mejor}) - L)/L)$.

2. **`C7.2` Asignación de `scenario`, `stop_reason`, `phase`, `converged` y `pending`**
   - **Entra:** el ganador `mejor`, el tipo de cierre del cruce/valle, la fase donde se detuvo y si se agotó el presupuesto o se quedó abierta la certificación.
   - **Se define / calcula:** rellena de forma separada los cinco indicadores de estado según las tablas del apartado 7.2 y 7.4:
     - `stop_reason`: `'tolerance'` (único caso con `converged = True`), `'budget'`, `'noise'`, `'numerical_limit'`, `'certificate_open'`, `'not_applicable'`, `'inadmissible_path'` o `'no_finite_candidate'`.
     - `scenario`: `'lower_end'`, `'crossing'`, `'energy_valley'`, `'no_crossing'` o `'undetermined'`.
     - `pending`: lista de comprobaciones pendientes (`'valley'`, `'certificate'`).
   - **Sale:** los metadatos de estado completos hacia `C7.3`.
   - **Qué ocurre en detalle:** evita reducir una búsqueda física rica a un simple booleano `True/False`: distingue claramente «cruce bien resuelto al que sólo le faltó presupuesto para certificar celdas» de «búsqueda cortada a medias durante el barrido».
   - **Paso a paso interno:**
     1. Asigna `stop_reason` y fija `converged = (stop_reason == 'tolerance')`.
     2. Asigna `scenario` (comparando si `mejor` coincide con $l_{\min}$, con $a$ o $b$, o con un punto interior de valle) y construye `pending`.

3. **`C7.3` Señal de respaldo (`fallback_recommended`) y entrega de `OptimizationResult`**
   - **Entra:** `stop_reason`, `phase` y todos los datos empaquetados en `C7.1`–`C7.2`.
   - **Se define / calcula:** fija `fallback_recommended = True` **únicamente** cuando la búsqueda quedó incompleta por presupuesto (`stop_reason == 'budget'` durante las fases `'sweep'`, `'crossing'` o `'valley'`) o ante una incompatibilidad excepcional de configuración (`stop_reason == 'not_applicable'`). En todos los demás casos (ruido, límite numérico, sonda de pendiente, certificación, camino no admisible, sin candidato finito) fija `fallback_recommended = False`.
   - **Sale:** el objeto `OptimizationResult` completo hacia `O6` (en `minimize_cc`).
   - **Qué ocurre en detalle:** `'crossing'` nunca lanza el respaldo por sí misma; simplemente informa con precisión si conviene hacerlo y deja la decisión de ejecución y presupuesto a `minimize_cc` (`O6`).
   - **Paso a paso interno:**
     1. Evalúa `fallback_recommended = (stop_reason == 'not_applicable') or (stop_reason == 'budget' and phase in ('sweep', 'crossing', 'valley'))`.
     2. Construye y devuelve `OptimizationResult` con el mensaje legible para el usuario.

##### Diagrama (Subárbol `C7`)

```mermaid
flowchart TD
    C71["C7.1 Ganador (menor F_sup) y 3 brechas"]:::out
    C72["C7.2 Asignar scenario, stop_reason, phase y pending"]:::out
    C73["C7.3 Fijar fallback_recommended y devolver OptimizationResult"]:::out

    C71 --> C72 --> C73

    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```
### 7.2 Pseudocódigo

```text
comprobar las entradas: 0 < l_min < l_max; tolerancias positivas y finitas; presupuesto y puntos de barrido
    enteros; margen de ruido entre 0 y 1
    tol_l debe poder distinguirse con la resolución con que se guardan las longitudes: si no, error de entrada
asegurar el análisis sin grieta: ensure_uncracked_job             (no lanza ningún análisis con grieta)
perfil ← tensiones sin grieta a lo largo del camino hasta l_max   (una lectura del ODB)
t_SC(l) ← factor tensional del perfil hasta l                     (barato: se interpola la tensión en l y después
                                                                   se actualiza el mínimo de los puntos anteriores)
si t_SC no es positivo en algún punto: error de entrada           (un factor nulo o negativo no se optimiza)
si algún valor de t_SC es menor que otro anterior: "no aplicable"  (se compara con el mayor de los anteriores; pasar
                                                                   de infinito a finito también es decrecer)
l_fin ← extremo superior finito del dominio efectivo             (se aproxima la frontera desde el lado admisible)
si t_SC ya es infinito en l_min: "camino no admisible en tensión"
η(l) ← CROSSING_NOISE_MARGIN, cota del error de ln t_EC           (medida en F1-T1; 0 si no se conoce)
n0   ← CROSSING_SWEEP_POINTS

evaluar(l): análisis con grieta en la longitud pedida, con caché y presupuesto
    la clave de la caché sólo sirve para encontrar un registro: la longitud del punto es la que se evaluó
    cada lanzamiento gasta presupuesto, termine bien o mal
    t_EC infinito se admite: esa grieta no libera energía, y ahí manda la energía
    t_EC nulo, negativo o no numérico, o un análisis que no termina bien: error de la evaluación, no un valor
    cada evaluación da también su energía disipada DE              (si no, se toma proporcional a la longitud)
F(l)     = max( t_SC(l), t_EC(l) )                                (el criterio observado)
F_sup(l) = max( t_SC(l), e^η(l) · t_EC(l) )                       (cota superior de su valor real)
h(l)     = ln t_SC(l) − ln t_EC(l)
clase(l):  sin margen:  "tensión" si t_SC(l) >= t_EC(l); "energía" si no     (se comparan los factores, no sus logaritmos)
           con margen:  "energía" si h(l) < −η(l); "tensión" si h(l) > η(l); "incierto" en otro caso
b     = punto evaluado más corto de clase "tensión"               (a su derecha el criterio no puede valer menos)
a     = punto evaluado más largo de clase "energía" a la izquierda de b
mejor = punto evaluado de menor F_sup finito; a igualdad, b si es uno de los empatados; si no, la grieta más corta
brecha(L) = max(0, ( F_sup(mejor) − L ) / L)                        (cuánto puede quedar por debajo de mejor el mínimo
                                                                   de un tramo cuya cota inferior es L)

evaluar n0 longitudes repartidas en escala logarítmica entre l_min y l_fin, de menor a mayor
    detener el barrido en la primera de clase "tensión"           (poda exacta)
si l_min es "tensión":                  devolver l_min; escenario "extremo inferior"   (es el mínimo del intervalo)
si no hay b y algún punto es "incierto": devolver; motivo "resolución insuficiente"
si ningún punto tiene t_EC finito:      devolver sin punto; motivo "sin candidato finito"

repetir, mirando en este orden qué queda por hacer:                (cada evaluación nueva vuelve al principio)
    1. hay b pero no hay a:                            devolver; motivo "resolución insuficiente"
    2. el cruce [a, b] no se ha refinado:              refinar_cruce
    3. no se ha sondeado la pendiente junto a este a:  sondear_pendiente
    4. queda algún valle que pueda ganar:              refinar_valle, empezando por el de menor valor
    5. CROSSING_CERTIFY y la brecha global > tol_t:    evaluar el centro, en escala logarítmica, de la celda con
                                                       la cota más baja; se deja si esa celda mide tol_l o menos
                                                       o si los puntos contradicen la hipótesis
    6. nada:                                           salir

refinar_cruce:                                                      (a0, b0 ← a, b al empezar)
    repetir:
        si [ min(F_sup(a), F_sup(b)) − t_SC(a) ] / t_SC(a) <= tol_t:  salir; cierre "carga"
        si b − a <= tol_l:                                            salir; cierre "longitud"
        si hay puntos "inciertos" entre a y b:                      (cerca del cruce h no se distingue del ruido)
            lados ← [a, primer incierto] y [último incierto, b], si miden más que tol_l
                    y t_SC cambia en ellos más que tol_t
            si no queda ningún lado:  salir; cierre "ruido"
            m ← punto medio del lado en el que más cambia t_SC
        si no, si t_EC(a) es infinito o h(a) no sale negativo por redondeo:
            m ← media geométrica de a y b                           (no hay valor que interpolar: bisección en ln l)
        si no:
            m ← punto que propone Brent para la raíz de h en [a, b]
            si Brent ya ha dado con la raíz, o su punto no se distingue de a ni de b:
                m ← b − tol_l: paso de cierre                       (por el lado de la energía)
                si tampoco se distingue:  m ← punto medio de a y b, que ya no es paso de cierre
        si m no se distingue de a ni de b:  salir; cierre "numérico"
        evaluar m                                                   (a o b pasan a ser m, según su clase)
        si era el paso de cierre y m es "energía":  salir; cierre "longitud"   (no se vuelve a medir el ancho)

sondear_pendiente:                                                  (sólo añade un punto: si hay valle lo dice el paso 4)
    Δ ← max(tol_l, 0.05 · a)
    si hay un punto evaluado p con tol_l <= a − p <= Δ: no se evalúa nada
    si no: evaluar p = max(l_min, a − Δ), salvo que a − p < tol_l   (por debajo de la resolución no hay pendiente)

valles: entre los puntos evaluados hasta a, o entre todos si no hay b, los mínimos locales de F_sup:
            no mayores que su vecino izquierdo, menores que el derecho y menores que alguno de los dos
        se descartan los ya refinados, con los vecinos que empatan con ellos (una meseta se refina una vez),
            los que tienen los dos vecinos a tol_l o menos y, si hay cota por celdas, aquellos cuyas dos
            celdas vecinas no dejan mejorar al mejor punto en más de tol_t
refinar_valle: sección áurea sobre la terna (vecino izquierdo, mínimo, vecino derecho)
    el punto del centro es el mejor que se ha podido distinguir al comparar los valores de la terna
    cada punto nuevo se compara con el centro por sus valores observados, en logaritmos:
        menor, por más que η(nuevo) + η(centro):   pasa a ser el centro
        mayor, por más que esa suma, o sin margen:  se acerca ese extremo
        en otro caso:                               se deja el valle; cierre "ruido"
    si el punto nuevo es "tensión" y queda a la izquierda de b: se abandona el valle   (hay un cruce más corto)
    termina cuando la terna mide tol_l o menos

cota por celdas, si se declara que RE y DE no decrecen con la longitud:
    en cada celda [u, v] de puntos evaluados consecutivos:  max( t_SC(u), e^(−η(v)) · sqrt( DE(u) / RE(v) ) )
    a la derecha del último punto evaluado:                  t_SC de ese punto
    no se da si DE decrece entre dos puntos, o si para algún par u < v, vecinos o no,
        RE(u) · e^(−2η(u)) > RE(v) · e^(2η(v))

si un lanzamiento superaría el presupuesto: devolver con motivo "presupuesto agotado" y la fase
    en el barrido, al refinar el cruce o en un valle:  la búsqueda queda incompleta; pide el respaldo
    en la sonda de pendiente:                          el punto vale; queda pendiente comprobar el valle
    al certificar:                                     el punto vale; queda pendiente cerrar la brecha global
si un t_SC nuevo no cabe entre sus vecinos conocidos: "no aplicable"; pide el respaldo

devolver:
    el punto mejor, con su valor observado, su cota superior y su clase; el de menor valor observado, si es otro
    a, b, a0 y b0; cómo se cerró el cruce; las tres brechas; el intervalo pedido y [l_min, l_fin]
    escenario, motivo de parada, fase, si se alcanzó la tolerancia, si procede el respaldo y qué quedó pendiente
    análisis lanzados y aciertos de caché
motivo de parada, si no se agotó el presupuesto:
    "resolución insuficiente"   el cruce se cerró por ruido, el punto devuelto es incierto, su valle se dejó
                                por ruido, o no hay b y algún punto es incierto
    "límite numérico"           el cruce o el valle del punto devuelto se dejaron por no poder distinguir puntos
    "certificación sin cerrar"  se pidió certificar y la brecha global no bajó de tol_t
    "tolerancia"                en los demás casos: es el único con el que la búsqueda se da por convergida
escenario:
    "extremo inferior"   manda la tensión en l_min
    "indeterminado"      la búsqueda quedó incompleta, el punto devuelto es incierto, no hay a, o no hay b y algún punto es incierto
    "sin cruce"          no hay b
    "cruce"              el punto devuelto es a o b
    "valle energético"   el punto devuelto es otro
```

Lo que acompaña al punto devuelto. Cada brecha compara una cota inferior del mínimo en un tramo con la cota superior del punto devuelto, $F_{sup}$:

| Brecha | Cota inferior $L$ | Tramo en el que vale | Hipótesis | Uso |
|---|---|---|---|---|
| En $[a, l_{fin}]$ | $t_{SC}(a)$, con el $a$ final | $[a, l_{fin}]$ | $t_{SC}$ no decrece | Criterio de parada del cruce, aplicada a sus dos extremos |
| En $[a_0, l_{fin}]$ | $t_{SC}(a_0)$ | $[a_0, l_{fin}]$ | $t_{SC}$ no decrece | Garantía en todo el tramo inicial, haya los cruces que haya |
| Global | La menor, entre las celdas $[u,v]$ de puntos evaluados, de $\max\{t_{SC}(u),\ e^{-\eta(v)}\sqrt{DE(u)/RE(v)}\}$ | Todo el intervalo | Además, $RE$ y $DE$ no decrecen con la longitud | Con `CROSSING_CERTIFY`, criterio para seguir refinando |

Cómo se leen:

- **Las tres valen $\max(0,(F_{sup}-L)/L)$ y usan el mismo $F_{sup}$.** Una brecha de 0.58 limita a un 37 % la mejora respecto a $F_{sup}$, $0.58/1.58$. Si la cota inferior de un tramo supera a $F_{sup}$, su brecha vale cero.
- **El punto devuelto y las brechas hablan del mismo punto.** Con margen de ruido, el punto de menor valor observado puede valer en realidad más que otro. Se devuelve el de menor cota superior, que es exacta donde manda la tensión y lleva el factor $e^{\eta}$ donde manda la energía. El de menor valor observado se anota aparte. Devolver uno con las brechas del otro daría una garantía que no es suya.
- **$a_0$ es el punto de energía con el que empezó el refinamiento.** Suele ser un punto del barrido. Si el cruce apareció al refinar un valle o al certificar, es un punto de esa búsqueda.

Las dos primeras no dicen nada a la izquierda de su tramo. Ahí el mínimo puede ser menor: es el escenario B, un valle de $t_{EC}$. Lo cubren tres cosas: el barrido, el refinamiento de los mínimos locales que muestran los puntos evaluados y la sonda de pendiente junto al cruce. Reducen el riesgo; no lo eliminan. Un mínimo más estrecho que la separación entre dos puntos evaluados puede pasar inadvertido, también el que quede entre la sonda y el cruce.

**La cota por celdas** sí cubre todo el intervalo, a cambio de una hipótesis física. Sale del punto 6 del apartado 3. A la derecha del último punto evaluado sólo se conoce $t_{SC}$. Cuatro cosas que conviene tener presentes:

- **La hipótesis.** En el continuo es consecuencia del principio de mínima energía potencial, con el mismo camino, las mismas cargas, elasticidad lineal y caras libres o en contacto sin fricción. En el modelo discreto no está garantizada sin más: hace falta que lo que puede representar la malla con la grieta larga incluya lo que representa con la corta. Los puntos evaluados sólo pueden contradecirla, nunca probarla. Se comparan todos los pares de puntos, no sólo los vecinos: con margen de ruido, dos vecinos pueden ser compatibles y el primero con el último no. Si la contradicen, la brecha global no se informa.
- **Hace falta la energía disipada de cada evaluación.** La forma $t_{EC}(v)\sqrt{u/v}$ sólo vale si $DE$ es proporcional a la longitud, como hoy. Si F1-T1 muestra que la longitud efectiva va de elemento en elemento y la energía disipada se calcula con ella, deja de valer. Por eso la cota se escribe con $DE$ y $RE$, que llegan con los detalles de cada evaluación ([02](02-arquitectura-y-configuracion.md)).
- **El escalonado no la rompe.** Una energía liberada que sube a escalones sigue sin decrecer. En el prototipo la cota vale también con $t_{EC}$ en escalera y en diente de sierra.
- **Calcularla es gratis; cerrarla cuesta análisis.** Con los 8 análisis del modelo semianalítico la brecha global vale 0.58, porque una celda del barrido es ancha. Evaluando cada vez el centro de la celda con la cota más baja, baja al 1 % con 19 análisis y al 0.1 % con 27: 2.4 y 3.4 veces los 8 de la búsqueda sin certificar. En un mínimo interior suave cuesta más: 46 análisis para el 1 %. Son cifras del [Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.7. Por eso el refinamiento es opcional y la brecha se informa siempre que se puede.

Sin esa hipótesis, la única cota que vale en todo el intervalo es $t_{SC}(l_{min})$, y suele ser muy holgada.

### 7.3 Decisiones de diseño

| Aspecto | Decisión | Motivo |
|---|---|---|
| Función de cruce | $h=\ln t_{SC}-\ln t_{EC}$ | Sin unidades. Para grietas cortas las dos ramas son rectas frente a $\ln l$ y $h$ sólo diverge de forma logarítmica. Es un cambio de escala: no suaviza los quiebros de $t_{SC}$ |
| Variable | $\ln l$ en el barrido | Las curvas son leyes de potencia para grietas cortas |
| Método de raíz | Brent; bisección como recurso | Mantiene un intervalo con signos opuestos. La continuidad garantiza que el intervalo contiene una raíz. Si hay un salto, los signos acotan la transición y se informa el intervalo y el motivo de parada. Es superlineal cuando la función es suave junto a la raíz; si no lo es, se queda en bisección. ITP es una alternativa con la misma garantía. Sólo se interpola entre valores finitos: si el factor energético es infinito en un extremo, se biseca |
| Entradas | Antes de empezar se comprueba que $l_{min}$ es positivo, que $t_{SC}$ es positivo en todo el perfil, que el presupuesto y el número de puntos del barrido son enteros y que el margen de ruido está entre 0 y 1. Cada $t_{EC}$ evaluado debe ser positivo | Se trabaja con logaritmos. Un factor tensional negativo no es un caso que optimizar: es el defecto del criterio tensional del código actual ([02b](02b-fase0-correcciones.md)). Un presupuesto de 1.5 dejaría lanzar dos análisis |
| Longitud evaluada | El análisis se lanza en la longitud pedida. La clave de la caché, redondeada a 12 cifras significativas, sólo sirve para encontrar un registro, y el punto lleva la longitud con la que se evaluó. Los extremos del intervalo se evalúan en su valor exacto | Evaluar en la clave mueve la punta de la grieta. En el prototipo anterior un extremo salía del intervalo o caía al otro lado de un salto de $t_{SC}$ |
| Zona admisible | Si $t_{SC}$ se hace infinito dentro del intervalo, la búsqueda se limita a $[l_{min}, l_{fin}]$, con $l_{fin}$ el extremo representable del lado finito más próximo a la frontera. En el cruce por tensión cero la propia frontera puede tener $t_{SC}$ infinito. El resultado da el intervalo pedido y el efectivo | Recortar en el último punto leído deja fuera una franja admisible, y el mínimo puede estar en ella |
| Raíz alcanzada por un solo lado | Si Brent da con la raíz y el intervalo sigue abierto, se evalúa un punto a `tol_l` de ella, hacia el lado de la energía. Si ahí manda la energía, se sale del refinamiento sin volver a medir el ancho del intervalo | Cierra el intervalo y, con él, la brecha. Si en ese punto manda la tensión, el cruce encontrado no era el primero y se sigue refinando a su izquierda. La salida explícita evita un bucle sin fin: por redondeo, $b-(b-\mathrm{tol}_l)$ puede superar la tolerancia, y el paso se repetiría sin evaluar nada nuevo |
| Progreso | Antes de evaluar un punto se comprueba que se distingue de los dos extremos del intervalo que estrecha. Una tolerancia en longitud por debajo de la resolución con que se guardan las longitudes se rechaza al entrar. Si un punto no se distingue, se sale con el cierre «numérico», con el intervalo y las tolerancias realmente alcanzadas | Con la raíz exacta en el extremo superior y una tolerancia menor que la resolución de la máquina, el paso de cierre volvía a caer en el mismo extremo y el bucle no terminaba. Lo encontró la revisión del 8 de diciembre |
| Banda de ruido | Cuando aparece un punto de signo incierto dentro del cruce, se deja Brent y se acercan $a$ y $b$ por bisección a los dos bordes de la banda en la que $h$ no se distingue del ruido. Se deja un lado cuando mide menos que la tolerancia en longitud o cuando $t_{SC}$ cambia en él menos que la tolerancia en carga. Con los dos agotados, el cruce queda cerrado por «ruido» | Cerca del cruce el signo de $h$ ya no informa. Parar en el primer punto incierto es más barato y deja una brecha grande: en el prototipo, con margen 0.02 y diente de sierra, de 7 a 10 análisis y una brecha del 6.6 al 7.8 %; estrechando, de 18 a 22 análisis y del 1.2 al 1.6 %. Qué conviene se decide en F1-T7 con el ruido medido. Empezar la bisección donde la pendiente de $h$ predice el borde de la banda ahorraría análisis; no se ha prototipado |
| Presupuesto | Cuenta lanzamientos, también los que fallan, y se comprueba antes de cada uno: barrido, cruce, sonda de pendiente, valles y refinamiento de celdas. El resultado dice en qué fase se paró y si procede el respaldo | Ninguna fase puede superarlo. Agotarlo en la sonda de pendiente, con el cruce ya cerrado, no invalida el cruce. Agotarlo al certificar no cambia el punto devuelto. La caché evita lanzamientos; su tamaño no es el contador |
| Sin cruce observado | Si en ningún punto del barrido manda la tensión, se refinan los mínimos locales que muestren los puntos evaluados, con el criterio completo, y cada punto nuevo se clasifica. Si en uno manda la tensión, se pasa a refinar el cruce | Entre dos puntos del barrido puede haber dos cruces. Minimizar sólo $t_{EC}$ lleva entonces a un punto donde manda la tensión: en el primer prototipo devolvía un 2.5 % de más con la etiqueta «sin cruce» |
| Varios cruces | $b$ es siempre el punto evaluado más corto donde manda la tensión. Un punto de tensión nuevo a su izquierda lo sustituye, en cualquier fase, y el cruce se vuelve a refinar. Lo que no se evalúa no se ve: entre $a_0$ y $a$ puede quedar otro cruce | Como $t_{SC}$ no decrece, a la derecha de un punto de tensión el criterio no puede valer menos que en él. El efecto de un cruce no visto está acotado por la brecha en $[a_0, l_{fin}]$, que el resultado da siempre. Para reducirla hay que repetir con más puntos de barrido, `CROSSING_SWEEP_POINTS` |
| Pendiente junto al cruce | Con el cruce refinado, se asegura un punto evaluado a la izquierda de $a$, a una distancia entre la tolerancia en longitud y $\Delta$, el mayor de esa tolerancia y el 5 % de $a$. Si ya hay uno, no se evalúa nada; si no, cuesta un análisis. La sonda sólo añade un punto: si hay valle lo deciden los valores evaluados | Si $t_{EC}$ crece hacia el cruce, el mínimo no está en él sino en un valle a su izquierda. Sin esta comprobación, un valle pegado al cruce y situado entre dos puntos del barrido pasa inadvertido: lo mostró el prototipo del [Anexo A](anexos/A-benchmark-semianalitico.md). Un punto más cercano que la tolerancia en longitud no sirve: por debajo de la resolución no hay pendiente que medir |
| Valle | Se refina cada mínimo local de los puntos evaluados en la zona donde manda la energía, desde la terna que forma con sus dos vecinos y empezando por el de menor valor. El punto central retiene el mejor valor distinguible con el margen. La comparación global conserva todas las evaluaciones, incluidas las del último intento en un valle que se cerró por ruido. Una meseta se refina una sola vez. Con cota por celdas, se salta el valle cuyas dos celdas vecinas no dejan mejorar el mejor punto en más de la tolerancia en carga. Sección áurea si hay margen de ruido; Brent para mínimos, con la misma terna de partida, si no lo hay | Refinar sólo el mejor punto del barrido puede dejar sin tocar un valle más profundo: en un caso con dos valles anchos el prototipo anterior devolvía el menos profundo, con un error del 17 %. La terna garantiza que el resultado no es peor que el mejor punto ya evaluado. Refinar un valle no significa que el mínimo esté en él: puede quedar por encima del cruce. El prototipo sólo usa sección áurea |
| Tolerancia en longitud | `LENGTH_TOLERANCE`; si es `None`, la resolución en longitud que acompaña al perfil de tensiones: la mayor cuerda entre los segmentos de elemento que se solapan con el intervalo de búsqueda ($s_{k+1}\gt l_{\min}$ y $s_k\lt l_{\max}$). Sale de una lectura aparte del mismo camino, definida sólo por sus dos extremos y con los cortes con las aristas de los elementos. Sin perfil y sin tolerancia explícita, error antes de evaluar | Refinar por debajo de la resolución no aporta nada. En una lectura con los `PATH_POINTS` puntos del perfil cada cuerda larga quedaría partida, y la mayor diferencia entre abscisas dependería de esa bandera y no de la malla. F1-T1 comprueba si esa cuerda es de verdad la resolución de $t_{EC}$ |
| Tolerancia en carga | `FACTOR_TOLERANCE`, relativa, aplicada a la brecha en $[a, l_{fin}]$ de los dos extremos del cruce. El resultado dice si el cruce se cerró por carga o por longitud | No se para porque dos iteraciones se parezcan: se para cuando el error posible está acotado. Cerrar por longitud no acota la carga: con una tolerancia en carga de $10^{-4}$, el modelo cierra por longitud con una brecha de $2.8\cdot10^{-4}$ |
| Resultado | El mejor punto **evaluado**, nunca uno interpolado: el de menor cota superior $F_{sup}$. A igualdad de valor, $b$ si es uno de los empatados; si no, la grieta más corta | La carga devuelta corresponde siempre a un análisis real. En una meseta de $t_{SC}$ la regla devuelve el extremo del cruce. No depende del orden de evaluación, y el punto devuelto es siempre el último que pasó a ser el mejor: así el ODB guardado en ese momento es el suyo ([02](02-arquitectura-y-configuracion.md), «Visualización») |
| Margen de ruido | $\eta$ es una cota del error de $\ln t_{EC}$. Cada punto se clasifica: manda la energía si $h\lt-\eta$, manda la tensión si $h\gt\eta$, incierto en otro caso. Sin margen se comparan los dos factores. Un punto incierto no se usa para podar ni para acotar. Es la bandera `CROSSING_NOISE_MARGIN`, un número | Las garantías valen si $\eta$ acota de verdad el error en los puntos que se comparan. Un margen constante elegido para el entorno del cruce no acota el error en todo el intervalo: en el modelo del diente de sierra con $d=0.05$ el error vale en torno a 0.02 junto al cruce y llega a 0.35 en $l=0.1$. Las brechas frente a la curva suave necesitan un margen que dependa de la longitud. En ese modelo $\ln(1+d/l)$ lo acota en todo el intervalo, y el prototipo lo admite como función. Si F1-T1 confirma el escalonado, el margen no puede valer cero y hay que decidir su forma: un número, o un número más un término que crezca hacia las grietas cortas. No se añade otra bandera hasta tener esa medida |
| Perfil de $t_{SC}$ | Opcional. Es el argumento `stress_profile` de `minimize_cc`: un objeto con las abscisas y las tensiones leídas, el tramo en el que el factor es finito, si está garantizado que no decrece y la resolución en longitud | Con él, $t_{SC}$ se conoce en cualquier longitud y no decrece por construcción. Sin él, la estrategia usa el $t_{SC}$ que devuelve cada evaluación: no puede recortar el intervalo de antemano, exige una tolerancia en longitud explícita y sólo se aplica si esos valores no decrecen. El muestreo actual, con 100 puntos nuevos para cada longitud, no lo garantiza. Si dos evaluaciones lo contradicen, la estrategia se declara no aplicable |
| Una sola fuente de $t_{SC}$ | Si hay perfil, la función objetivo devuelve el $t_{SC}$ de ese perfil: `Compute_crit_factor_FFM` lo recibe y no vuelve a muestrear el camino | Hoy cada evaluación muestrea el camino con sus propios 100 puntos. Con dos muestreos habría dos $t_{SC}$ para la misma longitud, y la brecha, el $t_{CC}$ de la traza y el del ODB guardado podrían no coincidir. Diseño en [02](02-arquitectura-y-configuracion.md) |
| Energía no válida | Cuatro casos distintos. Un factor energético infinito es un dato: esa grieta no libera energía, o libera una cantidad que no se distingue de cero. Uno nulo, negativo o no numérico, o un análisis que no termina bien, es un fallo de la evaluación y detiene la búsqueda con un error. Una energía liberada claramente negativa también lo es. Y si ningún punto evaluado tiene valor finito, el resultado no lleva longitud ni carga | Hoy el núcleo toma el valor absoluto de $DE/RE$: una energía liberada negativa da un factor positivo que pasa cualquier comprobación. La regla del signo, con su umbral, está en [02](02-arquitectura-y-configuracion.md), Subesquema 2E («Contratos del núcleo y confirmación previa»), y se implanta en F1-T3 |
| Escala | Las brechas y los puntos medios se calculan con logaritmos, sin productos intermedios. Sin margen, quién manda se decide comparando los dos factores | Multiplicar los dos factores por un número representable no debe cambiar el resultado. En el prototipo anterior, un producto auxiliar desbordaba con factores del orden de $10^{200}$, y dos factores que diferían en $10^{-14}$ se tomaban por iguales |
| Cota por celdas | Se calcula siempre que se declare la hipótesis y los puntos evaluados no la contradigan. Refinarla es opcional: bandera `CROSSING_CERTIFY`, desactivada por defecto | Es la única cota que cubre todo el intervalo. Cerrarla al 1 % y al 0.1 % cuesta 2.4 y 3.4 veces los análisis de la búsqueda en el modelo; se deja a elección de quien lanza el cálculo |
| Criterio tensional no monótono | `'crossing'` conmuta automáticamente a su **modo no monótono determinista**. Se comprueba sobre el perfil completo, antes de recortar, que ningún valor de $t_{SC}$ sea menor que otro anterior (pasar de infinito a finito también es decrecer). Si decrece, desactiva la poda estricta, la salida en $l_{\min}$ y las cotas tensionales de $a$/$a_0$; completa el barrido con el filtro barato $\min_{l'\ge l_0} t_{SC}(l')\ge F_{\text{mejor}}$, refina los mínimos locales con la terna (sección áurea/Brent) y conserva la cota por celdas si $RE$/$DE$ no decrecen | Así una única estrategia determinista sirve para cualquier geometría y cualquier variante de criterio (incluido `'average'` en Fase 2) sin añadir estrategias públicas adicionales como `'golden'` |

### 7.4 Cuándo se considera que ha fallado

| Señal | Qué se devuelve | ¿Pide el respaldo? |
|---|---|---|
| Entradas no válidas: extremo inferior nulo, factor tensional nulo o negativo, presupuesto que no es un entero, margen fuera de rango, tolerancia en longitud por debajo de la resolución | Error antes de evaluar | No. No es un fallo del optimizador |
| El análisis de Abaqus no termina bien, da un factor energético nulo, negativo o no numérico, o una energía liberada claramente negativa | Error de la evaluación. La traza se conserva hasta ese punto | No. No es un fallo del optimizador |
| El perfil de $t_{SC}$ decrece (p. ej. criterio `'average'`), o un $t_{SC}$ nuevo contradice a los ya conocidos | Conmuta al **modo no monótono determinista** dentro de `'crossing'` (barrido completo + filtro barato + refinamiento de valles) | No (salvo que agote el presupuesto sin cerrar los valles, en cuyo caso pide `'bayesian'`) |
| $t_{SC}$ infinito en todo el intervalo | Motivo «camino no admisible en tensión», sin punto | No. Ninguna estrategia tendría candidatas |
| Presupuesto agotado en el barrido, al refinar el cruce o al refinar un valle | Motivo «presupuesto agotado», con la fase. El mejor punto evaluado, con escenario «indeterminado» | **Sí**. La búsqueda quedó incompleta |
| Presupuesto agotado en la sonda de pendiente, con el cruce ya refinado | Motivo «presupuesto agotado», fase «sonda». El punto vale; queda pendiente comprobar el valle | No |
| Presupuesto agotado al certificar | Motivo «presupuesto agotado», fase «certificación». El punto vale; queda pendiente cerrar la brecha global | No |
| Signo de $h$ dentro del margen: en el barrido sin ningún punto de tensión, al estrechar el cruce, en el punto devuelto o en su valle | Motivo «resolución insuficiente»: el mejor punto evaluado y sus brechas | No. Es el límite de resolución: el optimizador actual tampoco lo resolvería |
| Un punto no se distingue de los extremos del intervalo que estrecha | Motivo «límite numérico»: el mejor punto evaluado, con el intervalo y las tolerancias realmente alcanzadas | No |
| Se pidió certificar y la brecha global no bajó de la tolerancia: la celda más débil ya mide la tolerancia en longitud, o los puntos contradicen la hipótesis | Motivo «certificación sin cerrar». El punto vale | No |
| Ningún punto evaluado tiene valor finito | Motivo «sin candidato finito», sin longitud ni carga | No. El optimizador actual tampoco tendría con qué trabajar |
| Factor energético infinito en algunos puntos | Se admite: ahí manda la energía. No se interpola con él | — |
| Ningún punto de tensión en el barrido | Se refinan los valles que muestren los puntos evaluados. Si aparece un punto donde manda la tensión, se refina ese cruce | — |
| Varios cruces dentro del tramo inicial | No se detecta, salvo que una evaluación caiga en un tramo de tensión más corto. El resultado lleva siempre la brecha desde $a_0$, que acota cuánto podría bajar el mínimo si hubiera un cruce anterior no visto | — |

En la arquitectura simplificada de dos estrategias (`'crossing'` + respaldo `'bayesian'`), el respaldo se pide principalmente si `'crossing'` agota el presupuesto antes de terminar la búsqueda (en el barrido, al refinar el cruce o al refinar un valle), o ante una incompatibilidad excepcional de configuración (`'not_applicable'`). El resultado lleva un indicador propio para eso; que la búsqueda no haya convergido no basta. Qué respaldo se ejecuta y con qué presupuesto lo decide `minimize_cc` ([02](02-arquitectura-y-configuracion.md), Subesquema 2C): `'bayesian'` tiene su cuota fija (`5 + 10`) en 1D de primer nivel reutilizando la caché (dentro de `'nested'` sólo se lanza si esa cuota cabe en el presupuesto restante).

Un solo indicador de convergencia no describe todos estos casos. El resultado lleva por separado el escenario, el motivo de parada, la fase, si se alcanzó la tolerancia, si procede el respaldo, qué quedó pendiente y qué evaluación es la devuelta ([02](02-arquitectura-y-configuracion.md), Subesquema 2C).

### 7.5 Coste esperado

| Caso | Análisis con grieta | Origen |
|---|---|---|
| Modelo semianalítico, sólo Brent desde los extremos del intervalo | 7 | Anexo A |
| Modelo semianalítico, pseudocódigo completo: barrido de 4 puntos, refinamiento y sonda de pendiente | 8 | Prototipo del Anexo A |
| El mismo caso con la energía en escalera, sin margen de ruido | 10 | Prototipo del Anexo A |
| El mismo caso con la energía en diente de sierra, sin margen de ruido | 12 a 30, según el paso del diente | Prototipo del Anexo A. Devuelve una carga entre un 0.30 % y un 0.74 % por debajo de la del modelo suave: es el artefacto. En uno de los cinco pasos ensayados agota un presupuesto de 30 |
| Escalera o diente de sierra con margen 0.02, parando en el primer punto incierto | 7 a 10 | Prototipo del Anexo A. Brecha en $[a, l_{fin}]$ del 6.6 al 7.8 % |
| Escalera o diente de sierra con margen 0.02, estrechando hasta la banda de ruido | 16 a 22 | Prototipo del Anexo A. Brecha del 1.2 al 1.6 % |
| Diente de sierra con un margen que acota el error en todo el intervalo, $\ln(1+d/l)$ | 16 a 25 | Prototipo del Anexo A. Brecha del 1.1 al 2.9 % |
| Modelo semianalítico con la brecha global cerrada al 1 % | 19 | Prototipo del Anexo A. 27 para el 0.1 % |
| Con un valle energético que refinar | 17 y 18 en los dos casos del prototipo | Prototipo del Anexo A, con sección áurea |
| Optimizador actual | 15, con repeticiones | Ejemplo 2 |

Todas las filas menos la última son del modelo semianalítico o de funciones sintéticas, no de Abaqus. El valor real sale de F1-T7 y F1-T10. El presupuesto inicial, `MAX_EVALUATIONS = 15`, alcanza para la búsqueda sin margen del modelo suave. No alcanza para estrechar con margen ni para certificar: en esos casos hay que subirlo.

El pseudocódigo se ha ejercitado con un prototipo sobre el modelo y sobre trece grupos de casos sintéticos: valle junto al cruce, energía en escalera y en diente de sierra, varios cruces, tensión en el extremo inferior, ausencia de cruce y cruces entre puntos del barrido, perfil tensional decreciente, presupuesto agotado en cinco fases distintas, raíz exacta con redondeo desfavorable y en el extremo del intervalo, mejor punto fuera del tramo inicial, valle que no gana al cruce, energía infinita, entradas no válidas y recorte del intervalo, y ruido, valles anchos y cambios de escala. Además se ha pasado sobre 6 000 casos aleatorios con solución conocida y sobre 13 200 combinaciones de presupuesto, barrido, margen y certificación: ninguna brecha quedó por debajo del error real y ninguna ejecución superó su presupuesto. Está en `anexos/prototipo_crossing.py` y `anexos/prueba_crossing.py`, y sus resultados en el [Anexo A](anexos/A-benchmark-semianalitico.md). No es la implementación: sirve para comprobar que el procedimiento termina y que lo que devuelve es coherente con lo que dice de ello. Está escrito para Python 3 y usa cosas que no existen en 2.7: al llevar su lógica a `src/` hay que rehacerlas con la lista de [02](02-arquitectura-y-configuracion.md), apartado 2.

![Convergencia de métodos escalares sobre el modelo semianalítico](figuras/convergencia-metodos-escalares.png)

La figura es del modelo semianalítico, que es suave. Cada punto es un análisis con grieta. La línea discontinua es lo mejor que puede dar la rejilla fija del optimizador actual.

## 8. La bayesiana mejorada *(ampliación / trabajo futuro)*

> [!NOTE]
> **Alcance simplificado de la Fase 1:** la Fase 1 implementa únicamente **dos estrategias** (`'crossing'` determinista principal + `'bayesian'` actual como respaldo). `'bayesian_composite'` **no forma parte del núcleo de Fase 1**; su diseño se conserva aquí como **ampliación / trabajo futuro** para el día en que se aborden búsquedas simultáneas de **3 o más parámetros** o evaluaciones en paralelo. No modifica `bayesian_optimization`.

### 8.1 Árbol y paso a paso de `'bayesian_composite'`

A diferencia del optimizador bayesiano actual (que entrena dos Procesos Gaussianos —uno para $t_{SC}$ y otro para $t_{EC}$— y usa una heurística en una rejilla fija de 100 puntos), `'bayesian_composite'` **sólo modela la parte cara** ($\ln RE$, o $\ln t_{EC}$ si $DE$ no se conoce de antemano) y la compone con el valor exacto y gratuito de $t_{SC}(x)$ para calcular una **mejora esperada exacta en logaritmos**.

#### Paso a paso bloque a bloque (`BC1` a `BC6`)

1. **`BC1` Comprobación del perfil $t_{SC}$, cálculo de $DE$ y diseño inicial**
   - **Entra:** los límites de búsqueda `bounds` (1D o varias variables), `profile` (evaluador barato de $t_{SC}(x)$), el presupuesto (`MAX_EVALUATIONS`) y la semilla reproducible `RANDOM_SEED`.
   - **Se define / calcula:** verifica que exista evaluador barato de $t_{SC}(x)$ (si falta, la estrategia se declara no aplicable y pasa a `BC6`); genera un diseño inicial reproducible con `random.Random(RANDOM_SEED)` (sin tocar el generador global) descartando candidatas con $t_{SC}(x) = \infty$, y evalúa esos puntos iniciales en Abaqus/caché registrando sus pares $(\ln l, \ln RE)$ (o $\ln t_{EC}$).
   - **Sale:** el conjunto inicial de evaluaciones finitas (los valores no finitos se guardan en traza pero **no** entran en el ajuste del modelo) hacia `BC2`.
   - **Qué ocurre en detalle:** al trabajar con $\ln l$ y $\ln RE$ y filtrar los valores infinitos antes del ajuste, el Proceso Gaussiano ya no sufre inestabilidades cuando una grieta cae en compresión ni depende de las unidades del problema.
   - **Paso a paso interno:**
     1. Comprueba la presencia del evaluador barato de $t_{SC}$; si falta, pasa a `BC6` con `'not_applicable'`.
     2. Sortea puntos iniciales en la zona con $t_{SC}$ finito usando un generador local `random.Random(RANDOM_SEED)`.
     3. Evalúa cada punto inicial vía `problem.evaluate(x)` y filtra los registros finitos para construir el conjunto de entrenamiento.

2. **`BC2` Normalización y ajuste del Proceso Gaussiano de $\ln RE$**
   - **Entra:** las evaluaciones finitas acumuladas $(\mathbf{x}_i, \ln RE_i)$ (o $\ln t_{EC,i}$ si $DE$ no se conoce a priori).
   - **Se define / calcula:** normaliza las entradas a $[0, 1]^d$, estandariza las salidas, ajusta la longitud de escala del núcleo RBF por máxima verosimilitud sobre una rejilla y factoriza la matriz de covarianzas mediante **Cholesky** con regularización explícita (en lugar de invertirla explícitamente).
   - **Sale:** el modelo sustituto ajustado capaz de predecir en cualquier candidata $\mathbf{x}$ la media $m_R(\mathbf{x})$ y la desviación estándar $s_R(\mathbf{x})$ de $\ln RE$ (sin término de regularización), que se traducen a la distribución gaussiana de $\ln t_{EC} \sim \mathcal{N}(\mu, s^2)$ con $\mu = (\ln DE - m_R)/2$ y $s = s_R / 2$.
   - **Qué ocurre en detalle:** si los datos entrenados son todos constantes o no hay ningún dato finito, el bloque trata esos casos límite de forma explícita sin producir `NaN` ni matrices singulares.
   - **Paso a paso interno:**
     1. Escala entradas a $[0, 1]^d$ y estandariza los valores de salida $\ln RE$.
     2. Selecciona los hiperparámetros del núcleo maximizando la log-verosimilitud marginal en una rejilla.
     3. Calcula el factor de Cholesky $L$ de $K + \sigma_n^2 I$ (en `numpy` puro, estable numéricamente).

3. **`BC3` Poda tensional y maximización del EI exacto en logaritmos**
   - **Entra:** el modelo sustituto $(\mu(\mathbf{x}), s(\mathbf{x}))$, el evaluador exacto $a(\mathbf{x}) = \ln t_{SC}(\mathbf{x})$ y el logaritmo del mejor valor actual $b = \ln F_{\text{mejor}}$ (o su cota superior si hay ruido).
   - **Se define / calcula:** genera candidatas sin rejilla fija (evitando puntos repetidos), **poda** al instante toda candidata con $a(\mathbf{x}) \ge b$ (donde $t_{SC}$ ya iguala o supera al mejor conocido, por lo que $EI = 0$), evalúa la mejora esperada exacta en logaritmos $EI(\mathbf{x}) = \mathbf{1}_{a < b}\,[J(b) - J(a)]$ con evaluación numéricamente estable en colas e intervalos pequeños (siendo $J(c) = (c - \mu)\Phi((c-\mu)/s) + s\phi((c-\mu)/s)$, donde $\Phi$ y $\phi$ son la distribución y densidad normal estándar) y refina localmente la mejor candidata.
   - **Sale:** la candidata óptima $\mathbf{x}_{\text{next}}$ y el valor máximo encontrado $EI_{\max}$ hacia `BC4`.
   - **Qué ocurre en detalle:** el $EI$ clásico en escala lineal tenía que adivinar la incertidumbre del máximo de dos GP; aquí, al ser $a = \ln t_{SC}$ conocida sin incertidumbre, la integral exacta tiene forma cerrada y se evalúa sin pérdida de cifras significativas.
   - **Paso a paso interno:**
     1. Descarta cualquier candidata con $a(\mathbf{x}) \ge b$ (poda exacta y gratuita).
     2. Calcula $EI(\mathbf{x})$ con las fórmulas estables para cola alta e intervalo diminuto (usando la varianza pura del proceso).
     3. Refina el máximo de $EI(\mathbf{x})$ y guarda tanto $\mathbf{x}_{\text{next}}$ como el valor máximo $EI_{\max}$ hallado en la búsqueda.

4. **`BC4` Decisión de criterio de parada (EI / tolerancia / presupuesto)**
   - **Entra:** $\mathbf{x}_{\text{next}}$, $EI_{\max}$, el umbral logarítmico de $EI$, $\mathrm{tol}_l$ y el presupuesto restante (`budget_left`).
   - **Se define / calcula:** comprueba si se cumple alguno de los criterios de parada (cierra el issue #9): (a) $EI_{\max}$ por debajo del umbral durante varias iteraciones seguidas, (b) resolución en longitud alcanzada o candidatas agotadas, o (c) presupuesto agotado.
   - **Sale:** si no se cumple ninguna parada, pasa a `BC5` para evaluar $\mathbf{x}_{\text{next}}$; si se cumple, sale hacia `BC6`.
   - **Qué ocurre en detalle:** mirar el máximo $EI_{\max}$ de la búsqueda de adquisición (y no un valor arbitrario de una rejilla pobre) asegura que el algoritmo sólo para cuando el modelo realmente no espera mejoras significativas en ninguna zona admisible.
   - **Paso a paso interno:**
     1. Evalúa las tres condiciones de parada (rachas de $EI_{\max}$ bajo umbral, resolución/candidatas agotadas, presupuesto).
     2. Redirige a `BC5` (seguir) o a `BC6` (parar).

5. **`BC5` Evaluación de $\mathbf{x}_{\text{next}}$ y actualización del conjunto de datos**
   - **Entra:** la candidata seleccionada $\mathbf{x}_{\text{next}}$ y el envoltorio `problem.evaluate`.
   - **Se define / calcula:** llama a `problem.evaluate(x_next)` (caché/Abaqus/traza); si el resultado es finito, lo añade al conjunto de entrenamiento del GP; si es infinito, lo registra en la traza sin contaminar el ajuste.
   - **Sale:** el conjunto de entrenamiento actualizado de vuelta a `BC2` para reajustar el GP.
   - **Qué ocurre en detalle:** mantiene la trazabilidad completa de toda evaluación fallida o comprimida mientras protege la matriz de covarianzas de `BC2`.
   - **Paso a paso interno:**
     1. Ejecuta `ev = problem.evaluate(x_next)`.
     2. Si `ev` es finito, añade `(x_next, ln(RE))` al conjunto de entrenamiento; si no, lo omite del ajuste y retorna a `BC2`.

6. **`BC6` Selección del ganador y salida de `'bayesian_composite'`**
   - **Entra:** el historial completo de evaluaciones y el motivo de parada.
   - **Se define / calcula:** selecciona el mejor punto finito realmente evaluado con la regla común y empaqueta `OptimizationResult` (recordando que la parada por $EI$ es un criterio del modelo sustituto y no una cota garantizada del error como en `'crossing'`).
   - **Sale:** `OptimizationResult` hacia `O6` (en `minimize_cc`).
   - **Qué ocurre en detalle:** además de mejorar drásticamente la bayesiana 1D, esta misma estructura `BC1`–`BC6` es la base directa para optimizar **3 o más parámetros** en la Fase 2 y para proponer lotes de candidatas en paralelo.
   - **Paso a paso interno:**
     1. Si no hubo ningún punto finito, devuelve `x = None`, `factor = None`, `stop_reason = 'no_finite_candidate'`.
     2. En caso contrario, construye `OptimizationResult` con el ganador, `stop_reason` y contadores.

#### Diagrama (Subárbol `'bayesian_composite'`)

```mermaid
flowchart TD
    BC1["BC1. Perfil t_SC, DE y diseño inicial"]:::prep
    BC2["BC2. Ajuste GP de ln(RE) con Cholesky"]:::work
    BC3["BC3. Poda tensional y EI exacto en log"]:::work
    BC4{"BC4. ¿Criterio de parada<br/>(EI / tol / presupuesto)?"}:::decision
    BC5["BC5. Evaluar x_next y actualizar datos"]:::work
    BC6["BC6. Selección del ganador y salida"]:::out

    BC1 -->|"datos iniciales"| BC2
    BC1 -->|"sin perfil t_SC"| BC6
    BC2 --> BC3
    BC3 --> BC4
    BC4 -->|"no · seguir"| BC5
    BC5 --> BC2
    BC4 -->|"sí · parar"| BC6

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

### 8.2 Decisiones técnicas de `'bayesian_composite'`

| Cambio | Detalle | Fuente |
|---|---|---|
| Modelar sólo la parte cara | Un proceso gaussiano para $\ln RE$ frente a $\ln l$. Como $\ln t_{EC}=\tfrac12\ln DE-\tfrac12\ln RE$, si el proceso predice $\ln RE$ con media $m_R$ y desviación $s_R$, la predicción de $\ln t_{EC}$ es gaussiana con $\mu=(\ln DE-m_R)/2$ y $s=s_R/2$. $t_{SC}$ se evalúa, no se modela | [Astudillo y Frazier (2019)](10-referencias.md#astudillo2019) |
| Qué necesita | Un evaluador barato de $t_{SC}$ en cualquier candidata, y $DE$ de la candidata antes de lanzar su análisis. Con tenacidad constante, $DE$ sólo depende de la geometría y se conoce. Si no se conoce, se modela directamente $\ln t_{EC}$. Sin evaluador barato de $t_{SC}$ la estrategia no se aplica | El contrato de tres factores no da ninguna de las dos cosas: llegan con el perfil de tensiones y con `details` ([02](02-arquitectura-y-configuracion.md)) |
| Mejora esperada exacta, en logaritmos | Con $a=\ln t_{SC}(x)$ conocida, $b$ el logaritmo del mejor valor y $\ln t_{EC}\sim N(\mu,s^2)$: $EI=\mathbf{1}_{a\lt b}\,[J(b)-J(a)]$, con $J(c)=(c-\mu)\Phi\!\left(\frac{c-\mu}{s}\right)+s\,\phi\!\left(\frac{c-\mu}{s}\right)$. Es la mejora esperada de $\ln t_{CC}$: mide la mejora relativa de la carga a primer orden, no la de $t_{CC}$ en escala lineal. Es exacta para el modelo en logaritmos. Sale de $\mathbb{E}[(b-\max(a,Y))_+]=\mathbf{1}_{a\lt b}\int_a^b\Pr(Y\lt u)\,du$ con $Y=\ln t_{EC}$. Si $s=0$, $EI=\mathbf{1}_{a\lt b}\,\max\{b-\max(a,\mu),\,0\}$ | Deducción en [R3](anexos/investigacion/R3-optim-metodos-generales.md) |
| Evaluación numérica | La resta $J(b)-J(a)$ pierde todas sus cifras cuando las dos primitivas son casi iguales: con la media muy por debajo de $a$ da cero donde la mejora vale $b-a$, y con un intervalo diminuto da cero donde es positiva. La integral de $\Phi$ se evalúa de forma estable: en la cola alta, $b-a$ menos la integral de la cola complementaria; en un intervalo diminuto, un desarrollo local. La parada no se decide con una resta de primitivas casi iguales | Un revisor de la segunda ronda comparó la fórmula con una cuadratura independiente: coincide en 1 500 casos ordinarios y falla en esos dos ([Anexo C](anexos/C-revisiones-8-diciembre.md)) |
| Poda | Si $\ln t_{SC}(x)\ge b$, es decir, si $t_{SC}(x)$ ya iguala o supera el mejor valor, el candidato no puede mejorar y no se evalúa | Apartado 3 |
| Normalización y ajuste del núcleo | Entradas en $[0,1]$, salidas estandarizadas, escala por máxima verosimilitud en una rejilla | [Rasmussen y Williams (2006)](10-referencias.md#rasmussen2006) |
| Álgebra estable | Factorización de Cholesky con regularización explícita | [Rasmussen y Williams (2006)](10-referencias.md#rasmussen2006) |
| Candidatos | Sin rejilla fija y sin repetir puntos | — |
| Reproducibilidad | `RANDOM_SEED` | — |
| Criterio de parada | Mejora esperada bajo un umbral durante varias iteraciones seguidas, resolución alcanzada o presupuesto. Cierra el issue #9. Se mira el máximo de la mejora esperada que encuentra la búsqueda de la adquisición, no la del candidato que se acabó eligiendo. El umbral va en unidades logarítmicas, las de la mejora | [Jones y coautores (1998)](10-referencias.md#jones1998) |
| Búsqueda de la adquisición | Se fija cómo se generan los candidatos y cómo se refina el mejor. Se usa la varianza del proceso, sin el término de regularización | Con una búsqueda pobre, la mejora esperada del candidato elegido es pequeña aunque quede otra zona prometedora, y la parada se cumple sin haber buscado |
| Valores no finitos | Se registran y no entran en el ajuste | Apartado 2.2 |

La parada por mejora esperada es una decisión del modelo, no una cota del error: no sustituye a las cotas del apartado 7.2. Si las evaluaciones llevan ruido, la poda usa una cota superior del mejor valor, no el valor observado, que puede estar sesgado a la baja. Hay tres casos límite que la implementación debe tratar de forma explícita: datos constantes, ningún dato finito y candidatos agotados.

Si se quisiera la incertidumbre del máximo de dos procesos, los momentos exactos son los de [Clark (1961)](10-referencias.md#clark1961). Con $t_{SC}$ conocida ya no hacen falta.

Esta estrategia es además la base natural para **paralelizar**, que el artículo de referencia cita como desarrollo futuro: proponer varios candidatos por iteración y lanzarlos a la vez.

## 9. Varios parámetros

Se desarrolla en la [Fase 2](04-fase2-generalizacion.md). Aquí sólo se fija el criterio de elección.

#### Paso a paso bloque a bloque (Selección multiparámetro · bloques `MP1` a `MP7`)

1. **`MP1` Inspección de dimensión y validación de `bounds`**
   - **Entra:** `bounds` (tupla `(lo, hi)` en 1D, o lista `[(lo1, hi1), (lo2, hi2), ...]` en varias variables), `config.OPTIMIZER` y `config.OPTIMIZER_FALLBACK`.
   - **Se define / calcula:** determina el número de variables libres $d$ (p. ej. $d = 1$: sólo longitud $l$; $d = 2$: ángulo $\theta$ + longitud $l$, o posición de inicio $s$ + longitud $l$; $d \ge 3$: inicio + ángulo + longitud o varias grietas) y rechaza de inmediato `'bayesian'` si se pidió en un problema multivariable no anidado.
   - **Sale:** la ruta seleccionada hacia `MP2` ($d = 1$), `MP3` ($d = 2$) o `MP4` ($d \ge 3$).
   - **Qué ocurre en detalle:** `minimize_cc` detecta la dimensión automáticamente por la forma de `bounds`, manteniendo la misma interfaz única tanto en Fase 1 como en Fase 2.

2. **`MP2` Ruta 1 variable (`d = 1`: longitud $l$) → `'crossing'`**
   - **Entra:** intervalo de longitudes $[l_{\min}, l_{\max}]$ y el perfil de tensiones único $t_{SC}(l)$.
   - **Se define / calcula:** ejecuta `'crossing'` (árbol `C1`–`C7`, sección 7).
   - **Sale:** el resultado de `'crossing'` hacia `MP5` para comprobar si pidió respaldo.
   - **Qué ocurre en detalle:** aprovecha la estructura 1D exacta (poda por $t_{SC}$, Brent sobre el cruce $h$ y brechas) con el menor coste posible de análisis en Abaqus.

3. **`MP3` Ruta 2 variables (`d = 2`: ángulo/posición + longitud) → `'nested'`**
   - **Entra:** el parámetro exterior ($\theta$ o posición $s$), el rango de longitudes dado por `CrackFamily` ([02, Subesquema 2D](02-arquitectura-y-configuracion.md)) y el presupuesto global único `MAX_EVALUATIONS`.
   - **Se define / calcula:** un **bucle exterior** recorre el ángulo o la posición aplicando primero el filtro barato de $t_{SC}$ (descarta orientaciones donde ni siquiera el mínimo de $t_{SC}$ puede mejorar al mejor valor actual) y el arranque en caliente; para cada valor exterior prometedor, un **bucle interior 1D** optimiza la longitud con `'crossing'` (y respaldo `'bayesian'` interior sólo si su cuota fija cabe en el presupuesto restante).
   - **Sale:** el mejor par $(\theta^*, l^*)$ o $(s^*, l^*)$ encontrado (con aviso si el bucle exterior se detuvo sin converger) hacia `MP7`.
   - **Qué ocurre en detalle:** coincide con la doble minimización física clásica de la literatura del criterio acoplado y comparte una única caché identificada por todos los parámetros físicos `(referencia, familia, ángulo/posición, longitud)`.

4. **`MP4` Ruta 3 o más variables (`d ≥ 3`, ampliación futura) → `'bayesian_composite'` + refinamiento local**
   - **Entra:** el espacio de diseño de dimensión $d \ge 3$, el filtro gratuito $t_{SC}(\mathbf{x})$ y el presupuesto global `MAX_EVALUATIONS`.
   - **Se define / calcula:** *(ampliación futura, fuera del núcleo de 2 estrategias de Fase 1)* ejecutaría `'bayesian_composite'` (Subárbol `BC1`–`BC6`, sección 8) para explorar globalmente el espacio de parámetros podando con $t_{SC}$ y, opcionalmente, aplicar un refinamiento local.
   - **Sale:** el mejor vector de parámetros $\mathbf{x}^*$ evaluado (con aviso si se agotó el presupuesto) hacia `MP7`.
   - **Qué ocurre en detalle:** cuando hay 3 o más variables, anidar búsquedas escalares se vuelve demasiado caro; modelar $\ln RE(\mathbf{x})$ con un GP compuesto y podar con $t_{SC}(\mathbf{x})$ mantiene el número de análisis acotado.

5. **`MP5` Decisión de respaldo en 1D (`OPTIMIZER_FALLBACK`)**
   - **Entra:** el resultado de `MP2` (`'crossing'` en 1D).
   - **Se define / calcula:** comprueba si `fallback_recommended == True` y existe un respaldo configurado distinto con presupuesto disponible.
   - **Sale:** si procede, pasa a `MP6`; si no, pasa directamente a `MP7`.
   - **Qué ocurre en detalle:** sólo aplica a `MP2` (en `MP3` el respaldo `'bayesian'` vive dentro del bucle interior 1D y en `MP4` no hay respaldo heredado).

6. **`MP6` Ejecución del respaldo 1D (`'bayesian'`)**
   - **Entra:** el envoltorio con caché acumulada y la configuración del respaldo (`OPTIMIZER_FALLBACK`).
   - **Se define / calcula:** lanza una única vez la estrategia de respaldo 1D reutilizando la caché existente y fusiona sus evaluaciones con las de `MP2` bajo la regla común de selección.
   - **Sale:** el mejor resultado conjunto (con `fallback_used = True` y el motivo) hacia `MP7`.
   - **Qué ocurre en detalle:** las brechas del resultado conservan siempre la autoría de la estrategia que las calculó y nunca certifican un punto hallado por la otra.

7. **`MP7` Resultado unificado (`OptimizationResult`)**
   - **Entra:** el resultado final de `MP3`, `MP4`, `MP5` o `MP6`.
   - **Se define / calcula:** empaqueta el vector óptimo `x` (escalar en 1D o tupla en varios parámetros), `factor`, `factor_upper`, contadores globales y trazabilidad completa en `ffm-trace.json`.
   - **Sale:** `OptimizationResult` hacia el script del ejemplo y `modVisualization.py`.
   - **Qué ocurre en detalle:** las fases 1 y 2 comparten exactamente el mismo contrato de salida, sin distinguir casos especiales fuera del optimizador.

#### Diagrama (Selección multiparámetro)

```mermaid
flowchart TD
    MP1{"MP1. Dimensión de bounds<br/>(¿cuántos parámetros?)"}:::decision
    MP2["MP2. 1 parámetro (longitud)<br/>'crossing' (§7)"]:::work
    MP3["MP3. 2 parámetros (θ/pos + L)<br/>'nested' (exterior + 'crossing' interior)"]:::work
    MP4["MP4. 3 o más parámetros (futuro)<br/>'bayesian_composite' (§8) + local"]:::opt
    MP5{"MP5. ¿Pide respaldo 1D?"}:::decision
    MP6["MP6. Ejecutar respaldo 1D<br/>('bayesian')"]:::opt
    MP7["MP7. Resultado (OptimizationResult)"]:::out

    MP1 -->|"1: longitud"| MP2
    MP1 -->|"2: ángulo/pos + L"| MP3
    MP1 -->|"3 o más"| MP4
    MP2 --> MP5
    MP5 -->|"sí"| MP6
    MP6 --> MP7
    MP5 -->|"no"| MP7
    MP3 --> MP7
    MP4 --> MP7

    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef opt fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

**El respaldo con varios parámetros.** `bayesian_optimization` sólo admite una variable: sortea y recorre un intervalo. Por eso:

| Problema | Respaldo |
|---|---|
| Una variable | `'bayesian'`, el optimizador actual |
| Anidada | `'bayesian'` en el bucle interior, que es de una variable (lanzada sólo si su cuota fija cabe en el presupuesto global restante de `'nested'`). El bucle exterior no tiene respaldo propio: si falla, devuelve el mejor punto evaluado con aviso |
| Tres o más parámetros | Ninguno heredado. `'bayesian_composite'` es ya la opción global; si falla, devuelve el mejor punto evaluado con aviso |

`minimize_cc` conoce el número de variables por los límites que recibe. Si la configuración pide `'bayesian'`, como estrategia o como respaldo, en un problema de varias variables que no sea anidado, da un error que lo explica antes de lanzar ningún análisis.

Dos ideas hacen asumible el coste con varios parámetros:

- **Filtro barato.** Para cualquier candidata, $t_{CC}\ge t_{SC}$, y $t_{SC}$ no cuesta nada. Las candidatas cuyo $t_{SC}$ ya supera el mejor valor encontrado se descartan sin análisis.
- **Arranque en caliente.** La longitud óptima de un ángulo es una buena estimación para el ángulo vecino. Sirve para proponer puntos, no para reutilizar resultados: la misma longitud en otro ángulo es otra grieta.

Con varios parámetros, tres cosas dejan de pertenecer a «una longitud» y pasan a pertenecer al problema físico. La clave de la caché identifica el estado de referencia, la familia de grietas y todos sus parámetros. El intervalo de longitudes y su tolerancia pueden depender del ángulo y de la posición, y los da la familia. Y el presupuesto es uno solo: cada búsqueda interior consume del mismo contador. El detalle está en [02](02-arquitectura-y-configuracion.md) y en la [Fase 2](04-fase2-generalizacion.md).

## 10. Plan paso a paso

Para evitar cruces de flechas y distinguir rápidamente qué depende de Abaqus y qué se desarrolla *offline*, el plan de 11 tareas (`F1-T1` a `F1-T11`) se organiza en **4 etapas claras (`E1` a `E4`)**, seguido de su **subárbol de dependencias internas**.

#### Paso a paso por etapas (`E1` a `E4`)

1. **`E1` Medición real de la función objetivo en Abaqus (`F1-T1`)**
   - **Entra:** el modelo de referencia del Ejemplo 2 (`OpenHoleLongDEF-fmesh-00.inp`) y la licencia de Abaqus (se adelanta durante la campaña de F0-T6 porque no requiere tocar `src/`).
   - **Se define / calcula:** ejecuta un barrido global (~40 longitudes) y un barrido fino (~20 longitudes) con un script local en `samples/sample3_OpenHoleCriterionCurves/`, midiendo $RE$ con signo, $DE$, `ALLSE`/`ALLAE`, el escalonado real de $t_{EC}(l)$ y el ruido frente a la longitud.
   - **Sale:** la traza real del barrido, la referencia del menor $t_{CC}$ observado y el valor medido de `CROSSING_NOISE_MARGIN` hacia `E3` (`F1-T7` y `F1-T8`) y `E4` (`F1-T10`).
   - **Qué ocurre en detalle:** aporta datos reales de Abaqus antes de fijar tolerancias o decidir si el gradiente es viable; mientras corre en Abaqus, se puede programar en paralelo la etapa `E2`.

2. **`E2` Infraestructura base y perfil de tensiones (`F1-T2`, `F1-T3`, `F1-T4`)**
   - **Entra:** los contratos de arquitectura de [02](02-arquitectura-y-configuracion.md) y la confirmación de Israel para los argumentos opcionales y la regla de energía con signo en `Compute_crit_factor_FFM`.
   - **Se define / calcula:** crea `src/modConfig.py` + `minimize_cc` + `'bayesian'` legado (`F1-T2`); añade caché, traza JSON, `on_best` y energía con signo (`F1-T3`); separa `ensure_uncracked_job` y construye la fuente única de `stress_profile` (`F1-T4`).
   - **Sale:** la infraestructura completa de ejecución, trazabilidad y perfil de tensiones lista para conectar cualquier estrategia nueva en `E3`.
   - **Qué ocurre en detalle:** deja funcionando todo el envoltorio con la estrategia actual `'bayesian'` sin alterar ningún resultado existente antes de introducir algoritmos nuevos.

3. **`E3` Estrategia `'crossing'`, respaldo `'bayesian'`, banco *offline* y estudio de gradiente (`F1-T5` a `F1-T8`)**
   - **Entra:** la infraestructura de `E2` y la traza real medida en `E1`.
   - **Se define / calcula:** implementa la estrategia determinista `'crossing'` con modos monótono y no monótono (`F1-T5`) y el respaldo automático hacia `'bayesian'` (`F1-T6`); compara `'crossing'` frente a `'bayesian'` sin gastar licencia en el banco *offline* sobre la traza de F1-T1 (`F1-T7`); y realiza el estudio de viabilidad del gradiente y `ENRRTXFEM` (`F1-T8`, Objetivo). *(`F1-T9` `'bayesian_composite'` queda como ampliación futura.)*
   - **Sale:** las dos estrategias (`'crossing'` y `'bayesian'`) verificadas *offline*, la decisión sobre el margen de ruido y el veredicto sobre el gradiente hacia `E4`.
   - **Qué ocurre en detalle:** concentra el desarrollo algorítmico y casi todas las pruebas sin necesidad de Abaqus (salvo la prueba puntual de `ENRRTXFEM` en `F1-T8`).

4. **`E4` Validación en Abaqus, decisión D1 y documentación (`F1-T10`, `F1-T11`)**
   - **Entra:** las estrategias verificadas en `E3`, la referencia recompuesta de `E1` y el caso real del Ejemplo 2.
   - **Se define / calcula:** valida cada estrategia en Abaqus en igualdad de condiciones y propone a Israel el cambio de valor por defecto de `OPTIMIZER` (decisión D1, `F1-T10`); después actualiza la wiki en español e inglés, READMEs, `AGENTS.md` y el grafo `graphify` (`F1-T11`).
   - **Sale:** la Fase 1 cerrada y validada (Hito H3), dejando `minimize_cc` listo para reutilizarse en las Fases 2, 3 y 4.
   - **Qué ocurre en detalle:** garantiza que `example2.py` y el optimizador por defecto sólo cambian cuando las pruebas reales en Abaqus cumplen todos los criterios del apartado 11.

#### Árbol principal por etapas (Fase 1)

```mermaid
flowchart TD
    E1["E1. Medición real en Abaqus<br/>(F1-T1 · puede ir en paralelo con E2)"]:::abaqus
    E2["E2. Infraestructura y perfil t_SC<br/>(F1-T2 → F1-T3 / F1-T4)"]:::code
    E3["E3. 'crossing', respaldo, banco y gradiente<br/>(F1-T5 → F1-T6 · F1-T7 · F1-T8; F1-T9 futuro)"]:::algo
    E4["E4. Validación en Abaqus, decisión D1 y docs<br/>(F1-T10 → F1-T11)"]:::val

    E1 --> E3
    E2 --> E3
    E3 --> E4

    classDef abaqus fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef code fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef algo fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef val fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

#### Subárbol de dependencias internas (`F1-T1` a `F1-T11`)

```mermaid
flowchart TD
    subgraph S1["Etapa E1 · Medición real"]
        T1["F1-T1 Medir t_EC(l) en Abaqus"]:::abaqus
    end

    subgraph S2["Etapa E2 · Infraestructura"]
        T2["F1-T2 modConfig y minimize_cc"]:::code
        T3["F1-T3 Caché, traza y signo RE"]:::code
        T4["F1-T4 ensure_uncracked_job y perfil t_SC"]:::code
        T2 --> T3
        T2 --> T4
    end

    subgraph S3["Etapa E3 · Estrategias y banco offline"]
        T5["F1-T5 'crossing' (monótono + no monótono)"]:::algo
        T6["F1-T6 Respaldo automático ('bayesian')"]:::algo
        T7["F1-T7 Banco de pruebas offline"]:::algo
        T8["F1-T8 Estudio de gradiente (Obj.)"]:::opt
        T9["F1-T9 'bayesian_composite' (Futuro)"]:::opt
        T5 --> T6
        T5 --> T7
        T7 --> T8
        T6 --> T9
        T7 --> T9
    end

    subgraph S4["Etapa E4 · Validación y cierre"]
        T10["F1-T10 Validación en Abaqus y D1"]:::val
        T11["F1-T11 Documentación y wiki"]:::val
        T10 --> T11
    end

    T1 --> T7
    T1 --> T8
    T3 --> T5
    T4 --> T5
    T6 --> T10
    T7 --> T10
    T9 -.->|"si se ha hecho"| T10

    classDef abaqus fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef code fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef algo fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef opt fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
    classDef val fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

Cada tarea indica si necesita Abaqus, que siempre lanza Manuel, y si requiere confirmación previa según el [mapa de impacto](02-arquitectura-y-configuracion.md).

### F1-T1. Medir la función objetivo en Abaqus

| | |
|---|---|
| **Para qué** | Saber cómo es realmente $t_{EC}(l)$: si es suave, escalonada o ruidosa, y dónde está el cruce. De esto dependen las tolerancias, el margen de ruido y el estudio del gradiente |
| **Pasos** | 0. Fijar qué se guarda de cada longitud, con las claves del esquema de traza de [02](02-arquitectura-y-configuracion.md#caché-y-traza): los tres factores, la energía liberada **con su signo**, la energía disipada y la longitud que mide `evaluate_DE`, `ALLSE` y `ALLAE` de los dos análisis y el tiempo de cálculo; en un archivo aparte, el perfil de tensiones con sus abscisas. $RE$ no se deduce de $t_{EC}$: eso daría por buenos el signo de la energía y la longitud pagada, que es parte de lo que se quiere comprobar. 1. Nuevo ejemplo `samples/sample3_OpenHoleCriterionCurves/`, con su propio guion. `Compute_crit_factor_FFM` sólo devuelve los tres factores, cierra las bases, sustituye el ODB con grieta en la evaluación siguiente y no pide `PSILSM`, `STATUSXFEM` ni la apertura de la grieta. Por eso el guion no la llama: repite su secuencia con las mismas funciones auxiliares de `FFMcracking` y en el mismo orden, guarda lo que ella descarta y lee él mismo las abscisas del camino y `ALLSE`/`ALLAE`. La secuencia es: importar el modelo, análisis sin grieta, tensiones en el camino, nodos de contorno, grieta, análisis con grieta, desplazamientos y fuerzas, `evaluate_RE` y `evaluate_DE`. No cambia `src/`. Como control, en dos longitudes sus tres factores deben coincidir cifra a cifra con los que devuelve `Compute_crit_factor_FFM`. 2. Barrido global: unas 40 longitudes entre 0.1 y 5.0. 3. Barrido fino: unas 20 longitudes dentro de un tramo del tamaño de dos o tres elementos, cerca de $L=2$. Ahí la línea de la grieta corta los elementos con cuerdas de 0.01 a 0.07 ([Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.8): el paso del barrido debe quedar por debajo. 4. En un subconjunto del barrido fino, con varias puntas dentro de un mismo elemento y a los dos lados de su borde, el guion añade a la petición de salida del modelo con grieta `PSILSM`, `STATUSXFEM` y la apertura de la grieta, `CRKDISP`. Que Abaqus admita esta última en el modelo está por comprobar; el código pide hoy `CDISP`, que es una salida de contacto. Antes de interpolar se enmascaran los nodos sin dato. En los ODB leídos aparecen con $-3.4\cdot10^{38}$; ese valor no está documentado, así que se descarta cualquier dato fuera de rango y no ese número en concreto. La longitud que el modelo representa se decide con medidas mecánicas, $RE$ y apertura, no con el indicador de estado. Si la punta queda dentro de un elemento, la longitud se da como intervalo. 5. Comprobación cruzada de $RE$ con la diferencia de `ALLSE` entre los dos análisis, mirando además cuánto cambia la energía artificial `ALLAE` ([07](07-validacion-y-pruebas.md), apartado 7.1). En $L=3.5$ ya se conoce la parte de `ALLSE`: 0.1305. 6. Decidir cuál de los dos modelos de escalonado, escalera o diente de sierra, describe los resultados. Caben también dos respuestas más: ninguno de los dos, o datos insuficientes. 7. Medir cuánto se separa $\ln t_{EC}$ de una curva suave a lo largo de todo el barrido, no sólo junto al cruce: de ahí sale si el margen de ruido puede ser un número o tiene que crecer hacia las grietas cortas. 8. Comprobar si la energía liberada medida crece con la longitud en todo el barrido: es la hipótesis de la cota por celdas |
| **Entregable** | Traza del barrido, figura de las curvas y una nota con: amplitud del ruido y cómo cambia con la longitud, resolución efectiva, el valor propuesto para `CROSSING_NOISE_MARGIN`, los campos que se pidieron y tres resultados separados: el cruce, el menor $t_{CC}$ observado en todo el barrido y el tramo que cubre la brecha de `'crossing'` |
| **Aceptación** | El control de las dos longitudes coincide. La nota responde a siete preguntas: ¿hay escalonado y de qué tamaño?, ¿es una escalera, un diente de sierra, ninguno de los dos o no se puede decir?, ¿cómo cambia el error con la longitud?, ¿coincide $RE$ con la diferencia de energías, y cuánto cambia `ALLAE`?, ¿dónde está el cruce con un margen de un elemento?, ¿es el cruce el menor valor del barrido?, ¿decrece $RE$ en algún tramo? |
| **Abaqus** | Sí. Unos 60 análisis con grieta, más los dos del control. Se adelanta a la campaña de cálculo de F0-T6, mientras dura la licencia: no necesita cambios en `src/` ([02b](02b-fase0-correcciones.md#33-por-qué-f1-t1-puede-adelantarse)) |
| **Confirmación** | No. Es un ejemplo nuevo |

> **Qué referencia deja F1-T1.** La referencia para juzgar a los optimizadores es el **menor $t_{CC}$ observado en todo el barrido**, no el cruce. Pueden coincidir si el barrido mide el cruce y ningún otro punto evaluado lo mejora. Un valle a la izquierda puede dar un factor menor. Un ejemplo: si $t_{SC}(l)=l$, las ramas se cruzan en $(2, 2)$ y $t_{EC}(1.5)=1.6$, la candidata de longitud 1.5 da 1.6 y mejora al cruce. Además, el menor valor de un barrido es sólo una cota superior del mínimo continuo: entre dos puntos puede haber algo menor. Y el barrido se hace con el muestreo actual de $t_{SC}$, mientras que F1-T10 usa el perfil común de F1-T4: antes de comparar, F1-T10 recompone las ramas y la referencia con ese perfil, a partir de las tensiones guardadas. Si no, se comparan dos funciones distintas.

### F1-T2. Módulo de configuración y despachador

| | |
|---|---|
| **Para qué** | Tener la bandera y el punto de entrada único sin cambiar ningún resultado |
| **Pasos** | 1. `src/modConfig.py` con las banderas de la Fase 1 (incluida `PLOT_CRITERIA_CURVES=False` para activar la gráfica de ambos criterios frente a $L$) y `FFMConfig`. 2. `minimize_cc` y el registro de estrategias en `modOptimization.py`. Sin `config`, `minimize_cc` construye `FFMConfig()`. 3. Estrategia `'bayesian'` que llama a `bayesian_optimization` sin modificarla, con `BAYESIAN_INITIAL_POINTS` y `BAYESIAN_ITERATIONS`; `MAX_EVALUATIONS` es el presupuesto de las estrategias nuevas. Si hay semilla, guarda el estado del generador aleatorio global y lo restaura al terminar; sin semilla no lo toca, que es el comportamiento de hoy. 4. `OptimizationResult` con los campos de [02](02-arquitectura-y-configuracion.md), Subesquema 2C («Resultado de una búsqueda»), y con `lengths()` y `factors()` |
| **Entregable** | Módulo nuevo, funciones nuevas y pruebas de validación de banderas |
| **Aceptación** | Una bandera desconocida o con un valor no válido da error antes de evaluar. Con `'bayesian'` y la misma semilla, `minimize_cc` pide las mismas longitudes y en el mismo orden que una llamada directa a `bayesian_optimization`, siempre que no se le dé un perfil de tensiones que recorte el intervalo |
| **Abaqus** | No |
| **Confirmación** | No. No cambia nada existente |

### F1-T3. Caché, traza y energía con signo

| | |
|---|---|
| **Para qué** | No repetir análisis, poder reproducir cualquier ejecución sin Abaqus y que una energía liberada no positiva no pase por un factor válido |
| **Pasos** | 1. Envoltorio del objetivo con caché por parámetros (`EVALUATION_CACHE`) y tres contadores: peticiones, aciertos de caché y análisis lanzados, incluidos los fallidos. El análisis se lanza con los parámetros pedidos; la clave redondeada sólo localiza registros. 2. Escritura de la traza en JSON estricto, en la ruta que reciba `minimize_cc` en `trace_path` (`EVALUATION_TRACE`), con el esquema y la forma de escribir de [02](02-arquitectura-y-configuracion.md#caché-y-traza). Es el mismo esquema que usa F1-T1. 3. Objetivo de repetición que lee una traza. 4. Argumento opcional `details` en `Compute_crit_factor_FFM` para exponer $RE$ con su signo, $DE$ y la longitud medida. En el mismo cambio, la regla del signo de [02](02-arquitectura-y-configuracion.md), Subesquema 2E («Contratos del núcleo y confirmación previa»): se quita el valor absoluto de $DE/RE$; una energía liberada que no se distingue de cero da un factor infinito con aviso, y una claramente negativa lanza una subclase dedicada (`NegativeEnergyError`, opcionalmente con `details` parciales) para que el envoltorio registre `"negative_energy"` y la distinga de un fallo del solver. La evaluación nueva devuelve factores y detalles; un adaptador conserva la lista de tres factores para la bayesiana actual. 5. El envoltorio lleva la cuenta de la mejor evaluación con la regla de [02](02-arquitectura-y-configuracion.md#visualización) y avisa al ejemplo cuando una pasa a serlo. En `modVisualization.py`: un método que guarda el ODB sin comparar, `save_if_best` deja de aceptar factores no finitos, `show` admite que se le diga cuál es el punto devuelto (`best`) y, si se configura `PLOT_CRITERIA_CURVES=True` en el ejemplo o en `FFMConfig`, dibuja también la gráfica nativa de Abaqus con **ambos factores $t_{SC}(L)$ y $t_{EC}(L)$ junto con $t_{CC}(L)$ frente a $L$** (`criteria-vs-length.png`, usando el perfil continuo de `stress_profile` si existe y los valores de cada evaluación sin análisis extra) |
| **Entregable** | Envoltorio, formato de traza documentado, cambios en `Compute_crit_factor_FFM` y en `modVisualization.py`, y pruebas |
| **Aceptación** | Una longitud repetida no lanza un segundo análisis. Una optimización repetida desde su traza da el mismo resultado. La traza se lee con un analizador de JSON estricto, también si la búsqueda acabó con un error de evaluación. El resultado, la traza y el ODB guardado señalan a la misma candidata, también con empates. En Abaqus, con el ejemplo 1: los tres factores no cambian y `details` trae $RE$ con su signo, $DE$ y la longitud medida |
| **Abaqus** | Sí, un análisis del ejemplo 1, para el argumento `details`. El resto no |
| **Confirmación** | **Sí**, para el argumento `details` y para la regla del signo: cambian la función central |

### F1-T4. Perfil de tensiones

| | |
|---|---|
| **Para qué** | Tener $t_{SC}(l)$ para cualquier longitud sin lanzar el análisis con grieta, y garantizar que no decrece |
| **Pasos** | 1. `ensure_uncracked_job`: función pública que resuelve el análisis sin grieta, o valida el que haya, sin lanzar ninguno con grieta. Hoy ese análisis sólo se crea dentro de `Compute_crit_factor_FFM`. 2. Función nueva que extrae $\sigma_{nn}$ a lo largo del camino hasta $l_{max}$ en una sola lectura, fijando el paso y el frame que lee: `XYDataFromPath` admite los dos como argumentos, además de la variable ([Anexo C](anexos/C-revisiones-8-diciembre.md)). Se conservan las abscisas realmente leídas y se aplica una tolerancia numérica en los extremos (`0` y $l_{max}$, p. ej. $\sim 10^{-5}\,l_{max}$) para absorber el redondeo en precisión simple de `TRUE_DISTANCE` (observado en `3.49999547` para $L=3.5$) sin aceptar longitudes que salgan realmente de la malla. Si el ODB sin grieta no trae el campo de tensiones, error claro: hoy lo trae porque el archivo de entrada del ejemplo pide la salida preseleccionada, no porque lo pida el código. 3. Factor tensional hasta una longitud dada: se interpola la tensión en esa longitud y después se actualiza el mínimo de los puntos anteriores. No se interpolan los mínimos acumulados: con tensiones 1, 3 y 0.5 en tres puntos, a mitad del segundo tramo el mínimo es 1 y esa interpolación daría 0.75. La entrada en compresión se localiza dentro del tramo, donde el perfil lineal pasa por cero, no en el último punto positivo. 4. El número de puntos del perfil se configura con `PATH_POINTS`. La resolución en longitud sale de una segunda lectura del mismo camino, definida sólo por sus dos extremos y con los cortes con las aristas de los elementos: las diferencias entre abscisas consecutivas son entonces las cuerdas de los elementos. El perfil guarda esas cuerdas y da como resolución la mayor entre los segmentos que se solapan con el intervalo de búsqueda ($s_{k+1}\gt l_{\min}$ y $s_k\lt l_{\max}$). 5. Argumentos opcionales `config` y `stress_profile` en `Compute_crit_factor_FFM`. Con `config`, las banderas que actúan dentro del núcleo; sin él, los valores de hoy. Con `stress_profile`, la función comprueba que la grieta candidata sale del origen del perfil y sigue su dirección, calcula su longitud sobre él, devuelve el $t_{SC}$ del perfil y no vuelve a muestrear; si la grieta no está sobre el perfil, error. 6. Con perfil, `minimize_cc` recorta el intervalo a la zona donde $t_{SC}$ es finito antes de llamar a `'bayesian'` |
| **Entregable** | Funciones nuevas y pruebas con perfiles sintéticos |
| **Aceptación** | En una carpeta limpia, el perfil se obtiene sin lanzar ningún análisis con grieta. Coincide con `evaluate_stress_criterion` en las longitudes del ejemplo, dentro de la tolerancia que fije la comparación de muestreos de [07](07-validacion-y-pruebas.md); propuesta de partida, un 0.1 % en $t_{SC}$. El factor resultante nunca decrece con la longitud. Un perfil que entra en compresión da infinito a partir de ese punto. Para una misma longitud, el $t_{SC}$ que usa la estrategia y el que devuelve la función objetivo son el mismo número. La resolución en longitud no cambia al cambiar `PATH_POINTS` |
| **Abaqus** | Sí, para la comparación con el ejemplo |
| **Confirmación** | **Sí** para separar el análisis sin grieta y para los argumentos `config` y `stress_profile`: tocan la función central. No para la función del perfil, que es nueva |

> **Por qué importa el mínimo acumulado.** Hoy el camino se muestrea de nuevo con 100 puntos para cada longitud. Los conjuntos de puntos no están anidados, así que el factor calculado puede bajar ligeramente al alargar la grieta. Con un único muestreo y el mínimo acumulado la monotonía queda garantizada, y con ella la poda exacta.

### F1-T5. Estrategia determinista `'crossing'`

| | |
|---|---|
| **Para qué** | La estrategia determinista principal válida para cualquier geometría y criterio (modos monótono y no monótono) |
| **Pasos** | 0. Versión sin `matplotlib` del modelo semianalítico, como función de prueba: la necesitan estas pruebas y el banco de F1-T7. 1. Rutinas escalares internas en `numpy` puro: bisección, Brent para raíces, sección áurea sobre una terna y Brent para mínimos. Los signos se comparan sin multiplicar valores y agotar las iteraciones es un error, no un resultado. 2. `'crossing'` según el apartado 7, cubriendo tanto el modo monótono ($t_{SC}$ no decrece: poda exacta, Brent sobre $h$, sonda y valles) como el modo no monótono ($t_{SC}$ decrece: barrido completo, filtro barato y refinamiento de valles con sección áurea/Brent). 3. Pruebas con funciones de referencia (incluidos perfiles tensionales no monótonos). El punto de partida son los casos de `anexos/prototipo_crossing.py` y las dos pruebas de esfuerzo de `anexos/prueba_crossing.py` ([Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.7): modelo semianalítico, valles, varios cruces, energía en escalera y en diente de sierra con y sin margen, valores infinitos, raíces exactas, entradas no válidas, recorte del intervalo, cambios de escala y presupuesto agotado en cada fase. Cada prueba comprueba el escenario, el motivo de parada, la fase, los análisis gastados, el dominio visitado y que cada brecha acota el error real en su tramo. El prototipo está escrito para Python 3: su lógica se rehace con la lista de compatibilidad de [02](02-arquitectura-y-configuracion.md), apartado 2, no se copia |
| **Entregable** | Estrategias registradas y batería de pruebas sin Abaqus |
| **Aceptación** | Ver el apartado 11 |
| **Abaqus** | No |
| **Confirmación** | No |

### F1-T6. Respaldo automático

| | |
|---|---|
| **Para qué** | Que un fallo de la estrategia nueva termine en un resultado útil y explicado |
| **Pasos** | 1. Lógica de `OPTIMIZER_FALLBACK` en `minimize_cc`: se ejecuta un solo respaldo, y sólo si el resultado de la primera estrategia lo pide. Presupuesto según [02](02-arquitectura-y-configuracion.md), Subesquema 2C («Reglas de respaldo y presupuesto»): `'bayesian'` usa el suyo; una estrategia nueva comparte `MAX_EVALUATIONS` y sólo se ejecuta si queda algo, y si no queda, el resultado parcial dice que el respaldo no se ejecutó. 2. Fusión de evaluaciones de ambas estrategias: el punto devuelto es el mejor de todas, con la regla común. 3. Mensaje con el motivo del respaldo. 4. El intervalo y las brechas del resultado son los de la estrategia que los calculó: si gana un punto de la primera después de ejecutar el respaldo, las brechas de una no pasan a certificar el resultado de la otra |
| **Entregable** | Flujo del [Subesquema 2C de 02](02-arquitectura-y-configuracion.md) y pruebas con una estrategia que falla a propósito |
| **Aceptación** | El resultado indica siempre qué estrategia dio el valor. Con el respaldo desactivado se devuelve el resultado parcial. Se prueban cuatro casos: un respaldo que mejora a la estrategia principal, uno que se ejecuta y no la mejora, un resultado no convergido que no pide respaldo y un respaldo que no se ejecuta por falta de presupuesto |
| **Abaqus** | No |
| **Confirmación** | No |

### F1-T7. Banco de pruebas sin Abaqus

| | |
|---|---|
| **Para qué** | Comparar estrategias con datos reales sin gastar análisis |
| **Pasos** | 1. Dos objetivos distintos sobre la traza de F1-T1, que no se mezclan. La **repetición exacta** devuelve los valores guardados y falla si se le pide una longitud que no está. El **banco interpolado** es otra función: interpola por separado la energía liberada, la disipada y la tensión, sólo en tramos sin fallos, y recompone el criterio con ellas; sus puntos no son análisis y alisan el ruido. 2. Tabla comparativa: peticiones, aciertos de caché y análisis lanzados, error en carga y en longitud, repetibilidad. Cada tabla dice con cuál de los dos objetivos se hizo. 3. El modelo semianalítico de F1-T5 como tercera función de prueba. 4. Con el ruido medido en F1-T1, decidir cómo trata `'crossing'` el margen: si para en el primer punto de signo incierto o estrecha hasta la banda de ruido, y si el margen es un número o depende de la longitud |
| **Entregable** | Tabla y figura para el TFM |
| **Aceptación** | La tabla incluye las estrategias disponibles en ese momento y al menos 20 semillas para las aleatorias. Se amplía con `'bayesian_composite'` cuando exista. La decisión sobre el margen queda escrita con sus cifras: análisis y brecha de cada opción |
| **Abaqus** | No |
| **Confirmación** | No |

### F1-T8. Estudio de la información de gradiente

| | |
|---|---|
| **Para qué** | Responder con datos a la pregunta de la hoja de ruta |
| **Pasos** | 1. Con el barrido de F1-T1, derivada numérica de $RE$ para varios pasos y comparación con el paso óptimo de Moré y Wild. 2. Prueba de `ENRRTXFEM`: grieta XFEM con criterio VCCT de tenacidad inalcanzable, comparación de $G$ con la pendiente medida. 3. Estimación de $G$ con la apertura de grieta cerca de la punta, sólo si F1-T1 confirmó que `CRKDISP` se obtiene en este modelo; si no, se anota como no disponible y se omite. 4. Si alguna vía es coherente, prototipo de Newton acotado e interpolación de Hermite sobre la traza, con las salvaguardas del apartado 5.3. 5. Comparación con `'crossing'` a igual tolerancia |
| **Entregable** | Informe breve con la conclusión de uso o descarte del gradiente (sin añadir otra estrategia pública en Fase 1 salvo decisión posterior) |
| **Aceptación** | El informe da el error de cada vía frente a la pendiente medida y frente a una referencia independiente, el número de análisis a igual tolerancia y una decisión razonada |
| **Abaqus** | Sí, para la prueba de `ENRRTXFEM` |
| **Confirmación** | **Sí**, si se propone cambiar cómo se define la grieta XFEM |

### F1-T9. Estrategia `'bayesian_composite'` *(ampliación / trabajo futuro)*

| | |
|---|---|
| **Para qué** | *(Ampliación futura, fuera del núcleo de 2 estrategias de Fase 1.)* Una bayesiana que use lo que se sabe del problema, con criterio de parada. Base para $\ge 3$ parámetros simultáneos y para paralelizar |
| **Pasos** | Los del apartado 8 |
| **Entregable** | Estrategia registrada, pruebas y cierre propuesto del issue #9 |
| **Aceptación** | En el banco de F1-T7 no repite puntos, para por criterio y, con semilla fija, es reproducible. Se prueban los tres casos límite del apartado 8: datos constantes, ningún dato finito y candidatos agotados |
| **Abaqus** | No |
| **Confirmación** | No. `bayesian_optimization` no cambia |

### F1-T10. Validación en Abaqus y decisión D1

| | |
|---|---|
| **Para qué** | Comprobar en el caso real y decidir el valor por defecto |
| **Pasos** | 0. Un script de validación que llama a `minimize_cc` con cada estrategia. `example2.py` llama hoy directamente a la bayesiana y no se cambia hasta la decisión D1. 1. Ejecutar el caso del ejemplo 2 con cada estrategia, con el mismo intervalo, la misma tolerancia y la misma política de caché. Las semillas de la bayesiana se fijan antes de ejecutar. 2. Recomponer las ramas y la referencia de F1-T1 con el perfil de F1-T4, a partir de las tensiones guardadas. Comparar con el menor $t_{CC}$ de ese barrido recompuesto y, por separado, con el cruce. 3. Anotar por ejecución: peticiones, aciertos de caché, análisis con grieta lanzados, incluidos los fallidos y los del respaldo, y si se alcanzó la tolerancia. 4. Proponer a Israel el cambio de `OPTIMIZER` y la actualización de `example2.py` |
| **Entregable** | Tabla de resultados en el pull request |
| **Aceptación** | Ver el apartado 11 |
| **Abaqus** | Sí |
| **Confirmación** | **Sí**: cambia el ejemplo 2 y el valor por defecto |

### F1-T11. Documentación

| | |
|---|---|
| **Pasos** | Wiki `03-modulos/04` y guía del ejemplo 2 en ambos idiomas, README del ejemplo, `AGENTS.md` con los nuevos valores de referencia, `graphify update .` |
| **Aceptación** | La wiki, en los dos idiomas, describe las estrategias, la bandera, el respaldo y los estados con los que puede terminar una búsqueda. Los valores de referencia nuevos van con sus dos componentes |

## 11. Validación y criterios de aceptación

### Sin Abaqus

| Prueba | Criterio |
|---|---|
| Rutinas escalares | Raíces y mínimos conocidos dentro de la tolerancia pedida |
| Modelo semianalítico, escenario A | `'crossing'` encuentra $l_c$ con error menor que la tolerancia en 10 evaluaciones o menos |
| Mínimo energético interior, escenario B | Devuelve un punto dentro de tolerancia del mínimo de $t_{EC}$, y no el cruce, cuando el valle aparece entre los puntos evaluados. Con dos valles anchos, el más profundo |
| Varios cruces, escenario C | Devuelve el mejor punto evaluado e informa de la brecha desde $a_0$, que acota el error. No se le exige detectar un cruce que no ha muestreado |
| Energía en escalera y en diente de sierra | Termina sin bucles y sin pasar del presupuesto. Con margen de ruido declara «resolución insuficiente». Con un margen que acote el error en todo el intervalo, el punto devuelto no supera al óptimo de la curva suave en más de la brecha global |
| Raíz exacta, con redondeo desfavorable o en el extremo del intervalo | Termina. Son los casos I del prototipo |
| Sin cruce en el barrido y dos cruces entre sus puntos | Devuelve el primer cruce, no el valle de $t_{EC}$ |
| Valle que no gana al cruce | El escenario es «cruce» |
| Brechas | Ninguna sale negativa. Las tres usan la cota superior del punto devuelto. En casos aleatorios con solución conocida, ninguna queda por debajo del error real de ese punto en su tramo |
| Punto devuelto | Es el último que pasó a ser el mejor durante la búsqueda. A igualdad de valor se cumple la regla del apartado 7.3 |
| Cota por celdas | En el modelo semianalítico, en escalera y en diente de sierra, el error real no supera la brecha global. Con puntos que contradicen la hipótesis, vecinos o no, no se informa |
| Escala | Multiplicar los dos factores por un número representable no cambia los puntos evaluados ni el resultado |
| Entradas no válidas | Error claro antes de evaluar, incluidos un presupuesto que no es un entero y una tolerancia en longitud por debajo de la resolución |
| Presupuesto agotado | El resultado dice la fase y si procede el respaldo. Un lanzamiento que falla también cuenta |
| Valores infinitos | No rompen ninguna estrategia nueva. Si todos lo son, el resultado no lleva longitud ni carga. Con `'bayesian'` y un perfil de tensiones, el intervalo se recorta antes a la zona donde $t_{SC}$ es finito; un factor energético infinito sólo se conoce al evaluar, y entonces se registra y se devuelve el mejor punto finito de la traza |
| Respaldo | Se ejecuta sólo con las dos señales del apartado 7.4 y queda registrado. Un resultado no convergido por ruido no lo activa. Con una estrategia nueva de respaldo y el presupuesto agotado, no se ejecuta y queda dicho |
| Compatibilidad | Las pruebas pasan con `abaqus python` y con Python 3 |

### Con Abaqus, lanzado por Manuel

| Prueba | Criterio |
|---|---|
| Ejemplo 2 con `'crossing'` | Depende de lo que mida F1-T1. Si $t_{EC}$ no muestra escalonado apreciable: carga a menos del 0.2 % del menor valor observado en el barrido, con 10 análisis con grieta o menos. Si lo muestra: con el margen medido, la búsqueda termina con motivo «resolución insuficiente», el menor valor del barrido queda dentro de las brechas que informa y los análisis no superan los que dé el banco de F1-T7 para ese margen. No se le pide reproducir el valor más bajo de un diente, que es un artefacto. En los dos casos, si el menor valor del barrido queda a la izquierda del tramo que cubre la brecha, el resultado se presenta como «mejor observado», no como mínimo con error garantizado |
| Comparación con `'bayesian'` | Dos comparaciones separadas. Con la ejecución histórica: 15 peticiones en 11 longitudes distintas, sin caché. Y a igualdad de condiciones: con caché, la bayesiana habría lanzado 11 análisis, no 15. Se informa la dispersión de la bayesiana entre semillas |
| Repetibilidad | Dos ejecuciones dan el mismo resultado |
| Ejemplo 2 con `'bayesian'` | Termina y pide 15 evaluaciones, como hoy. La equivalencia con el optimizador actual se comprueba sin Abaqus, con semilla fija |
| Ejemplo 1 | Sigue dando 3.9020 |
| Modelo semianalítico | Se informa la diferencia. No es criterio de aceptación: la rama energética del modelo sólo está contrastada en un punto, y con una salvedad sobre la energía artificial ([Anexo A](anexos/A-benchmark-semianalitico.md)) |

Los umbrales son propuestas. Se fijan con Israel tras F1-T1.

## 12. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| El ruido de $t_{EC}$ es mayor de lo esperado | Tolerancias gruesas; el gradiente no sirve | F1-T1 lo mide antes de invertir en el resto. La estrategia de intervalo sigue siendo válida |
| `ENRRTXFEM` no está disponible o no es coherente | Sin gradiente directo | El gradiente no es requisito. Se documenta y se cierra |
| La longitud efectiva de la grieta XFEM no es la nominal | $t_{EC}$ en diente de sierra. En el modelo, con un paso de 0.05, su valor más bajo queda un 0.5 % por debajo del de la curva suave | Se mide en F1-T1. Si se confirma: margen de ruido no nulo, y decidir con Israel si la energía disipada debe usar la longitud efectiva |
| El ruido obliga a usar margen | El presupuesto inicial de 15 análisis no alcanza: en el modelo, estrechar hasta la banda de ruido costó de 16 a 22 | Subir `MAX_EVALUATIONS`, o parar en el primer punto de signo incierto y aceptar una brecha mayor. Se decide en F1-T7 |
| La energía liberada calculada no crece siempre con la longitud | La cota por celdas no se puede usar | Se comprueba en F1-T1 y en cada búsqueda. La cota es un añadido: sin ella quedan las dos cotas tensionales |
| $t_{EC}$ con valle estrecho, o con un segundo cruce, no muestreado | Mínimo local | Puntos de barrido configurables y cota informada en el resultado |
| Cambiar el comportamiento del ejemplo 2 | Resultados distintos de los documentados | Decisión D1: el valor por defecto no cambia hasta validar |
| Código nuevo en Python 2.7 | Errores sólo visibles en Abaqus antiguo | Lista de comprobación de [02](02-arquitectura-y-configuracion.md) |

## 13. Preguntas para Israel

1. ¿Qué valor por defecto quiere para `OPTIMIZER`? Propuesta: `'bayesian'` hasta validar y después la estrategia nueva con la bayesiana de respaldo.
2. ¿Acepta el argumento opcional `details` en `Compute_crit_factor_FFM`?
3. ¿Recuerda con qué método de gradiente lo intentó y en qué problema? Serviría como caso de prueba.
4. ¿Tiene datos de la curva teórica de $k_{EC}$ de la figura 4 del artículo? Permitirían contrastar el barrido de F1-T1.
5. ¿Interesa la paralelización en esta fase o se deja como ampliación?
6. Si F1-T1 confirma que la longitud efectiva de la grieta XFEM va de elemento en elemento, ¿debe la energía disipada usar esa longitud en lugar de la nominal?
7. ¿Interesa cerrar la cota global por celdas, o basta con informarla? En el modelo, cerrarla al 1 % cuesta 2.4 veces los análisis de la búsqueda, y al 0.1 %, 3.4 veces.
8. Si F1-T1 confirma el escalonado, ¿prefiere que la búsqueda pare en el primer punto de signo incierto, con menos análisis y una brecha mayor, o que estreche hasta la banda de ruido?

## 14. Referencias de esta fase

Criterio acoplado y su resolución numérica: [Leguillon (2002)](10-referencias.md#leguillon2002) · [Weißgraeber y coautores (2016)](10-referencias.md#weissgraeber2016) · [Doitrand y coautores (2024)](10-referencias.md#doitrand2024) · [Doitrand, Martin y Leguillon (2020)](10-referencias.md#doitrand2020) · [García y Mantič (2025)](10-referencias.md#garcia2025) · [Sapora y coautores (2018)](10-referencias.md#sapora2018) · [Martin y Carrère (2023)](10-referencias.md#martin2023) · [Jiménez-Alfaro y coautores (2026)](10-referencias.md#jimenezalfaro2026) · [Weißgraeber, Hell y Becker (2016)](10-referencias.md#weissgraeberhell2016)

Métodos escalares: [Brent (1973)](10-referencias.md#brent1973) · [Dekker (1969)](10-referencias.md#dekker1969) · [Dowell y Jarratt (1971)](10-referencias.md#dowell1971) · [Kiefer (1953)](10-referencias.md#kiefer1953) · [Oliveira y Takahashi (2021)](10-referencias.md#oliveira2021)

Minimax y optimización no suave: [Clarke (1983)](10-referencias.md#clarke1983) · [Polak (1997)](10-referencias.md#polak1997) · [Nocedal y Wright (2006)](10-referencias.md#nocedal2006) · [Kreisselmeier y Steinhauser (1979)](10-referencias.md#kreisselmeier1979) · [Mäkelä (2002)](10-referencias.md#makela2002) · [Burke y coautores (2005)](10-referencias.md#burke2005)

Sin derivadas: [Nelder y Mead (1965)](10-referencias.md#nelder1965) · [Audet y Dennis (2006)](10-referencias.md#audet2006) · [Conn, Scheinberg y Vicente (2009)](10-referencias.md#conn2009) · [Khan, Larson y Wild (2018)](10-referencias.md#khan2018) · [Larson y Menickelly (2024)](10-referencias.md#larson2024) · [Larson, Menickelly y Wild (2019)](10-referencias.md#larson2019)

Ruido: [Moré y Wild (2011)](10-referencias.md#more2011) · [Moré y Wild (2012)](10-referencias.md#more2012)

Optimización bayesiana: [Jones y coautores (1998)](10-referencias.md#jones1998) · [Rasmussen y Williams (2006)](10-referencias.md#rasmussen2006) · [Frazier (2018)](10-referencias.md#frazier2018) · [Astudillo y Frazier (2019)](10-referencias.md#astudillo2019) · [Clark (1961)](10-referencias.md#clark1961)

Gradiente de la energía: [Rice (1968)](10-referencias.md#rice1968) · [Parks (1974)](10-referencias.md#parks1974) · [Rybicki y Kanninen (1977)](10-referencias.md#rybicki1977) · [Krueger (2004)](10-referencias.md#krueger2004)

Abaqus: [documentación de XFEM](10-referencias.md#abaqusxfem) · [integrales de contorno](10-referencias.md#abaquscontour)

Dosieres: [R2](anexos/investigacion/R2-optim-estructura-cc.md) · [R3](anexos/investigacion/R3-optim-metodos-generales.md) · [R4](anexos/investigacion/R4-abaqus-capacidades.md)
