# 03. Fase 1 — Optimización

[← Índice del plan](README.md) · Anterior: [02b Fase 0](02b-fase0-correcciones.md) · Siguiente: [04 Fase 2 →](04-fase2-generalizacion.md)

Punto 1 de la hoja de ruta: *estudiar el cambio de la optimización bayesiana por una basada en gradientes o algo similar*. La optimización actual se mantiene como respaldo y se elige con una bandera ([02](02-arquitectura-y-configuracion.md)).

## 1. Objetivo y entregables

**Objetivo.** Encontrar la longitud de salto $l_c$ y el factor crítico $t_c$ con menos análisis, de forma reproducible y con un criterio de parada, y dejar preparado el camino para optimizar varios parámetros.

| Entregable | Nivel |
|---|---|
| Medida del ruido de la función objetivo en Abaqus | Mínimo |
| `modConfig.py`, despachador `minimize_cc` y respaldo automático | Mínimo |
| Estrategia `'crossing'` para una variable, con pruebas sin Abaqus | Mínimo |
| Validación en Abaqus del ejemplo 2 y decisión sobre el valor por defecto | Mínimo |
| Estudio de la información de gradiente, con conclusión de uso o descarte | Objetivo |
| Estrategia `'bayesian_composite'` con criterio de parada (issue #9) | Objetivo |
| Estrategias para varios parámetros | Ampliación, ligada a la Fase 2 |
| Evaluaciones en paralelo | Ampliación |

## 2. Punto de partida

### 2.1 Qué hace el optimizador actual

`bayesian_optimization` evalúa 5 longitudes aleatorias y después 10 más, elegidas con una mejora esperada calculada a partir de dos procesos gaussianos, uno para $t_{SC}$ y otro para $t_{EC}$. Está descrito en `wiki/es/03-modulos/04-modulo-optimizacion.md` y en [García y Mantič (2025)](10-referencias.md#garcia2025), que justifican los dos modelos separados porque cada criterio es suave y su máximo no.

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

1. **$t_{SC}(l)$ se conoce entera con un análisis.** Es barata. Con el criterio puntual no decrece con $l$, porque el mínimo de tensión se toma sobre intervalos anidados.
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

- Si $G$ obtenida por alguna vía coincide con la pendiente de $RE$ medida en el barrido dentro del ruido, se añade una variante de Newton acotado y la interpolación de Hermite de $RE$.
- Si no, se documenta el motivo y la estrategia principal sigue sin derivadas.

Tres salvaguardas, se use la vía que se use:

- Newton sólo propone el siguiente punto. Si la derivada es dudosa, hay un quiebro de $t_{SC}$ o el paso no reduce bastante el intervalo, se biseca.
- $G$ se contrasta con una referencia independiente, como la integral $J$ en una malla conforme. Comparar una diferencia de energías con la pendiente de esas mismas energías no valida nada.
- La interpolación de Hermite no debe producir una energía liberada que decrezca con la longitud.

Para ángulo y posición se usan diferencias finitas con el paso que indique el ruido medido.

## 6. Estrategias que se implementan

| Valor de `OPTIMIZER` | Qué hace | Tarea |
|---|---|---|
| `'bayesian'` | El optimizador actual, sin tocar. Es el respaldo | F1-T2 |
| `'crossing'` | Barrido corto, poda exacta, raíz de $h$ con Brent y refinamiento de los valles de $t_{EC}$ que muestren los puntos evaluados | F1-T5 |
| `'golden'` | Sección áurea sobre $t_{CC}$, precedida de un barrido si no se puede suponer un solo mínimo. No usa la estructura. Referencia robusta. Se puede configurar como respaldo | F1-T5 |
| `'bayesian_composite'` | Bayesiana que modela sólo la energía, con mejora esperada exacta, ajuste del núcleo, semilla y criterio de parada | F1-T9 |
| `'newton'` | Cruce con derivada. Sólo si F1-T8 es favorable | F1-T8 |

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

## 7. La estrategia `'crossing'` en detalle

### 7.1 Flujo

```mermaid
flowchart TD
    A(["Entradas: evaluar t_EC, perfil de t_SC, intervalo,<br/>tolerancias, presupuesto y margen de ruido η"]) --> A1{"¿Entradas válidas?"}
    A1 -->|"no"| XE(["Error de entrada"])
    A1 -->|"sí"| A2{"¿El perfil de t_SC<br/>no decrece?"}
    A2 -->|"no"| X0(["No aplicable:<br/>pide el respaldo"])
    A2 -->|"sí"| B["Recortar el intervalo a la zona con t_SC finito,<br/>hasta su frontera"]
    B --> C{"¿Queda intervalo?"}
    C -->|"no"| X1(["Camino no admisible en tensión"])
    C -->|"sí"| D["Barrido inicial en escala logarítmica, de menor a mayor.<br/>Clasificar cada punto: energía, tensión o incierto.<br/>Parar en el primero de tensión"]
    D --> E{"¿Qué ha salido?"}
    E -->|"manda la tensión<br/>en el extremo inferior"| X2(["Extremo inferior:<br/>es el mínimo del intervalo"])
    E -->|"ninguna energía es finita"| R2(["Sin candidato finito"])
    E -->|"ningún punto de tensión<br/>y alguno incierto"| R1(["Resolución insuficiente"])
    E -->|"otro caso"| L{"¿Qué queda por hacer?<br/>Se mira en este orden"}
    L -->|"1 · hay punto de tensión pero ninguno<br/>de energía a su izquierda"| R1
    L -->|"2 · hay un cruce sin refinar"| I["Refinar el cruce: Brent sobre h;<br/>con puntos inciertos, bisección hacia<br/>los bordes de la banda de ruido"]
    L -->|"3 · falta la sonda de pendiente"| S["Asegurar un punto evaluado<br/>a la izquierda del cruce"]
    L -->|"4 · hay un mínimo local entre los puntos<br/>evaluados que puede ganar"| V["Refinar ese valle<br/>desde su terna"]
    L -->|"5 · se pidió certificar y la brecha<br/>global sigue abierta"| Z["Evaluar el centro de la celda<br/>con la cota más baja"]
    L -->|"6 · nada"| K(["Resultado: punto devuelto, brechas,<br/>escenario y motivo de parada"])
    I --> L
    S --> L
    V --> L
    Z --> L
    D -.->|"presupuesto agotado"| Y(["Búsqueda incompleta:<br/>pide el respaldo"])
    I -.->|"presupuesto agotado"| Y
    V -.->|"presupuesto agotado"| Y
    S -.->|"presupuesto agotado"| K2(["El punto vale.<br/>Falta comprobar el valle"])
    Z -.->|"presupuesto agotado"| K3(["El punto vale.<br/>Falta cerrar la brecha global"])
```

Tres cosas que el diagrama no dibuja:

- **Cada evaluación vuelve a la pregunta central.** Si en un punto nuevo manda la tensión y queda a la izquierda del cruce que se tenía, hay un cruce más corto sin refinar, y se atiende antes que lo demás. Puede ocurrir al refinar un valle o al certificar.
- **Un error de evaluación detiene la búsqueda en cualquier fase.** Un análisis que no termina bien o un factor energético nulo, negativo o no numérico no son un valor. No piden el respaldo.
- **Un $t_{SC}$ nuevo que contradice a los conocidos** deja la estrategia como no aplicable, igual que el perfil decreciente del principio.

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
| Criterio tensional no monótono | `'crossing'` no se aplica. Se comprueba sobre el perfil completo, antes de recortar el intervalo, que ningún valor de $t_{SC}$ es menor que otro anterior: pasar de infinito a finito también es decrecer. Sin perfil, sólo se aplica con un criterio que lo garantice | El recorte del intervalo, el resultado en el extremo inferior, la poda por un punto y las brechas dependen de esa propiedad. Con el criterio promediado no está garantizada. Comparar sólo puntos vecinos deja pasar un descenso lento. La poda por el mínimo a la derecha sigue valiendo como filtro en las otras estrategias |

### 7.4 Cuándo se considera que ha fallado

| Señal | Qué se devuelve | ¿Pide el respaldo? |
|---|---|---|
| Entradas no válidas: extremo inferior nulo, factor tensional nulo o negativo, presupuesto que no es un entero, margen fuera de rango, tolerancia en longitud por debajo de la resolución | Error antes de evaluar | No. No es un fallo del optimizador |
| El análisis de Abaqus no termina bien, da un factor energético nulo, negativo o no numérico, o una energía liberada claramente negativa | Error de la evaluación. La traza se conserva hasta ese punto | No. No es un fallo del optimizador |
| El perfil de $t_{SC}$ decrece, o un $t_{SC}$ nuevo contradice a los ya conocidos | Motivo «no aplicable», sin punto | **Sí**. Ni el optimizador actual ni `'golden'` dependen de esa propiedad |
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

Sólo dos señales piden otra estrategia: presupuesto agotado antes de terminar la búsqueda y estrategia no aplicable. El resultado lleva un indicador propio para eso; que la búsqueda no haya convergido no basta. Qué respaldo se ejecuta y con qué presupuesto lo decide `minimize_cc` ([02](02-arquitectura-y-configuracion.md), Subesquema 2C): `'bayesian'` tiene el suyo en 1D de primer nivel (dentro de `'nested'` sólo se lanza si su cuota cabe en el presupuesto restante); una estrategia nueva sólo se ejecuta si queda presupuesto, que en la práctica es el caso «no aplicable».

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

## 8. La bayesiana mejorada

`'bayesian_composite'` es una estrategia nueva. No modifica `bayesian_optimization`.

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

```mermaid
flowchart TD
    A{"¿Cuántos parámetros?"} -->|"1: longitud"| B["'crossing'"]
    A -->|"2: longitud y ángulo<br/>o longitud y posición"| C["Anidada: 'crossing' en longitud,<br/>con su respaldo, dentro de<br/>una búsqueda escalar exterior"]
    A -->|"3 o más"| D["'bayesian_composite'<br/>y refinamiento local"]
    B --> F{"¿Pide el respaldo?"}
    F -->|"sí"| G["Respaldo de una variable"]
    F -->|"no"| H(["Resultado"])
    G --> H
    C --> H2(["Resultado, o el mejor punto<br/>evaluado con aviso"])
    D --> H2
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

```mermaid
flowchart LR
    T1["F1-T1<br/>Medir la función objetivo"] --> T7["F1-T7<br/>Banco sin Abaqus"]
    T2["F1-T2<br/>Configuración y despachador"] --> T3["F1-T3<br/>Caché, traza y energía con signo"]
    T3 --> T5["F1-T5<br/>'crossing' y 'golden'"]
    T2 --> T4["F1-T4<br/>Perfil de tensiones"]
    T4 --> T5
    T5 --> T6["F1-T6<br/>Respaldo"]
    T5 --> T7
    T1 --> T8["F1-T8<br/>Estudio del gradiente"]
    T7 --> T8
    T6 --> T9["F1-T9<br/>'bayesian_composite'"]
    T7 --> T9
    T6 --> T10["F1-T10<br/>Validación en Abaqus<br/>y decisión D1"]
    T7 --> T10
    T9 -.->|"si se ha hecho"| T10
    T10 --> T11["F1-T11<br/>Documentación"]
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
| **Pasos** | 1. `src/modConfig.py` con las banderas de la Fase 1 y `FFMConfig`. 2. `minimize_cc` y el registro de estrategias en `modOptimization.py`. Sin `config`, `minimize_cc` construye `FFMConfig()`. 3. Estrategia `'bayesian'` que llama a `bayesian_optimization` sin modificarla, con `BAYESIAN_INITIAL_POINTS` y `BAYESIAN_ITERATIONS`; `MAX_EVALUATIONS` es el presupuesto de las estrategias nuevas. Si hay semilla, guarda el estado del generador aleatorio global y lo restaura al terminar; sin semilla no lo toca, que es el comportamiento de hoy. 4. `OptimizationResult` con los campos de [02](02-arquitectura-y-configuracion.md), Subesquema 2C («Resultado de una búsqueda»), y con `lengths()` y `factors()` |
| **Entregable** | Módulo nuevo, funciones nuevas y pruebas de validación de banderas |
| **Aceptación** | Una bandera desconocida o con un valor no válido da error antes de evaluar. Con `'bayesian'` y la misma semilla, `minimize_cc` pide las mismas longitudes y en el mismo orden que una llamada directa a `bayesian_optimization`, siempre que no se le dé un perfil de tensiones que recorte el intervalo |
| **Abaqus** | No |
| **Confirmación** | No. No cambia nada existente |

### F1-T3. Caché, traza y energía con signo

| | |
|---|---|
| **Para qué** | No repetir análisis, poder reproducir cualquier ejecución sin Abaqus y que una energía liberada no positiva no pase por un factor válido |
| **Pasos** | 1. Envoltorio del objetivo con caché por parámetros (`EVALUATION_CACHE`) y tres contadores: peticiones, aciertos de caché y análisis lanzados, incluidos los fallidos. El análisis se lanza con los parámetros pedidos; la clave redondeada sólo localiza registros. 2. Escritura de la traza en JSON estricto, en la ruta que reciba `minimize_cc` en `trace_path` (`EVALUATION_TRACE`), con el esquema y la forma de escribir de [02](02-arquitectura-y-configuracion.md#caché-y-traza). Es el mismo esquema que usa F1-T1. 3. Objetivo de repetición que lee una traza. 4. Argumento opcional `details` en `Compute_crit_factor_FFM` para exponer $RE$ con su signo, $DE$ y la longitud medida. En el mismo cambio, la regla del signo de [02](02-arquitectura-y-configuracion.md), Subesquema 2E («Contratos del núcleo y confirmación previa»): se quita el valor absoluto de $DE/RE$; una energía liberada que no se distingue de cero da un factor infinito con aviso, y una claramente negativa lanza una subclase dedicada (`NegativeEnergyError`, opcionalmente con `details` parciales) para que el envoltorio registre `"negative_energy"` y la distinga de un fallo del solver. La evaluación nueva devuelve factores y detalles; un adaptador conserva la lista de tres factores para la bayesiana actual. 5. El envoltorio lleva la cuenta de la mejor evaluación con la regla de [02](02-arquitectura-y-configuracion.md#visualización) y avisa al ejemplo cuando una pasa a serlo. En `modVisualization.py`: un método que guarda el ODB sin comparar, `save_if_best` deja de aceptar factores no finitos y `show` admite que se le diga cuál es el punto devuelto |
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

### F1-T5. Estrategias `'crossing'` y `'golden'`

| | |
|---|---|
| **Para qué** | La estrategia principal y una referencia robusta |
| **Pasos** | 0. Versión sin `matplotlib` del modelo semianalítico, como función de prueba: la necesitan estas pruebas y el banco de F1-T7. 1. Rutinas escalares en `numpy` puro: bisección, Brent para raíces, sección áurea sobre una terna y Brent para mínimos. Los signos se comparan sin multiplicar valores y agotar las iteraciones es un error, no un resultado. 2. `'crossing'` según el apartado 7. En los valles, sección áurea si hay margen de ruido y Brent para mínimos si no lo hay. 3. `'golden'`. 4. Pruebas con funciones de referencia. El punto de partida son los casos de `anexos/prototipo_crossing.py` y las dos pruebas de esfuerzo de `anexos/prueba_crossing.py` ([Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.7): modelo semianalítico, valles, varios cruces, energía en escalera y en diente de sierra con y sin margen, valores infinitos, raíces exactas, entradas no válidas, recorte del intervalo, cambios de escala y presupuesto agotado en cada fase. Cada prueba comprueba el escenario, el motivo de parada, la fase, los análisis gastados, el dominio visitado y que cada brecha acota el error real en su tramo. El prototipo está escrito para Python 3: su lógica se rehace con la lista de compatibilidad de [02](02-arquitectura-y-configuracion.md), apartado 2, no se copia |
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
| **Entregable** | Informe breve con la conclusión y, si procede, la estrategia `'newton'` |
| **Aceptación** | El informe da el error de cada vía frente a la pendiente medida y frente a una referencia independiente, el número de análisis a igual tolerancia y una decisión razonada |
| **Abaqus** | Sí, para la prueba de `ENRRTXFEM` |
| **Confirmación** | **Sí**, si se propone cambiar cómo se define la grieta XFEM |

### F1-T9. Estrategia `'bayesian_composite'`

| | |
|---|---|
| **Para qué** | Una bayesiana que use lo que se sabe del problema, con criterio de parada. Base para varios parámetros y para paralelizar |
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
