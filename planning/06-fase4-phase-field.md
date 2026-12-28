# 06. Fase 4 — *Phase field* para predecir la forma de la grieta

[← Índice del plan](README.md) · Anterior: [05 Fase 3](05-fase3-crecimiento-de-grieta.md) · Siguiente: [07 Validación →](07-validacion-y-pruebas.md)

Punto 4 de la hoja de ruta: *combinar las teorías para poder predecir la forma de la grieta en lugar de tener que definirla previamente*. La teoría que se combina con la Mecánica de la Fractura Finita es *phase field*.

> [!NOTE]
> **Alcance y prioridad (`AGENTS.md`, sección 13):** el desarrollo principal se centra primero en modelos con geometrías/familias de grietas definidas explícitamente (`Subesquemas 2A`–`2H` de [02](02-arquitectura-y-configuracion.md)). Esta Fase 4 (`modPhaseField.py`, `Subesquema 2I`) se deja **diferida al final del proyecto** como complemento opcional que únicamente genera la forma de la grieta ($\Gamma(s)$) para alimentar al mismo núcleo FFMcracking.

## 1. La idea

FFMcracking necesita que alguien le diga por dónde va la grieta. *Phase field* no lo necesita: la trayectoria sale del cálculo. A cambio, es caro y su predicción de la carga de inicio está en discusión. La propuesta reparte el trabajo:

| | *Phase field* | Criterio acoplado |
|---|---|---|
| Qué aporta | **Por dónde** iría la grieta | **Con qué carga** se inicia y **con qué longitud** de salto |
| Qué se usa de él | La trayectoria de la banda de daño | La carga crítica y el salto, calculados sobre esa trayectoria |
| Qué no se usa | Su carga de pico | — |

```mermaid
flowchart LR
    A["Modelo sin grieta"] --> B["Phase field<br/>banda de daño"]
    B --> C["Extracción<br/>cresta → polilínea"]
    C --> D["Familia de candidatas<br/>prefijos Γ(s) + rectas"]
    A --> E["Criterio acoplado<br/>(Fases 1 y 2)"]
    D --> E
    E --> F["Carga crítica t_c,<br/>salto l_c y forma"]
    B -.->|"sólo como contraste"| G["Carga de pico<br/>de phase field"]
    G -.-> F
```

Hay un antecedente directo en el entorno del grupo: [Jiménez-Alfaro, Reinoso, Leguillon y Maurini (2022)](10-referencias.md#jimenezalfaro2022) proponen como perspectiva final (p. 560) usar primero *phase field* cuando el camino que necesita el criterio acoplado no se conoce, sin llegar a implementarlo. Por otro lado, [Li y Leguillon (2018)](10-referencias.md#li2018) y [Li y coautores (2019)](10-referencias.md#li2019) (leído por un asistente) combinan daño continuo no local (Mazars/Geers), trayectorias de tensiones principales y criterio acoplado mediante eliminación de elementos: el flujo «trayectorias de tensiones principales + criterio acoplado» ya está publicado. Lo que no se ha encontrado publicado es implementar y comparar el flujo secuencial **prefijos de una trayectoria de *phase field* evaluados con el criterio acoplado mediante corte XFEM sin cohesión** («no encontrado» no equivale a «no existe»); esa acotación de la aportación hay que confirmarla con Israel.

## 2. Objetivo y entregables

| Entregable | Nivel |
|---|---|
| Comprobación del entorno y decisión de la vía de implementación | Mínimo |
| Generador barato de trayectorias a partir de las tensiones principales, sin *phase field* | Mínimo |
| Un cálculo de *phase field* validado en la placa con taladro | Mínimo |
| Extracción de la dirección inicial y evaluación con el criterio acoplado | Mínimo |
| Extracción de la polilínea completa y criterio acoplado sobre sus prefijos | Objetivo |
| Un caso con trayectoria curva | Objetivo |
| Estudio de sensibilidad a la longitud de regularización, la malla y el umbral | Objetivo |
| Comparación de cargas entre *phase field* y criterio acoplado | Ampliación |
| *Phase field* local alrededor del concentrador | Ampliación |
| Iniciación con FFM y propagación con *phase field* | Ampliación |

## 3. Punto de partida

| Elemento | Estado |
|---|---|
| FFMcracking | La forma de la grieta es un dato de entrada |
| Artículo de referencia | Señala que en *phase field* «la iniciación sigue siendo un problema abierto» |
| Grupo de Sevilla | J. Reinoso trabaja en *phase field*. Hay comparaciones con FFM ([Reinoso y coautores, 2017](10-referencias.md#reinoso2017); [Jiménez-Alfaro y coautores, 2025](10-referencias.md#jimenezalfaro2025)) y trabajos con Israel de coautor ([Guillén-Hernández y coautores, 2019](10-referencias.md#guillen2019); [Sangaletti y García, 2022](10-referencias.md#sangaletti2022)) |
| Red NEWFRAC | Red europea de formación doctoral coordinada por la Universidad de Sevilla. Su objetivo declarado es integrar dos estrategias de modelado de la fractura: la Mecánica de la Fractura Finita y *phase field* ([ficha del proyecto](10-referencias.md#newfrac)) |
| Fases anteriores | La Fase 2 aporta las grietas de varios tramos; la Fase 1, la optimización sobre la longitud de arco |
| Entorno | No se sabe si hay compilador Fortran enlazado con Abaqus |

## 4. Teoría de *phase field*

### 4.1 Griffith como problema de minimización

[Francfort y Marigo (1998)](10-referencias.md#francfort1998) reformulan la fractura frágil: el sólido adopta, en cada instante, el campo de desplazamientos $u$ y la grieta $\Gamma$ que minimizan

$$\Pi(u,\Gamma)=\int_{\Omega\setminus\Gamma}\psi_0\big(\varepsilon(u)\big)\,d\Omega+G_c\,|\Gamma|-W_{ext}(u),$$

con la condición de que la grieta sólo puede crecer. El primer término es la energía elástica, el segundo el coste de crear superficie y el tercero el trabajo exterior. **La geometría de la grieta es una incógnita más.** La dificultad es numérica: hay que minimizar sobre discontinuidades.

### 4.2 El funcional regularizado

La grieta se sustituye por un campo continuo $d(x)$: 0 en material intacto, 1 en material roto. Siguiendo la aproximación de [Ambrosio y Tortorelli (1990)](10-referencias.md#ambrosio1990), aplicada a fractura por [Bourdin, Francfort y Marigo (2000](10-referencias.md#bourdin2000), [2008)](10-referencias.md#bourdin2008):

$$\Pi_\ell(u,d)=\int_\Omega\Big[g(d)\,\psi_0^+(\varepsilon)+\psi_0^-(\varepsilon)\Big]d\Omega+\frac{G_c}{c_w}\int_\Omega\left[\frac{w(d)}{\ell}+\ell\,|\nabla d|^2\right]d\Omega-W_{ext}(u).$$

| Elemento | Significado |
|---|---|
| $g(d)$ | Degradación de la rigidez. Lo habitual es $(1-d)^2$ |
| $\psi_0^+$, $\psi_0^-$ | Parte de la energía elástica que el daño degrada y parte que no |
| $w(d)$ | Densidad de energía de fractura local |
| $\ell$ | **Longitud de regularización**: fija el ancho de la banda de daño |
| $c_w$ | Constante de normalización, $4\int_0^1\sqrt{w}\,ds$ (convención del plan: absorbe el factor $4$ respecto a [Tanné y coautores (2018)](10-referencias.md#tanne2018), que definen $c_w=\int_0^1\sqrt{w}\,ds$, es decir $2/3$ y $1/2$, y escriben $4c_w$ en la energía) |

Cuando $\ell\to0$ el funcional converge al de Griffith. Esa convergencia es de energías: no garantiza por sí sola que la nucleación o la evolución calculadas sean las correctas. Además está demostrada para funcionales y escalados concretos. No se traslada sin más a cualquier separación de tracción y compresión, a una rigidez residual fija, al campo de historia ni a una formulación híbrida.

Es, en la práctica, un modelo de daño con gradiente ([Pham y coautores, 2011](10-referencias.md#pham2011)).

### 4.3 Los modelos AT1 y AT2

| Modelo | $w(d)$ | $c_w$ | Perfil de una grieta desarrollada | Tramo elástico |
|---|---|---|---|---|
| AT1 | $d$ | $8/3$ | $\left(1-\dfrac{\lvert x\rvert}{2\ell}\right)^2$, de ancho $4\ell$ | Sí: no hay daño hasta un umbral |
| AT2 | $d^2$ | $2$ | $e^{-\lvert x\rvert/\ell}$, sin ancho finito | No: hay daño desde el inicio de la carga |

![Perfiles y respuesta homogénea de AT1 y AT2](figuras/phase-field-perfiles.png)

### 4.4 Ecuaciones e irreversibilidad

El equilibrio mecánico usa la tensión degradada. El daño cumple una condición de umbral con irreversibilidad:

$$\nabla\!\cdot\sigma=0,\qquad \sigma=g(d)\,\frac{\partial\psi_0^+}{\partial\varepsilon}+\frac{\partial\psi_0^-}{\partial\varepsilon},$$

$$Y=g'(d)\,\psi_0^++\frac{G_c}{c_w}\left[\frac{w'(d)}{\ell}-2\,\ell\,\Delta d\right]\ge0,\qquad\dot d\ge0,\qquad Y\,\dot d=0.$$

Dos formas de imponer que el daño no retroceda:

- **Cotas sobre $d$** en cada paso. Es la formulación variacional original.
- **Campo de historia** de [Miehe, Hofacker y Welschinger (2010)](10-referencias.md#miehe2010b): se guarda el máximo histórico de $\psi_0^+$ y se usa como fuerza motriz. Es más simple y es la que usan casi todas las implementaciones en Abaqus. No equivale exactamente a la primera.

Tres precisiones sobre lo que resuelve cada vía:

- La condición escrita arriba vale mientras el daño no llega a 1. En general se impone $d_{anterior}\le d\le1$, con flujo nulo de $d$ en el contorno donde no se prescribe. En AT1, por debajo del umbral, resolver sólo $Y=0$ daría un daño negativo: hacen falta las cotas.
- En la formulación **híbrida** de [Ambati y coautores (2015)](10-referencias.md#ambati2015), la tensión degrada toda la rigidez y sólo la parte de tracción de la energía impulsa el daño. Es más barata, pero sus dos ecuaciones ya no son las variaciones de un mismo funcional.
- Una sola pasada por incremento, desplazamientos y después daño, no es una minimización alternada convergida.

Por eso el plan pide que quede escrito, para la vía que se use, qué funcional se toma como referencia y qué ecuaciones se resuelven de verdad.

### 4.5 Tracción y compresión

Si se degrada toda la energía elástica, el material también se daña a compresión. Para evitarlo se separa la energía:

| Separación | Idea | Fuente |
|---|---|---|
| Ninguna | Se degrada todo. Válida sólo con tracción dominante | — |
| Volumétrica–desviadora | No se degrada la compresión volumétrica | [Amor, Marigo y Maurini (2009)](10-referencias.md#amor2009) |
| Espectral | Se degradan las deformaciones principales de tracción | [Miehe, Welschinger y Hofacker (2010)](10-referencias.md#miehe2010a) |

La elección cambia la superficie de resistencia implícita del modelo y **puede cambiar la trayectoria**. La separación volumétrica–desviadora sigue degradando la energía desviadora. Bajo tracción dominante se espera que influya poco, pero en la placa con taladro eso es una hipótesis: el contorno del taladro tiene zonas a compresión, en los polos alineados con la carga. Se comprueba en F4-T7.

### 4.6 La longitud $\ell$ fija la resistencia

En una barra homogénea a tracción, con las convenciones anteriores:

$$\sigma_c^{AT1}=\sqrt{\frac{3\,E'\,G_c}{8\,\ell}},\qquad\sigma_c^{AT2}=\frac{9}{16}\sqrt{\frac{E'\,G_c}{3\,\ell}}.$$

En AT1 es el umbral de primer daño. En AT2 es el máximo de la curva, que se alcanza con $d=1/4$.

El módulo que entra es el axial de la barra que se simula: el $M$ que da $\psi_0=M\varepsilon^2/2$. Vale $E$ en tracción uniaxial libre y $E/(1-\nu^2)$ en deformación plana con la otra dirección del plano libre; con esa dirección también impedida es otro. Coincide con el $E'$ de [01](01-fundamentos-comunes.md) en los dos primeros casos, y sólo entonces valen las relaciones con $l_{ch}$ de más abajo. Son fórmulas de **tracción uniaxial sin separación de energía**. Con otro estado de tensión, o con separación, la resistencia del modelo cambia, y no se puede fijar como un dato aparte (apartados 4.5 y 4.7).

Por tanto, en estos modelos $\ell$ **no es un parámetro numérico: es un parámetro de material**, ligado a la misma longitud característica que gobierna el criterio acoplado:

$$\ell_{AT1}=\frac38\,l_{ch},\qquad\ell_{AT2}=\frac{27}{256}\,l_{ch},\qquad l_{ch}=\frac{E'\,G_c}{\sigma_c^2}.$$

Para el ejemplo del repositorio (interpretando sus datos sin unidades como `mm`, `MPa` y `N` según [00](00-contexto-y-alcance.md): tensión plana, $l_{ch}=5.71$ mm, radio del taladro 1 mm):

| | AT1 | AT2 |
|---|---|---|
| $\ell$ que reproduce $\sigma_c=70$ | 2.14 mm | 0.60 mm |
| $\ell/R$ | 2.1 | 0.6 |
| Ancho orientativo de la banda | 8.6 mm ($4\ell$) | unos 3.6 mm (zona con $d>0.05$) |
| Tamaño de elemento recomendado, de $\ell/2$ a $\ell/5$ | 1.07 a 0.43 mm | 0.30 a 0.12 mm |

Los anchos son los de una grieta recta ya desarrollada y descargada, no los de la banda que nuclea en el taladro. En ninguno de los dos casos $\ell$ es pequeña frente al taladro. La banda de daño tendría un tamaño comparable al del concentrador. Esto condiciona toda la fase: **la sensibilidad a $\ell$ no es un detalle, es el estudio principal**.

Sobre la malla. Está medida en el archivo de entrada del ejemplo ([Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.8). Tiene 162 866 elementos, no es uniforme y la dirección que importa para una grieta horizontal es su **extensión vertical** $h_\perp$ (perpendicular a la banda), no sólo la raíz del área (que llegaba a un máximo de 0.077 mm y ocultaba elementos alargados): en AT2 con $\ell=0.6$ mm el daño supera 0.05 hasta 1.8 mm a cada lado ($\lvert y\rvert\lt\ell\ln 20$).

| Franja alrededor del ligamento | Mediana $h_\perp$ | Percentil 95 $h_\perp$ | Máximo $h_\perp$ | Qué permite con 5 elementos por $\ell$ |
|---|---|---|---|---|
| 1.8 mm a cada lado (AT2, $\ell=0.6$ mm) | 0.047 mm | 0.066 mm | 0.0966 mm | Cumple en toda la franja desde $\ell=0.483$ mm (~0.5 mm) |

Con $\ell=0.4$ mm ($h_\perp\le 0.08$ mm), **36 de los 12 155 elementos** de esa banda ($\lvert y\rvert\lt 1.198$ mm) superan el límite; la malla sí cumple en todos los elementos a $\ell=0.50$ mm y $\ell=0.60$ mm. Si cambia la orientación de la grieta hay que repetir la medida direccional en la franja correspondiente. Cinco elementos por $\ell$ no garantizan un error pequeño: la estimación del apartado 4.9 da, con ese tamaño, un 10 % de más en la tenacidad de AT2. Y se reutiliza la malla, no el tipo de elemento: las implementaciones de *phase field* usan un elemento de usuario o uno acoplado térmico–mecánico, no el `CPS4R` del ejemplo.

Fuentes: [Pham y coautores (2011)](10-referencias.md#pham2011), [Tanné y coautores (2018)](10-referencias.md#tanne2018).

### 4.7 El debate sobre la nucleación

| Postura | Argumento | Fuente |
|---|---|---|
| Los modelos de gradiente reproducen la nucleación | Con $\ell$ calibrada con la resistencia, predicen la transición entre rotura gobernada por resistencia y por tenacidad en entallas en U y en V, con validación experimental | [Tanné y coautores (2018)](10-referencias.md#tanne2018) |
| Los modelos clásicos no pueden predecirla en general | La superficie de resistencia multiaxial queda fijada por la energía elástica y su separación; no se puede elegir como propiedad independiente | [Kumar y coautores (2020)](10-referencias.md#kumar2020), [Lopez-Pamies y coautores (2025)](10-referencias.md#lopezpamies2025) |

Las dos cosas son compatibles: un modelo puede ajustar casos concretos y no poder representar cualquier resistencia. Para este plan la consecuencia es clara: **la carga de inicio se le pide al criterio acoplado**, que tiene $\sigma_c$ y $G_c$ como datos independientes, y a *phase field* sólo la forma.

### 4.8 Modelos con resistencia independiente de $\ell$

La teoría unificada de [Wu (2017)](10-referencias.md#wu2017), conocida como PF-CZM, modifica la degradación para que la resistencia y la tenacidad sean datos y $\ell$ quede como parámetro numérico ([Wu y Nguyen, 2018](10-referencias.md#wu2018)). Permite estudiar la sensibilidad a $\ell$ sin cambiar la resistencia, siempre que al cambiar $\ell$ se reajusten los parámetros de la degradación para conservar la resistencia y la ley de ablandamiento. No promete que la trayectoria deje de depender de $\ell$. Es una opción para la ampliación.

### 4.9 Resolución numérica

| Aspecto | Opciones | Observación |
|---|---|---|
| Esquema | Minimización alternada: desplazamientos con daño fijo y daño con desplazamientos fijos. O monolítico, con cuasi-Newton | El funcional es convexo en cada campo por separado. La alternada es robusta y lenta ([Kristensen y Martínez-Pañeda, 2020](10-referencias.md#kristensen2020)) |
| Malla | Entre 2 y 5 elementos por $\ell$ en la banda | La tenacidad numérica crece aproximadamente como $G_c\,(1+h/(c_w\ell))$, con la $\ell$ y la $c_w$ del apartado 4.2 (equivale a $G_c(1+h/(4c_w^{\text{Tanné}}\ell))$, es decir $1+3h/(8\ell)$ en AT1 y $1+h/(2\ell)$ en AT2). Otras fuentes definen la longitud de otra forma: la $\varepsilon$ de [Bourdin y coautores (2008)](10-referencias.md#bourdin2008) es $\ell/2$ en AT2. Es una estimación para elementos lineales: el valor real depende del tipo de elemento y de cómo se orienta la malla respecto a la banda ([Tanné y coautores, 2018](10-referencias.md#tanne2018), leído por un asistente). Con $h=0.05$ mm da un 4 % en AT2 con $\ell=0.6$ mm y un 0.9 % en AT1 con $\ell=2.14$ mm. Son aumentos de la tenacidad; en la carga pesan más o menos la mitad |
| Carga | Muchos incrementos pequeños | Las implementaciones de una sola pasada por incremento dependen del tamaño del incremento |
| Tramo inestable | Control por desplazamiento; puede no bastar | Para obtener sólo la trayectoria se puede parar antes de la rotura completa |

## 5. Relación con el criterio acoplado

### 5.1 Parecidos y diferencias

| | Criterio acoplado | AT1 / AT2 | PF-CZM | Zona cohesiva |
|---|---|---|---|---|
| Parámetros de fractura | $\sigma_c$, $G_c$ | $G_c$, $\ell$ | $\sigma_c$, $G_c$, $\ell$ y ley de ablandamiento | $\sigma_c$, $G_c$ y forma de la ley |
| Longitud interna | $l_{ch}$, que resulta de los datos | $\ell$, que fija la resistencia | $\ell$ numérica | Longitud de la zona de proceso |
| Camino de la grieta | **Hay que proponerlo** | Libre | Libre | Normalmente predefinido |
| Inicio | Salto finito con dos condiciones | Localización de una banda | Localización con resistencia explícita | Degradación de la interfase |
| Coste | Un análisis lineal por candidata | Un análisis no lineal con malla fina | Igual | Un análisis no lineal |

Los dos enfoques combinan resistencia y tenacidad a través de una longitud. No son equivalentes.

### 5.2 Qué dice la literatura

| Trabajo | Qué compara | Conclusión útil |
|---|---|---|
| [Molnár y coautores (2020)](10-referencias.md#molnar2020) | *Phase field* clásico frente a criterio acoplado en tracción, cortante y parada | Buena correspondencia en los casos estudiados. En cortante el ángulo de inicio cambia al variar resistencia y longitud interna |
| [Doitrand y coautores (2023)](10-referencias.md#doitrand2023) | AT1 y AT2 con longitud ligada a la resistencia y al estado local | Cargas próximas al criterio acoplado y **trayectorias de AT1 y AT2 casi iguales**, con bandas de distinto ancho |
| [Doitrand y Molnár (2026)](10-referencias.md#doitrand2026) | Criterio acoplado con una zona de proceso inicial regularizada, en una entalla en V | La zona reduce la energía liberada incremental y eleva la carga de inicio (expansiones asintóticas acopladas + *phase field*; leído completo por un asistente, pendiente de cotejo en M-T1) |
| [Reinoso y coautores (2017)](10-referencias.md#reinoso2017) | FFM analítica y *phase field* frente a ensayos de laminados con taladro | Son dos predicciones comparadas, no un método híbrido |
| [Jiménez-Alfaro y coautores (2022](10-referencias.md#jimenezalfaro2022), [2025)](10-referencias.md#jimenezalfaro2025) | Criterio acoplado y dos formulaciones de *phase field* en microvoladizos entallados | Tendencias semejantes. Las diferencias entre formulaciones de *phase field* crecen cuando $\ell$ se acerca al tamaño de la probeta |
| [Cavuoto y coautores (2022)](10-referencias.md#cavuoto2022) | *Phase field* frente a ensayos de PMMA con taladros y entallas | Reproduce trayectorias curvas y atracción hacia los huecos. Para ajustar las cargas, AT2 necesitó una $\ell$ mayor que la estimada con el ensayo uniaxial |
| [Chao Correas y coautores (2024)](10-referencias.md#chaocorreas2024) | *Phase field* cuasiestático, modelos dinámicos y ensayos | En propagación inestable, ignorar la inercia puede cambiar la trayectoria |

### 5.3 Qué garantiza el acoplamiento y qué no

Si $\mathcal{F}_{PF}$ es la familia de candidatas que propone *phase field* y $\mathcal{F}$ la de todas las grietas posibles:

$$\min_{\Gamma\in\mathcal{F}_{PF}}t_{CC}(\Gamma)\ \ge\ \min_{\Gamma\in\mathcal{F}}t_{CC}(\Gamma).$$

- El resultado es el óptimo **dentro de la familia propuesta**. Es una cota superior de la carga del criterio acoplado.
- Añadir a la familia las candidatas rectas de las fases anteriores nunca empeora el resultado. Se hace siempre. Tiene un coste: con las rectas dentro, la carga y el salto de la Fase 1 se recuperan aunque la extracción de *phase field* devuelva una línea vacía, torcida o demasiado corta. El resultado conjunto no mide la calidad de *phase field*. Por eso cada familia se informa además por separado (apartado 7).
- La desigualdad vale para un mismo criterio: la misma ley de tensión y la misma tenacidad en todas las candidatas, rectas incluidas. Conservar la mejor recta ya evaluada asegura la desigualdad entre lo calculado; no certifica el mínimo continuo ni la carga de un ensayo.
- La trayectoria de *phase field* incluye lo que ocurre **después** del inicio. Un prefijo corto de esa trayectoria es una buena candidata para el salto; no está demostrado que sea la óptima.
- No se mezclan energías. El criterio acoplado se evalúa sobre el modelo intacto y con grieta nítida. El daño de *phase field* no entra en ese balance.

## 6. Cómo se combinan

### 6.1 Estrategias

| Estrategia | Flujo | Ventaja | Riesgo | Decisión |
|---|---|---|---|---|
| **A. Secuencial** | *Phase field* → trayectoria → criterio acoplado sobre sus prefijos | Separa forma y carga. Reutiliza las fases 1 y 2 | Óptimo sólo dentro de la familia | **Principal** |
| **E. Tensiones principales** | Trayectoria perpendicular a la tensión principal máxima del modelo sin grieta → criterio acoplado | Sin *phase field* ni compilador. Coste casi nulo | Ignora la redistribución; ambiguo en modo mixto | **Mínimo y contraste** |
| B. Calibrar $\ell$ con el criterio acoplado | Comparar cargas de ambos modelos | Estudio físico con interés propio | No resuelve la forma | Ampliación |
| D. *Phase field* local | Sólo alrededor del concentrador, con condiciones del modelo global | Menos coste | La frontera artificial puede sesgar la trayectoria | Ampliación |
| F. FFM inicia, *phase field* propaga | Carga y salto de FFM → grieta inicial difusa → *phase field* | Une las fases 3 y 4 | Transferencia de estado y doble cuenta de energía: ver F4-T8 | Ampliación |
| C. Híbrido XFEM–*phase field* simultáneo | *Phase field* en la punta y discontinuidad detrás | Propagación sin remallar con grieta nítida | Muy complejo | Fuera de alcance |

Referencias de los híbridos: [Giovanardi y coautores (2017)](10-referencias.md#giovanardi2017), [Geelen y coautores (2018)](10-referencias.md#geelen2018), [Muixí y coautores (2021)](10-referencias.md#muixi2021).

### 6.2 Por qué empezar por las tensiones principales

La estrategia E no usa *phase field*, pero resuelve ya parte del problema de la hoja de ruta: la grieta deja de ser un dato en los casos dominados por modo I. Además:

- Sólo necesita el análisis sin grieta, que ya existe.
- Se programa con `numpy` y entra en `src/` sin romper ninguna regla.
- Da una trayectoria con la que comparar la de *phase field*.
- Si el compilador o el coste impiden completar la estrategia A, la fase conserva un resultado parcial. No sería el punto 4 de la hoja de ruta, que pide combinar *phase field* con FFM: reducir así el alcance hay que acordarlo con Israel.

Tres límites de esta estrategia que el generador tiene que tratar:

- La dirección perpendicular a la tensión principal máxima es una línea sin sentido de avance. Al integrarla hay que orientar cada paso respecto del anterior; si no, la curva puede retroceder u oscilar.
- Donde las dos tensiones principales se parecen, la dirección no está definida. Se marca como indeterminada y se detiene.
- El máximo de la tensión principal «en el contorno» puede estar en un apoyo o en el punto donde se aplica la carga, no en el concentrador. Las semillas se buscan sólo en los contornos donde se admite el inicio.

## 7. El flujo paso a paso

![De la banda de daño a la familia de candidatas](figuras/phase-field-trayectoria.png)

La figura usa un campo sintético para ilustrar los pasos 3 y 4.

**Paso 1. Modelo de *phase field*.** Misma geometría, material y condiciones de contorno que el modelo de FFMcracking, y la misma malla si la vía lo permite. Se eligen el modelo (AT2 para empezar), $\ell$, la separación de energía y los incrementos de carga. Antes de activar el daño se comprueba que el modelo reproduce las tensiones y reacciones del modelo intacto. Se deja escrito qué ley $w$ se usa, su $c_w$, la reducción plana, cómo se impone la irreversibilidad y qué condiciones de contorno tiene el daño.

Si la malla de *phase field* no es la del criterio acoplado, lo único que pasa de un modelo al otro son las coordenadas de la polilínea en la configuración de referencia, con sus unidades, su origen y la transformación de la instancia. No se emparejan nodos por su número y no se pasan tensiones ni energías. Se comprueba la distancia de la raíz al contorno y que cada tramo queda dentro del material.

**Paso 2. Resolver.** Se aumenta el desplazamiento hasta que aparece una banda conectada y suficientemente larga. No hace falta llegar a la rotura completa. El estado del que se extrae se elige con una regla fija: el primer incremento convergido en el que la banda conectada al concentrador, con el daño por encima del umbral, supera una longitud mínima. Hay dos casos.

- **Avance resuelto.** La banda crece a lo largo de varios incrementos. Se toma ese primer estado y, para la sensibilidad, alguno posterior.
- **Transición no resuelta.** La banda aparece y cruza el ligamento dentro de un mismo incremento. Es lo esperable en la placa con taladro, donde el criterio acoplado también predice que sobra energía tras el salto. Pero que el cálculo se salte estados no demuestra que no existan: puede deberse a una inestabilidad física, a un salto entre mínimos locales, a un incremento demasiado grande, a una historia que va retrasada o a que se guardan pocos estados. Se guardan el último estado sin banda y el primero que pasa la captura, con el control, la reacción, la energía y los residuos de los dos campos, y se repite desde el anterior reduciendo el paso. Si sigue igual se usa la banda completa, que vale como familia de prefijos, y se anota «transición no resuelta con este control».

La búsqueda tiene un control máximo y admite otras tres salidas, que no son errores: «banda interior», «sin banda» y «no convergido».

La longitud mínima de captura no puede ir ligada a $\ell$ en el estudio de sensibilidad: al cambiar $\ell$ seleccionaría estados físicamente distintos. En AT1 calibrado, $2\ell$ son 4.3 mm, más del doble del salto de referencia. Se fija en unidades de longitud.

En las implementaciones de una sola pasada por incremento ocurre otra cosa: la banda avanza un poco en cada incremento y su forma depende del tamaño del incremento. Ahí se fija un incremento máximo y se comprueba que la trayectoria no cambia al reducirlo a la mitad.

**Paso 3. Extraer la trayectoria.** Del campo $d$ se obtiene una línea:

1. Exportar las coordenadas sin deformar, la conectividad ordenada de cada elemento, $d$ en el estado elegido y qué parte de la rejilla es material.
2. Localizar la **cresta** de la banda. Un isocontorno da los dos bordes de la banda, no su eje; por eso se buscan máximos transversales ([Ziaei-Rad y coautores, 2016](10-referencias.md#ziaeirad2016)). En una malla de cuadriláteros no estructurada no hay una fila de nodos sobre la cresta: en el ligamento del ejemplo sólo hay un nodo sobre la línea de la grieta. El campo se reconstruye, en parches o en una rejilla regular que excluye los huecos, y los máximos se buscan a los dos lados de una normal estimada. Se fijan la escala de la reconstrucción y qué se hace en una meseta, donde el gradiente se anula.
3. Unir los puntos de cresta por aristas, sin cruzar huecos, y adelgazar la cresta antes de contar ramas: si no, una banda ancha da falsas bifurcaciones y dos bandas próximas se unen.
4. Quedarse con las componentes que nacen en el concentrador y ordenar sus puntos desde él. Las ramificaciones se guardan como candidatas distintas.
5. Simplificar **una sola vez** cada rama con el algoritmo de Ramer–Douglas–Peucker, con una tolerancia en unidades de longitud. Se conservan la raíz, los extremos y los vértices necesarios, y se comprueba que ningún tramo cruza un hueco, que la polilínea no se corta a sí misma y que XFEM puede representarla.
6. Parametrizar por longitud de arco $s$. Los prefijos se cortan después sobre esa misma polilínea: si se simplificara cada prefijo por separado, dejarían de estar anidados.

Un error geométrico pequeño en la simplificación no acota el error de las normales ni el de la longitud: una cuerda puede cortar una esquina y cambiar la tensión normal mínima. Por eso se informa de cuánto cambian el arco, el ángulo inicial y $t_{CC}$ con la tolerancia de simplificación.

Reglas para los casos que no son una banda única que nace en el concentrador:

| Situación | Regla |
|---|---|
| Umbral | Sólo cuentan como banda los puntos con $d\ge d_{min}$. Valor de partida, 0.5; es uno de los parámetros de la sensibilidad del paso 6. En AT2 hay daño en todo el modelo: sin umbral no hay banda |
| Conectividad | Dos puntos de cresta se unen si los une una arista de la malla o de la rejilla. Cada componente conexa es una banda. Las más cortas que la longitud mínima se descartan y se anota cuántas |
| Banda sobre un borde de simetría | No es lo mismo que dos grietas reflejadas. Una grieta que yace sobre el borde necesita que la condición de simetría se libere en el tramo roto, o un modelo completo: dibujar la grieta sobre un borde que sigue sujeto no la abre. En el medio modelo cortado a lo largo de la grieta se libera la mitad de la energía y se paga la mitad de la fractura. No es el caso del ejemplo, cuyo borde de simetría es $x=0$ y cuya grieta va por $y=0$ |
| Ramas simétricas | Si el modelo de FFMcracking ya impone la simetría, las ramas simétricas son la misma candidata y se conserva una. Si no la impone, se evalúan una rama sola y el par, como en «una grieta o varias» de la [Fase 2](04-fase2-generalizacion.md), apartado 4.3 |
| Bifurcaciones | Un punto de la cresta adelgazada con tres o más vecinos es una bifurcación. Cada camino desde la raíz hasta un extremo es una candidata distinta: son alternativas, no una grieta ramificada. Dos ramas que avanzan a la vez piden una evaluación conjunta, con el tronco contado una sola vez, y XFEM no admite más de una grieta por elemento: no se promete. Si salen demasiadas candidatas se conservan las más largas y se anota el recorte |
| Iniciación interior | Una banda que no toca el contorno no tiene raíz en el concentrador. Primera opción: avanzar la carga hasta que lo toque, dentro del control máximo. Si no lo hace es una grieta interior con dos puntas. El punto de mayor daño no sirve de raíz cuando la banda está saturada, porque lo comparten muchos nodos: se usa el primer estado en que la banda se localiza y se ensayan varios orígenes. Que los dos brazos crezcan por igual es una restricción opcional, no un hecho |

Todas se programan con `numpy` y se prueban con campos sintéticos en F4-T4.

En el nivel Mínimo sólo se usa el arranque de la banda: da el punto de inicio y la dirección, y con ellos se genera la candidata recta que FFMcracking ya admite. La dirección inicial se define como la de la recta que mejor ajusta la cresta entre la raíz y la longitud de arco fijada por el argumento `fit_arc_length` (propuesta por defecto: `PATH_MIN_LENGTH`, p. ej. 0.5 mm en la interpretación del plan, siempre $\ge 5h$; se informa junto con el ángulo). No es el primer tramo de la simplificación, que cambia con la tolerancia.

**Paso 4. Familias de candidatas.** Tres, que se evalúan y se informan por separado: las rectas de las fases anteriores, la trayectoria de tensiones principales y los prefijos $\Gamma(s)$ de la polilínea de *phase field*. Después se informa su unión.

**Paso 5. Criterio acoplado sobre cada familia.** Con las herramientas de las fases 1 y 2:

- $t_{SC}(s)$: tensiones del modelo intacto a lo largo de la polilínea, con la normal de cada tramo. En los quiebros **interiores** del prefijo $\Gamma(s)$ se usan las dos normales, la del tramo que llega y la del que sale (si $\Gamma(s)$ termina justo en un vértice, sólo cuenta la normal entrante hasta que $s$ supera el vértice, manteniendo la monotonicidad por anidamiento).
- $t_{EC}(s)$: grieta XFEM de varios tramos hasta la longitud $s$.
- Mínimo sobre $s$ con `minimize_cc`.

Tres cuidados propios de las trayectorias curvas:

- **Una sola ley para todas las candidatas.** Cada comparación usa la misma variante de `STRESS_CRITERION` y la misma tenacidad en todas las candidatas, rectas incluidas. Cambiar de la variante normal a la combinada cuando un tramo tiene mucho cortante rompería la comparación, porque ya no se minimizaría un mismo criterio, y podría hacer bajar $t_{SC}$ al alargar el prefijo. Si hay datos para la variante combinada, que necesita $\tau_c$, la comparación se repite entera con ella, aparte.
- **El cortante se informa, no decide.** Se registra el cortante $\sigma_{nt}$ del modelo intacto a lo largo de cada candidata, junto a la tensión normal, distinguiendo los tramos en tracción, los de tensión normal casi nula y los comprimidos. Es un indicador: no es un reparto de la energía en modos, y un cociente $\lvert\sigma_{nt}\rvert/\sigma_{nn}$ no está definido donde la tensión normal se anula. Usar la tenacidad de modo I para toda la energía en modo mixto es una hipótesis, y se declara.
- **$t_{SC}(s)$ no decreciente.** La estrategia `'crossing'` lo necesita. Con los criterios puntuales (`'point'` y `'quadratic'`, minimizando en el interior de cada tramo en este último) se cumple por construcción: los prefijos están anidados y la condición se exige en todos sus puntos. Con el criterio promediado (`'average'`) no está garantizado. Se comprueba sobre el perfil discreto antes de aplicar `'crossing'`. Si falla con `'average'`, se usa la estrategia de respaldo; si ocurre con `'point'` o `'quadratic'`, indica un error en las normales, en el muestreo o en la simplificación.

Si el mínimo sobre $s$ cae en el extremo de la polilínea extraída, el resultado se informa como «familia truncada»: la banda era demasiado corta para contener el salto.

**Paso 6. Sensibilidad.** Se repiten los pasos 1 a 5 cambiando $\ell$, el tamaño de elemento, el umbral de extracción, la tolerancia de simplificación y el estado de carga del que se extrae. Son dos estudios distintos. Cambiar el tamaño de elemento con $\ell$ fija mide el error numérico. Cambiar $\ell$ en AT1 o AT2 cambia el modelo, porque cambia su resistencia. Por cada ejecución se informan la carga, el salto, el ángulo inicial y la distancia entre trayectorias sobre un arco común: una carga casi constante no demuestra que la forma sea estable. Si no hay un rango en el que el resultado deje de cambiar, ése es el resultado.

**Paso 7. Comparar.** Trayectoria de *phase field* frente a trayectoria de tensiones principales. Carga de pico de *phase field* frente a $t_c$ del criterio acoplado, con la misma definición de carga en los dos modelos: total o por unidad de espesor.

```text
resolver una vez el modelo intacto
ley ← una variante de STRESS_CRITERION y una tenacidad, las mismas para todas las candidatas

familias_base ← { rectas, trayectoria de tensiones principales }
para cada trayectoria Γ de familias_base:
    t_SC(s) ← perfil de tensiones del modelo intacto sobre Γ, con registro de σ_nt junto a σ_nn
    si t_SC(s) decrece: si criterio in ('point', 'quadratic') → error; si no → usar respaldo en minimize_cc
    (s*, t*, motivo) ← minimize_cc sobre s (RE en tolerancia de cero → t_EC = inf; RE < -tol → error)
    marcar «sin candidato finito» si no hay ninguno finito, o «familia truncada» si s* es el extremo de Γ

para cada (ℓ, tamaño h, separación de energía) del estudio:
    historia_pf ← resolver phase field una sola vez (comprobar convergencia y guardar modelo, malla y residuos)
    para cada (estado de carga, umbral, tolerancia) extraído de historia_pf:
        polilíneas ← extraer cresta y simplificar una vez por rama
        para cada trayectoria Γ de los prefijos de polilíneas:
            t_SC(s) ← perfil del modelo intacto sobre Γ (con σ_nt junto a σ_nn)
            si t_SC(s) decrece: si criterio in ('point', 'quadratic') → error; si no → usar respaldo en minimize_cc
            (s*, t*, motivo) ← minimize_cc sobre s con XFEM de varios tramos
            marcar «sin candidato finito» si procede, o «familia truncada» si s* es el extremo de Γ
        informar para esta combinación: la mejor de cada familia (incluidas familias_base), la mejor de la unión y cuál gana

al final, y aparte: la mejor candidata entre todas las combinaciones y la sensibilidad de carga, salto, ángulo inicial y trayectoria
```

La unión de todas las ejecuciones se presenta al final y no como ensayo de sensibilidad: la mejor candidata de una ejecución taparía lo que ocurre en las demás.

## 8. Implementación de *phase field*

### 8.1 Decisión según el entorno

```mermaid
flowchart TD
    A{"¿Hay compilador Fortran<br/>enlazado con Abaqus?<br/>(F4-T1)"} -->|"sí"| B["Vía Abaqus:<br/>subrutina UMAT con analogía térmica"]
    A -->|"no"| C{"¿Se puede instalar FEniCSx<br/>con WSL o Docker?"}
    C -->|"sí"| D["Vía externa:<br/>phase field en FEniCSx,<br/>intercambio por archivo"]
    C -->|"no"| E["Sólo estrategia E:<br/>tensiones principales<br/>(alcance reducido, a acordar con Israel)"]
    B --> F["Extracción y criterio acoplado<br/>en FFMcracking"]
    D --> F
    E --> F
```

### 8.2 Vía Abaqus

| Implementación | Subrutinas | Modelos | Observación |
|---|---|---|---|
| [Navidtehrani, Betegón y Martínez-Pañeda (2021)](10-referencias.md#navidtehrani2021) | Sólo `UMAT`. El campo de fase se resuelve como una temperatura en un análisis acoplado | AT1, AT2, PF-CZM | **Propuesta.** Elementos estándar y visualización directa en Abaqus/CAE. Código público con licencia BSD |
| [Molnár y Gravouil (2017)](10-referencias.md#molnar2017) | `UEL`, escalonado | AT2 | Requiere definir la malla con elementos de usuario |
| [Wu y Huang (2020)](10-referencias.md#wu2020) | `UEL` y `UMAT` con `HETVAL` | AT1, AT2, PF-CZM | Código para investigación; última actualización en 2019 |
| [Seleš y coautores (2019)](10-referencias.md#seles2019) | `UEL` y `UMAT`, tres capas | AT2 | Control de residuo en el esquema escalonado |

Para usar la primera con la malla del ejemplo:

1. Conservar nodos, conectividad, conjuntos y condiciones de contorno.
2. Cambiar el tipo de elemento de `CPS4R` a uno acoplado temperatura–desplazamiento, como `CPS4T`.
3. Definir el material de usuario, las variables de estado y el análisis acoplado.
4. Comparar la respuesta sin daño con la del modelo intacto. `CPS4R` y `CPS4T` no integran igual.

Advertencias del dosier [R9](anexos/investigacion/R9-phase-field-implementacion.md). El 8 de diciembre se volvió a leer el código descargado (`UMATs.f` y `UMATg.f`) sin ejecutarlo: las observaciones originales se confirman y en `UMATg.f` aparece además un defecto grave en las separaciones de energía en tensión plana ([Anexo C](anexos/C-revisiones-8-diciembre.md)).

| Archivo | Observación (leída en el código, no ejecutada) | Consecuencia |
|---|---|---|
| `UMATs.f`, líneas 40 a 48 | Monta la matriz elástica dando a las tres primeras componentes el tratamiento de tensiones normales, sin mirar cuántas lo son. El cortante empieza en la cuarta | No vale tal cual para `CPS4T`, donde sólo hay tres componentes y la tercera es el cortante |
| `UMATg.f`, `KDriFor` (separaciones de energía, líneas 273 a 295) | Tanto Amor (`kflagD=1`) como Miehe (`kflagD=2`) llaman a `SPRINC` sobre las 3 componentes de `CPS4T` fijando $\varepsilon_{33}=0$ (en lugar de $-\tfrac{\nu}{1-\nu}(\varepsilon_{11}+\varepsilon_{22})$) y usan constantes 3D/deformación plana (`bk` y $\lambda$, líneas 139–140 y 294). Falla en tensión plana **incluso en modo híbrido (`kflagH=1`)**, sobreestimando la energía impulsora (sin daño, $\nu=0.33$): tracción uniaxial **Amor $+16.1\,\%$, Miehe $+29.1\,\%$**; equibiaxial **Amor $+48.2\,\%$, Miehe $+96.1\,\%$**; cortante puro sin error | Sólo `kflagD=0, kflagH=1` (sin separación, líneas 153–158 y 298–301) es correcta en tensión plana. Antes de habilitar separaciones en F4-T6 o F4-T7 hay que corregir `KDriFor` y validarlas en uniaxial, equibiaxial y compresión |
| `UMATg.f`, modo anisótropo `kflagH=2` (líneas 53, 57, 161–163, 178–184, 256) | `kddsdde` usa $\lambda$ 3D, recorta 3 de 6 componentes perdiendo el cortante, y llama a `KStiffMat` (línea 53) **antes** de actualizar `stran = stran + dstran` (línea 57) | No usar `kflagH=2` sin corregir las líneas 53, 178–184 y 256 |
| `UMATg.f`, variante PF-CZM, línea 308 | Eleva al cuadrado la mayor tensión principal sin tomar su parte positiva | Daño espurio con las tres tensiones principales a compresión |
| Los dos, líneas 65 y 84 | La opción llamada escalonada usa la historia del incremento anterior: es una sola pasada por incremento | El resultado depende del tamaño del incremento |

Los cuatro modelos de ejemplo que acompañan al código usan `CPE4T`, de deformación plana. El ejemplo distribuido no valida, por tanto, la tensión plana que necesita este proyecto.

Para una primera comparación a tracción, se propone `UMATg.f` con AT2, **sin separación de energía (`kflagD=0, kflagH=1`)**, después de validar la tensión plana. **No se usa como caja negra**: se valida antes en los casos de F4-T3.

Por qué hace falta una subrutina. Con la historia $H$ fija, la ecuación del campo de fase de AT2 es $-G_c\,\ell\,\Delta d+\left(G_c/\ell+2H\right)d=2H$. Tiene un término de reacción: la «fuente» depende de la propia incógnita. Una conducción de calor estacionaria con fuente fija no lo reproduce, así que un análisis térmico nativo de Abaqus no basta. En el código, la subrutina devuelve esa fuente y su derivada respecto de la temperatura, que hace de daño: líneas 66 y 67 de `UMATs.f`. El análisis es estacionario, y el daño se lee como temperatura nodal, no en los puntos de integración, que guardan la historia.

Qué tiene que probar la validación. Una barra homogénea no basta: en ella el gradiente del daño es nulo, y el pico sale bien aunque el término de gradiente esté mal programado. Tampoco lo detecta que la banda salga recta por simetría. Hacen falta además un caso con cortante en tensión plana, una descarga, para ver que el daño no retrocede, y el perfil transversal descargado de una grieta recta, con su energía por unidad de longitud.

Requisitos: compilador Fortran y Visual Studio compatibles con Abaqus 2024, y licencia que permita subrutinas de usuario. Se comprueba con `abaqus verify -user_std` ([procedimiento de verificación](10-referencias.md#abaqusverify)). La variante con sólo `UMAT` necesita Abaqus 2020 o posterior; para versiones anteriores sus autores proponen añadir `HETVAL`.

### 8.3 Vía externa

| Código | Base | Licencia | Observación |
|---|---|---|---|
| `newfrac/fenicsx-fracture` | FEniCSx | MIT | Ejemplo de minimización alternada con cotas de daño y tensión plana. De la red NEWFRAC, coordinada por la Universidad de Sevilla. El ejemplo usa $w(d)=d$, es decir, AT1: resolverlo no acredita el AT2 que pide F4-T3 |
| PhaseFieldX | FEniCSx | MIT | Más completo. Hay que activar la irreversibilidad y verificar la tensión plana ([Castillón, 2025](10-referencias.md#castillon2025)) |
| GRADAM | FEniCS | MIT | Modelos anisótropos |
| `meshio` | — | MIT | Convierte la malla de Abaqus. No traslada materiales ni cargas |

Reglas de esta vía:

- El cálculo de *phase field* vive **fuera de `src/`**, como herramienta auxiliar. Puede usar SciPy, PETSc o lo que necesite.
- La librería sólo recibe un archivo con nodos, conectividad y campo, o directamente la polilínea.
- Se instala con WSL o Docker; FEniCSx no tiene instalación nativa cómoda en Windows.

### 8.4 Por qué no programarlo con `numpy`

La malla del ejemplo tiene 163 751 nodos, unos 327 000 grados de libertad de desplazamiento. Una sola matriz densa de ese tamaño ocuparía más de 800 GB. Un solver disperso propio es posible, pero la degradación de rigidez deja sistemas mal condicionados que piden precondicionadores. No compensa.

### 8.5 Qué entra en `src/`

`modPhaseField.py`, sólo con `numpy`:

| Función | Entrada | Salida |
|---|---|---|
| Generador por tensiones principales | Tensiones del modelo sin grieta | Polilínea |
| Lectura del campo de fase | ODB de Abaqus o archivo de la herramienta externa | Coordenadas sin deformar, conectividad ordenada, valores y qué es material |
| Extracción de la cresta | Lo anterior | Polilíneas ordenadas |
| Simplificación y parametrización | Polilínea | Tramos para `FFM_Crack` y longitud de arco |

El origen de la forma se elige con la bandera `PATH_GENERATOR` de [02](02-arquitectura-y-configuracion.md): `'user'` para la grieta dada por el usuario, como hoy; `'principal_stress'` para la estrategia E; `'phase_field'` para la estrategia A.

Cómo se configura la extracción:

| Parámetro | Dónde vive | Por qué |
|---|---|---|
| Umbral de daño de la banda, longitud mínima de una componente y tolerancia de la simplificación | Banderas `PATH_DAMAGE_THRESHOLD`, `PATH_MIN_LENGTH` y `PATH_SIMPLIFY_TOLERANCE` | Son decisiones de la extracción y forman parte del estudio de sensibilidad: quedan en la traza |
| Longitud de regularización $\ell$ | Dato del cálculo de *phase field*, no bandera de FFMcracking | La fija quien produce el campo. Se anota en la traza junto con el modelo usado |
| Ruta del archivo con el campo | Argumento de la función de lectura | Las rutas no son banderas |

La figura de la trayectoria sobre el modelo es otra ampliación de `modVisualization` ([02](02-arquitectura-y-configuracion.md), «Visualización»).

## 9. Plan paso a paso

```mermaid
flowchart LR
    T1["F4-T1<br/>Entorno y decisión"] --> T3["F4-T3<br/>Phase field de referencia"]
    T2["F4-T2<br/>Generador por tensiones principales"] --> T5["F4-T5<br/>Acoplamiento con el criterio"]
    T3 --> T4["F4-T4<br/>Extracción de la trayectoria"]
    T4 --> T5
    P["F2-T2 y F2-T3<br/>Grietas de varios tramos"] --> T5
    T5 --> T6["F4-T6<br/>Caso con trayectoria curva"]
    T6 --> T7["F4-T7<br/>Sensibilidad"]
    T7 --> T8["F4-T8<br/>Ampliaciones"]
    T5 --> T9["F4-T9<br/>Documentación"]
    T6 -.->|"si se aborda F4-T6"| T9
    T7 -.->|"si se aborda nivel Objetivo"| T9
```

Dos tareas tienen una parte de nivel Mínimo y otra de nivel Objetivo:

| Tarea | Nivel Mínimo | Nivel Objetivo |
|---|---|---|
| F4-T4 | Una sola banda que nace en el concentrador: punto de inicio y dirección inicial | Polilínea completa, con las reglas de simetría, bifurcación e iniciación interior |
| F4-T5 | Candidata recta con ese inicio y esa dirección, optimizada en longitud | Prefijos de la polilínea |

El hito H8 de [08](08-cronograma-hitos-y-riesgos.md) pide sólo la parte de nivel Mínimo.

### F4-T1. Entorno y decisión

| | |
|---|---|
| **Para qué** | Elegir la vía de implementación antes de invertir tiempo |
| **Pasos** | 1. `abaqus verify -user_std`. 2. Si falla, comprobar si se puede instalar el compilador. 3. Si no, probar FEniCSx con WSL o Docker. 4. Preguntar a Israel qué código de *phase field* usa el grupo |
| **Entregable** | Nota con la vía elegida |
| **Aceptación** | Vía viable identificada (`abaqus verify -user_std` o FEniCSx funcional) que resuelve un pequeño ejemplo de los autores |
| **Abaqus** | Sí: `abaqus verify -user_std` (adelantada a F0-T6) y, si se elige la vía Abaqus, un pequeño ejemplo de los autores mientras dure la licencia (o Edición de Aprendizaje si $\lt 1000$ nodos y admite subrutinas) |
| **Confirmación** | No |

Esta comprobación es barata. Se adelanta a la Fase 0, dentro de la campaña de cálculo de F0-T6, porque necesita la licencia de Abaqus ([02b](02b-fase0-correcciones.md)).

### F4-T2. Generador por tensiones principales

| | |
|---|---|
| **Para qué** | Primer resultado de la fase sin depender de *phase field* |
| **Pasos** | 1. Leer coordenadas nodales, conectividad y tensiones `ELEMENT_NODAL` del ODB sin grieta promediadas a nodos, construyendo con `numpy` puro un interpolador bilineal sobre malla no estructurada con índice espacial/rejilla (sin SciPy). 2. Punto de inicio: máximo de la tensión principal en los contornos admisibles dados mediante nombres de `nodeSets` del ODB (o lista explícita de aristas de contorno). 3. Integrar la curva perpendicular a la tensión principal máxima: interpolar el tensor antes de diagonalizarlo, orientar cada paso respecto del anterior y marcar la dirección como indeterminada donde las dos tensiones principales no se separen; detener al salir del material o al repetir trayectoria. 4. Simplificar a polilínea |
| **Entregable** | Función en `modPhaseField.py` y pruebas con campos analíticos |
| **Aceptación** | En la placa con taladro a tracción da la recta horizontal desde el ecuador. En el campo de Kirsch con la carga girada, la recta gira lo mismo: es una prueba de que el generador no depende de los ejes, no de que prediga una curva |
| **Abaqus** | Sí, para la lectura del ODB |
| **Confirmación** | No |

### F4-T3. *Phase field* de referencia

| | |
|---|---|
| **Para qué** | Tener un cálculo fiable antes de extraer nada de él |
| **Pasos** | 0. En vía Abaqus, usar `kflagD=0, kflagH=1` como referencia y corregir `KDriFor` antes de probar separaciones (apartado 8.2). En vía `newfrac/fenicsx-fracture`, adaptar primero $w(d)=d^2$ a AT2 o documentar/validar de forma coherente AT1 con $\ell=2.14$ mm en los pasos 1–4. 1. Barra a tracción sin separación: comprobar la resistencia de la fórmula del apartado 4.6. 2. Placa con taladro sin daño: comparar tensiones y reacción con el modelo intacto. 3. Cortante elástico en tensión plana, descarga y perfil transversal de una grieta recta. 4. Placa con taladro con AT2 y $\ell=0.6$ mm (bajo unidades de [00](00-contexto-y-alcance.md), $R=1$ mm; propuesta `PATH_MIN_LENGTH = 0.5` mm): curva carga–desplazamiento y banda de daño con captura del paso 2 del apartado 7 |
| **Entregable** | Archivos `.inp` de prueba (barra homogénea, cortante/descarga y placa con taladro adaptada a `CPS4T` en vía Abaqus), modelo, curva y campo de daño. Nota con la ley, la reducción plana, la irreversibilidad y las condiciones de contorno del daño que usa la vía elegida |
| **Aceptación** | Propuestas: resistencia de la barra dentro del 5 % de la fórmula (con su módulo axial); respuesta sin daño y cortante elástico en tensión plana dentro del 1 % del modelo intacto; daño no decreciente en descarga (salvo redondeo); energía por unidad de longitud de la grieta recta dentro del 5 % de $G_c(1+h/(c_w\ell))$; banda horizontal simétrica (desviación $\lt h$). Si la variante no supera estas comprobaciones, se cambia o corrige la vía |
| **Abaqus** | Sí, o FEniCSx según F4-T1 |
| **Confirmación** | No |

### F4-T4. Extracción de la trayectoria

| | |
|---|---|
| **Para qué** | Pasar del campo a una línea |
| **Pasos** | Los del paso 3 del apartado 7. Nivel Mínimo: una banda que nace en el concentrador, su punto de inicio y su dirección inicial ajustada sobre `fit_arc_length` (por defecto `PATH_MIN_LENGTH`, $\ge 5h$). Nivel Objetivo: polilínea completa y reglas de simetría, bifurcación e iniciación interior |
| **Entregable** | Funciones de extracción y pruebas con campos sintéticos como el de la figura |
| **Aceptación** | En un campo sintético recupera la curva con error menor que el tamaño de elemento, también cuando la curva pasa entre nodos. Dos bandas próximas no se unen, una meseta no produce ramas falsas y la cresta no cruza un hueco. En la placa con taladro da la recta horizontal. Para el nivel Objetivo: en campos sintéticos con una bifurcación, con dos ramas simétricas y con una banda interior devuelve las candidatas esperadas |
| **Abaqus** | No para las pruebas; sí para leer el campo real |
| **Confirmación** | No |

### F4-T5. Acoplamiento con el criterio

La evaluación de candidatas comparte la extracción de nodos físicos de F0-T4 y el registro de geometrías auxiliares de F2-T2. Para iniciación desde el estado intacto se usa la referencia de Fase 2. Si se amplía al avance desde una grieta consolidada, se aplica primero la comprobación entre estados de [F3-T1](05-fase3-crecimiento-de-grieta.md#f3-t1-estado-de-referencia-con-grieta).

| | |
|---|---|
| **Para qué** | El resultado de la fase |
| **Pasos** | **Nivel Mínimo (H8):** 1a. Candidata recta de F4-T4 (`inicio`, `dir`) optimizada en longitud con `minimize_cc`. 2a. Polilínea de tensiones principales (F4-T2) mediante `FFM_Crack` de varios tramos y F2-T3. **Nivel Objetivo (H9):** 1b. Polilínea completa de *phase field* a `FFM_Crack`. 2b. Perfil de tensiones en longitud de arco, comprobación de monotonicidad de $t_{SC}(s)$ y registro de $\sigma_{nt}$ junto a $\sigma_{nn}$ (distinguiendo tracción, tensión normal casi nula y compresión, sin cociente $\lvert\sigma_{nt}\rvert/\sigma_{nn}$). 3b. `minimize_cc` sobre la longitud de arco evaluando cada familia por separado y después su unión (con las rectas dentro) |
| **Entregable** | Ejemplo completo en la placa con taladro |
| **Aceptación** | **Nivel Mínimo:** la candidata recta desde F4-T4 y la trayectoria de tensiones principales recuperan por separado inicio, dirección, carga y salto de la Fase 1. **Nivel Objetivo:** los prefijos de la polilínea completa de *phase field* **por sí solos** contienen el salto y recuperan carga y salto de la Fase 1 (la unión no demuestra nada por incluir las rectas). Se informa qué familia gana |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F4-T6. Caso con trayectoria curva

| | |
|---|---|
| **Para qué** | Demostrar que se predice una forma que no se conocía de antemano |
| **Pasos** | 1. Un caso con asimetría real y trayectoria publicada, como la placa con entalla y taladro excéntrico (Ambati y coautores, 2015: falta fijar $\sigma_c$ desde la fuente primaria o referencia experimental del mortero antes de ejecutar el criterio acoplado; apartado 10). Girar la carga sobre la placa con taladro no sirve: en una placa grande sólo gira la solución recta, y el modelo del ejemplo, con simetría en $x=0$, no admite una tracción oblicua. Si el caso tiene una grieta previa, se modela como tal. 2. Flujo completo |
| **Entregable** | Archivo `.inp` de prueba del caso (placa con entalla y taladro excéntrico), script de ejemplo, figura de la trayectoria y carga crítica |
| **Aceptación** | El mínimo sobre la unión de candidatas curvas y rectas no supera al de las rectas solas: debe cumplirse siempre y sirve para comprobar la implementación. Se informa de si la candidata curva mejora a la mejor recta y en cuánto; puede no hacerlo. La trayectoria se compara con la publicada para ese caso |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F4-T7. Sensibilidad

| | |
|---|---|
| **Para qué** | Saber cuánto depende el resultado de las decisiones de *phase field* |
| **Pasos** | Declarar **antes de ejecutar**: extremos del rango de $\ell$ y al menos tres valores (en la malla actual $\ell\ge 0.483$ mm salvo remallado), malla resuelta $h$ para cada $\ell$, una tolerancia única (propuesta 2–5 %) y el denominador de cambio relativo. Exigir `KDriFor` corregida y validada antes de activar separaciones en tensión plana. Variar además $h$ a $\ell$ fija, umbral, tolerancia de simplificación y estado de carga, midiendo carga, salto, ángulo inicial y distancia entre trayectorias |
| **Entregable** | Tabla y figura de sensibilidad, con el resultado de cada familia por separado |
| **Aceptación** | Se juzga la hipótesis HI6(b) sobre **todo el rango predeclarado** con la familia extraída de *phase field* sola: si $t_c$ permanece dentro de la tolerancia relativa predeclarada en todo el rango se informa así, y en caso contrario se declara que no existe tal rango (cualquier subintervalo más estrecho hallado a posteriori es sólo exploratorio). El cambio de distancia entre trayectorias y del ángulo inicial se informa por separado |
| **Abaqus** | Sí |

### F4-T8. Ampliaciones

| Contenido | Condición |
|---|---|
| Comparar cargas de *phase field* y criterio acoplado, y calibrar $\ell$ | Que el cálculo de F4-T3 sea fiable hasta el pico |
| *Phase field* local | Que el coste global sea el obstáculo |
| FFM inicia y *phase field* propaga. Hay que evitar pagar la fractura dos veces: una grieta difusa de longitud $l_c$ no tiene exactamente la energía $G_c\,l_c$, sobre todo si $\ell$ no es pequeña frente a ella. Se construye la pregrieta difusa, se equilibra a $t_c$ sin dejar que se cure y se anotan la reacción y las energías de partida; la propagación se cuenta desde ese estado | Que la Fase 3 esté cerrada |
| PF-CZM | Que la sensibilidad a $\ell$ de AT2 resulte excesiva |

### F4-T9. Documentación

Página nueva de la wiki sobre predicción de forma, en ambos idiomas, guía del ejemplo, README y `AGENTS.md`.

## 10. Validación

| Prueba | Referencia | Criterio |
|---|---|---|
| Barra homogénea | Fórmulas del apartado 4.6 | Resistencia dentro del 5 % |
| Cortante en tensión plana, descarga y perfil de una grieta recta | Solución elástica, irreversibilidad y perfil del apartado 4.3 | Cortante dentro del 1 %, daño no decreciente en descarga, energía dentro del 5 % de $G_c(1+h/(c_w\ell))$ y banda $\lt h$ (propuestas de F4-T3) |
| Modelo sin daño | Modelo intacto de FFMcracking | Tensiones y reacción dentro del 1 % |
| Placa con taladro, simetría | La trayectoria debe ser la recta horizontal | Desviación menor que un elemento |
| Mismo caso, resultado final | Fase 1 | Carga crítica dentro del 1 % y salto dentro de la resolución de malla de la Fase 1, con la familia de *phase field* sola (propuestas) |
| Generador por tensiones principales | Campo de Kirsch | Trayectoria analítica |
| Extracción | Campo sintético de curva conocida | Error menor que un elemento |
| Entalla con taladro excéntrico | [Ambati y coautores (2015)](10-referencias.md#ambati2015): geometría y parámetros confirmados en reproducciones abiertas ([Navidtehrani y coautores, 2021](10-referencias.md#navidtehrani2021) y manual COMSOL 6.3, leídos por un asistente): placa de mortero de $65 \times 120$ mm, entalla de 10 mm a 65 mm desde la base, taladro $R=10$ mm centrado en $(36.5,\ 51)$ mm, dos taladros de pasador $\varnothing 10$ mm en $(20,\ 20)$ y $(20,\ 100)$ mm; $\lambda=1.94$, $\mu=2.45$ kN/mm², $G_c=2.28\times 10^{-3}$ kN/mm (2.28 N/mm). Primera grieta entalla $\to$ taladro; segunda desde el borde derecho del taladro al borde derecho de la placa. Faltan por obtener en la fuente primaria o experimental del mortero $\sigma_c$ (necesaria para `FFM_Material` y $t_{SC}$ en F4-T6) y los valores propios de $h$ y $\ell$ ($\ell=0.25$ mm, $h\le\ell/5$ son de Navidtehrani y coautores) | Coherencia cualitativa de la trayectoria. El caso tiene una entalla, que se modela como tal |
| PMMA con taladros y entallas | Ensayos de [Cavuoto y coautores (2022)](10-referencias.md#cavuoto2022) | Comparación de trayectorias |
| Convergencia de malla a $\ell$ fija y sensibilidad a $\ell$ | Estudio de F4-T7 | Convergencia numérica: cambio de $t_c \lt 2\text{–}5\,\%$ y trayectoria estable al refinar $h$ con $\ell$ fija. Sensibilidad a $\ell$ (HI6(b)): cambio relativo de $t_c$ dentro de la tolerancia predeclarada en todo el rango predeclarado con la familia *phase field* sola (o declarar ausencia de rango; subintervalos posteriores sólo exploratorios); distancia de trayectorias y ángulo inicial informados aparte |

Los criterios son propuestas a acordar con Israel.

## 11. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| No hay compilador Fortran | La vía Abaqus no es posible | Vía externa. Si tampoco es posible, alcance reducido a la estrategia E, que hay que acordar con Israel. Se decide en F4-T1 |
| $\ell$ no es pequeña frente al concentrador | La trayectoria depende de $\ell$ | Es el objeto de F4-T7. PF-CZM como alternativa |
| Coste del cálculo no lineal | Tiempos largos | Parar al tener la banda; malla refinada sólo en la zona; modelo local como ampliación |
| La extracción es ambigua en bandas anchas o ramificadas | Varias trayectorias posibles | Guardarlas todas como candidatas. El criterio acoplado elige |
| La trayectoria incluye la propagación posterior al inicio | La candidata puede no ser la del salto | Evaluar prefijos; añadir siempre las rectas; comparar estados de carga |
| Trayectoria en un tramo inestable | Un cálculo cuasiestático puede no ser representativo, y la banda puede cruzar el ligamento en un solo incremento | Regla de captura del paso 2 del apartado 7; declarar la limitación; contrastar con la estrategia E |
| El código de terceros tiene defectos en tensión plana | Resultados erróneos sin aviso | Validación previa de F4-T3 |
| El alcance desborda el TFM | La fase no se cierra | La estrategia E y la dirección inicial bastan para el nivel Mínimo |

## 12. Preguntas para Israel

1. ¿Qué formulación de *phase field* se vio en la tutoría: AT1, AT2 o PF-CZM? ¿Con qué separación de energía?
2. ¿Hay un código del grupo, por ejemplo de J. Reinoso, que convenga usar en lugar de uno público?
3. ¿Se conoce algún trabajo que ya use *phase field* para proponer la trayectoria y el criterio acoplado para la carga? De ello depende cómo presentar la aportación.
4. ¿Se dispone de compilador Fortran en los equipos del departamento, por si no lo hay en el de Manuel?
5. ¿Qué caso con trayectoria curva tiene más interés: carga inclinada, taladro excéntrico o alguno con datos del grupo?
6. ¿Basta con *phase field* cuasiestático, sabiendo que la propagación tras el salto es inestable?

## 13. Referencias de esta fase

Enfoque variacional: [Francfort y Marigo (1998)](10-referencias.md#francfort1998) · [Ambrosio y Tortorelli (1990)](10-referencias.md#ambrosio1990) · [Bourdin, Francfort y Marigo (2000)](10-referencias.md#bourdin2000) · [Bourdin, Francfort y Marigo (2008)](10-referencias.md#bourdin2008) · [Pham y coautores (2011)](10-referencias.md#pham2011)

Formulaciones y resolución: [Miehe, Welschinger y Hofacker (2010)](10-referencias.md#miehe2010a) · [Miehe, Hofacker y Welschinger (2010)](10-referencias.md#miehe2010b) · [Amor, Marigo y Maurini (2009)](10-referencias.md#amor2009) · [Ambati y coautores (2015)](10-referencias.md#ambati2015) · [Kristensen y Martínez-Pañeda (2020)](10-referencias.md#kristensen2020)

Nucleación y longitud interna: [Tanné y coautores (2018)](10-referencias.md#tanne2018) · [Kumar y coautores (2020)](10-referencias.md#kumar2020) · [Lopez-Pamies y coautores (2025)](10-referencias.md#lopezpamies2025) · [De Lorenzis y Maurini (2022)](10-referencias.md#delorenzis2022) · [Wu (2017)](10-referencias.md#wu2017) · [Wu y Nguyen (2018)](10-referencias.md#wu2018)

*Phase field* y criterio acoplado: [Molnár y coautores (2020)](10-referencias.md#molnar2020) · [Doitrand y coautores (2023)](10-referencias.md#doitrand2023) · [Doitrand y Molnár (2026)](10-referencias.md#doitrand2026) · [Molnár y coautores (2025)](10-referencias.md#molnar2025) · [Li y Leguillon (2018)](10-referencias.md#li2018) · [Li y coautores (2019)](10-referencias.md#li2019) · [Jiménez-Alfaro y coautores (2022)](10-referencias.md#jimenezalfaro2022) · [Jiménez-Alfaro y coautores (2025)](10-referencias.md#jimenezalfaro2025) · [Reinoso y coautores (2017)](10-referencias.md#reinoso2017) · [Cavuoto y coautores (2022)](10-referencias.md#cavuoto2022) · [Chao Correas y coautores (2024)](10-referencias.md#chaocorreas2024)

Grupo de Sevilla en *phase field*: [Guillén-Hernández y coautores (2019)](10-referencias.md#guillen2019) · [Guillén-Hernández y coautores (2020)](10-referencias.md#guillen2020) · [Paggi y Reinoso (2017)](10-referencias.md#paggi2017) · [Sangaletti y García (2022)](10-referencias.md#sangaletti2022)

Implementaciones: [Navidtehrani y coautores (2021)](10-referencias.md#navidtehrani2021) · [Navidtehrani y coautores (2021b)](10-referencias.md#navidtehrani2021b) · [Molnár y Gravouil (2017)](10-referencias.md#molnar2017) · [Wu y Huang (2020)](10-referencias.md#wu2020) · [Seleš y coautores (2019)](10-referencias.md#seles2019) · [Castillón (2025)](10-referencias.md#castillon2025)

Extracción de trayectorias e híbridos: [Ziaei-Rad y coautores (2016)](10-referencias.md#ziaeirad2016) · [Giovanardi y coautores (2017)](10-referencias.md#giovanardi2017) · [Geelen y coautores (2018)](10-referencias.md#geelen2018) · [Muixí y coautores (2021)](10-referencias.md#muixi2021) · [Doitrand y Leguillon (2018)](10-referencias.md#doitrand2018)

Dosieres: [R8](anexos/investigacion/R8-phase-field-teoria.md) · [R9](anexos/investigacion/R9-phase-field-implementacion.md) · [R4](anexos/investigacion/R4-abaqus-capacidades.md) · [R1](anexos/investigacion/R1-grupo-us.md)
