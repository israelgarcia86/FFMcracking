# 05. Fase 3 — Crecimiento de la grieta

[← Índice del plan](README.md) · Anterior: [04 Fase 2](04-fase2-generalizacion.md) · Siguiente: [06 Fase 4 →](06-fase4-phase-field.md)

Punto 3 de la hoja de ruta: *estudiar el avance de la grieta una vez generada usando los recursos existentes en Abaqus*. Este documento responde a dos preguntas: qué teoría se usa y qué se programa frente a qué se reutiliza.

## 1. Respuesta corta

| Pregunta | Respuesta |
|---|---|
| **¿Qué teoría?** | La propia Mecánica de la Fractura Finita. Tras el salto se compara la tasa de liberación de energía en la punta con la tenacidad. Si la grieta sigue, cada avance se evalúa con el **criterio acoplado aplicado a una grieta existente**, que en el límite de avance pequeño es el criterio de Griffith. Como regla alternativa para los tramos inestables se compara el **principio de mínima energía total sujeto a una condición de tensión** (PMTE-SC), desarrollado en el grupo de Sevilla |
| **¿Se programa?** | Sí. El bucle de crecimiento se programa sobre FFMcracking: estado de referencia con la grieta actual, incremento candidato, selección y consolidación. El apartado 6 lo explica paso a paso |
| **¿Qué se reutiliza de Abaqus?** | XFEM para resolver cada estado con grieta sin remallar, como hasta ahora. Y la propagación propia de Abaqus (XFEM con VCCT y XFEM con segmentos cohesivos) como **comparación independiente**, no como implementación del criterio |
| **¿Y librerías de Python?** | No se adopta ninguna. No hay una que haga propagación con el criterio acoplado y funcione dentro del Python de Abaqus con sólo `numpy`. Apartado 5.3 |

## 2. Objetivo y entregables

| Entregable | Nivel |
|---|---|
| Diagnóstico de estabilidad tras la iniciación, incluido en todo resultado | Mínimo |
| Bucle de crecimiento en dirección fija, con historia carga–longitud y detección de parada o rotura | Mínimo |
| Validación con la grieta central de Griffith, la viga doble en voladizo y la placa con taladro | Mínimo |
| Comparación con XFEM-VCCT de Abaqus partiendo de la grieta de iniciación | Objetivo |
| Regla PMTE-SC en los tramos inestables y comparación con la regla local | Objetivo |
| Selección de la dirección y un caso de trayectoria curva | Objetivo |
| Comparación con XFEM cohesivo de Abaqus | Ampliación |
| Resultados guardados en un ODB (issue #6) | Ampliación |

## 3. Punto de partida

| Elemento | Estado |
|---|---|
| README | Anuncia el análisis de propagación «siguiendo el criterio acoplado» |
| Issue #5 | Tareas: grieta de varios segmentos con XFEM, ampliar `FFM_Crack`, dar un punto y una dirección y calcular la progresión, ejemplo y verificación |
| Rama `origin/5-calculate-advancing-cracks` | `FFM_Crack` distingue grieta actual y grieta añadida y tiene un método que sólo añade segmentos (`consolidade_crack_extension`). `generate_crack` dibuja todos los segmentos. Falta lo esencial: el estado de referencia sigue siendo el modelo **sin grieta**, y varias funciones siguen usando la definición antigua. Además, tal como está no se puede importar: en Python 3 fallan antes al compilar las importaciones con asterisco dentro de funciones (`SyntaxError`) y `FFM_Crack` da `NameError` al evaluarse aislada ([04](04-fase2-generalizacion.md), apartado 9.2) |
| Artículo de referencia | Cita la «continuación de la propagación» como desarrollo futuro |
| Grupo de Sevilla | Implementaciones del PMTE-SC en Abaqus con muelles de interfase y subrutinas de usuario |
| Placa con taladro | El modelo semianalítico da $t_c^2\,G(l_c)/G_c=1.46$: tras el salto la grieta sigue |

## 4. Teoría

### Qué ocurre una vez aparece la grieta y qué calcula el programa

Cuando las Fases 1 y 2 terminan, el programa ha predicho el **salto inicial**: aparece una grieta finita $\Gamma$ de longitud $l_c$ a un factor de carga $t_c$. A partir de ese instante, la placa ya no está intacta y `modGrowth.py` entra en escena para responder a una pregunta muy concreta: **¿la grieta recién nacida se queda quieta o sigue avanzando, y cómo evoluciona la carga necesaria hasta la rotura o parada?**

En cada paso, el programa hace cuatro operaciones bien separadas:

1. **Diagnóstico de estabilidad inmediata tras el salto.** A la carga $t_c$, el programa estima la tasa diferencial de liberación de energía en la nueva punta, $G(l_c)$, y comprueba si $t_c^2 G(l_c)$ supera, iguala o queda por debajo de la tenacidad $G_c$. Si la supera (caso habitual en la placa con taladro), la punta nace **sobrecrítica**: a esa misma carga sobra energía para seguir rompiendo.
2. **Cambio de estado de referencia en Abaqus.** La grieta recién iniciada $\Gamma$ deja de ser una candidata y pasa a ser la **nueva referencia consolidada** (Estado 1), sustituyendo al modelo «sin grieta». Para estudiar si puede avanzar un tramo nuevo $\delta\Gamma$ de longitud $\Delta a$ y dirección $\theta$, Abaqus resuelve estados candidatos (Estado 2) con la grieta acumulada $\Gamma \cup \delta\Gamma$ sobre la **misma malla XFEM** y sin remallar.
3. **Evaluación incremental de tensión y energía en Python.**
   - *Criterio tensional*: el programa lee una sola vez las tensiones $\sigma_{nn}^{\Gamma}(x)$ por delante de la punta en el Estado 1 (excluyendo $d_{\mathrm{ex}} \approx 2h$ donde la punta XFEM no reproduce la singularidad) y obtiene $t_{SC}(\Delta a)$ para cualquier avance sin lanzar simulaciones extra.
   - *Criterio energético*: calcula la energía liberada $R_1(\Delta a)$ aplicando el teorema de Betti **entre los dos estados con grieta** (Estado 1 vs. Estado 2), cobra la energía disipada $\Delta R = G_c \Delta S$ únicamente sobre la superficie **nueva** $\delta\Gamma$ (para $\Delta a \ge \Delta a_{\min} \approx 3h$) y obtiene $t_{EC}(\Delta a) = \sqrt{G_c \Delta S / R_1}$.
   - *Dos umbrales*: compara el menor factor entre incrementos finitos ensayados ($t^\star$, hallado con `minimize_cc`) y el umbral diferencial de Griffith en la punta ($t_G = \sqrt{G_c/G}$).
4. **Avance, consolidación e historia completa $t(a)$.** Si a control fijo $t$ existe un avance admisible, la grieta crece sin subir la carga según la regla elegida (`'local'` paso a paso o `'min_energy'` / PMTE-SC en un solo salto) hasta encontrar parada; si no, el control $t$ sube hasta el primero de los dos umbrales ($\min(t^\star, t_G)$) para describir la rama estable de Griffith o un nuevo salto finito. El programa consolida el avance en $\Gamma$, registra control, reacción, energías y tipo de episodio, y repite hasta alcanzar un borde, agotar el ligamento o llegar al límite de carga/pasos.

#### ¿Por qué usar FFM incremental y no aplicar sólo Mecánica de la Fractura Clásica (LEFM)?

Una vez existe una grieta abierta $\Gamma$, la pregunta natural es por qué no abandonar FFM y pasar directamente a Griffith/LEFM clásica ($t^2 G = G_c$). La razón es que **FFM incremental no sustituye a Griffith: lo generaliza y resuelve cuatro limitaciones prácticas y físicas de LEFM**:

| Motivo | Qué pasa con LEFM clásica ($t^2 G = G_c$) | Qué resuelve el criterio acoplado incremental (FFM) |
|---|---|---|
| **1. Recupera Griffith automáticamente** | Sólo sabe predecir avance infinitesimal continuo cuando $G$ decrece con la longitud | Cuando $G_{\mathrm{inc}}(\Delta a)$ decrece con $\Delta a$, el mínimo cae en $\Delta a \to 0$ y reproduce exactamente $t^2 G = G_c$ (rama estable) |
| **2. Saltos finitos y reiniciación** | Falla si $G_{\mathrm{inc}}$ crece con $\Delta a$ o si la grieta atraviesa un taladro, interfase o cambio de material (donde la singularidad desaparece o no basta para decidir el tamaño del salto) | Predice de forma natural tanto crecimiento continuo como **nuevos saltos finitos** ($\Delta a^\star > 0$ con $t^\star < t_G$) y reiniciaciones en el mismo marco |
| **3. Tramos inestables a control fijo** | Tras una iniciación sobrecrítica ($t_c^2 G(l_c) > G_c$), sólo diagnostica «inestable» sin regla propia para elegir el avance o acotar la parada | Permite comparar la regla `'local'` (parada cuasiestática + cota de sobrepaso) y la regla PMTE-SC (`'min_energy'`) minimizando $\Delta\mathcal{E}(\Delta a)$ a control fijo |
| **4. Limitación de Abaqus XFEM en 2D** | Exige $K_I, K_{II}$ o integral $J$, pero Abaqus **no ofrece integrales de contorno con XFEM en 2D** (sólo en 3D estacionario, apartado 4.5); remallar conformemente en cada paso rompería la automatización | El balance de Betti entre dos estados XFEM sí funciona en 2D sobre la misma malla, sin dependencias ni subrutinas, y se valida fuera del bucle con XFEM-VCCT y con mallas conformes de integral $J$ |

### 4.1 Qué pasa justo después del salto

A la carga de iniciación $t_c$ se compara la tasa diferencial $t_c^2\,G(l_c)$ en la nueva punta con la tenacidad $G_c$. Si el criterio energético se cumple con igualdad en el salto inicial, $t_c^2G_{inc}(l_c)=G_c$. Para una sola punta que puede prolongarse por la misma trayectoria y una rama energética derivable, la relación entre las tasas y la pendiente de $t_{EC}$ da

$$\frac{t_c^2\,G(l_c)}{G_c}=\frac{G(l_c)}{G_{inc}(l_c)}
=1-2l_c\,\frac{t'_{EC}(l_c)}{t_{EC}(l_c)}.$$

Así, si la rama energética baja en el cruce, la punta queda sobrecrítica. En un mínimo interior y suave de la rama energética, la pendiente es cero y la punta queda crítica. La derivación de la pendiente está en la Fase 1. [Fase 1, §5.1](03-fase1-optimizacion.md#51-qué-ofrece-la-física).

| Situación | Condición | Qué ocurre |
|---|---|---|
| Sobrecrítica | $t_c^2\,G(l_c)>G_c$ | Hay energía para que la punta avance sin aumentar la carga. Es el caso del mínimo en un cruce con pendiente energética negativa |
| Crítica y estable | $t_c^2\,G(l_c)=G_c$ y $G$ decrece con $a$, con el control fijado | La grieta se queda. Para avanzar hay que subir la carga: $t(a)=\sqrt{G_c/G(a)}$ |
| Crítica e inestable | $t_c^2\,G(l_c)=G_c$ y $G$ crece con $a$, con el control fijado | Cualquier perturbación la hace crecer |
| Subcrítica en esta dirección | $t_c^2\,G(l_c)\lt G_c$ | No avanza por ahí con esta carga. No excluye otro salto finito |
| Indeterminada | $G$ no se ha podido estimar con la resolución disponible | Se dice así |

> **Intuición rápida.** En la punta compiten la energía disponible para abrir un infinitésimo más ($t^2 G(a)$) frente al «precio» por crear superficie nueva ($G_c$): **subcrítica** significa que falta energía (la grieta se queda quieta hasta subir $t$); **crítica** significa energía justa en equilibrio (es **estable** si al alargarse $G$ baja y se frena sola, o **inestable** si $G$ sube y cualquier perturbación la dispara); **sobrecrítica** significa que ya sobra energía a la carga actual (la grieta sigue rompiendo a $t$ constante hasta alcanzar una zona de parada o el borde).

Con el criterio puntual, si $l_c$ es la primera longitud admisible de una familia continua y hay candidatas inmediatamente menores, estas ya satisfacen la condición tensional a $t_c$. Su balance energético es negativo y alcanza cero en $l_c$. Si la grieta puede prolongarse por la misma trayectoria y el balance es derivable, la pendiente de $t_c^2RE(l)-G_c l$ es entonces no negativa en $l_c$, de modo que $t_c^2G(l_c)\ge G_c$. Los extremos impuestos y los cambios de dirección o de material requieren su propio diagnóstico.

**Empate en la carga de iniciación.** Con $G_c=1$, $t_{SC}=1$ y $RE(l)=4l^2/(1+l^2)$, las longitudes entre aproximadamente $0.27$ y $3.73$ son admisibles con $t_c=1$. Si se elige $l=2$, el salto libera $RE=3.2$ frente a un coste $DE=2$, mientras que su prolongación da $G(2)=0.64$, inferior a $G_c$. Por eso la estabilidad se evalúa para la longitud que se elige, incluso cuando varias comparten $t_c$.

En la placa con taladro del repositorio, el modelo semianalítico del [Anexo A](anexos/A-benchmark-semianalitico.md) da un caso sobrecrítico: tras el salto la tasa diferencial supera a la tenacidad en un 46 % y sigue creciendo con la longitud.

![Tasa de liberación de energía incremental y diferencial a la carga crítica](figuras/g-incremental-vs-diferencial.png)

El esquema siguiente resume los comportamientos posibles en un caso general.

![Iniciación, tramo inestable, parada y tramo estable](figuras/crecimiento-esquema.png)

**Parada.** En un tramo inestable se informan dos longitudes distintas:

- El **candidato cuasiestático** es el primer punto donde $t^2G$ vuelve a bajar hasta $G_c$. En ese equilibrio el exceso de energía acumulado es máximo y la grieta real puede sobrepasarlo.
- La **cota del sobrepaso**: la primera longitud posterior en la que toda la energía liberada desde el comienzo del episodio iguala a la disipada, $\int\left[t^2G-G_c\right]da=0$. El balance se cuenta desde donde empieza el episodio. Si empieza en una iniciación por cruce, el salto no deja exceso, porque ahí el criterio energético se cumple con igualdad, y la cota es la siguiente longitud en la que $t_{EC}$ vuelve a valer la carga aplicada. Puede no existir antes del borde.

La segunda vale para esa trayectoria, con el control fijo, tenacidad constante y sin otra disipación. No es una predicción de dónde se detiene una grieta dinámica.

**Control.** La estabilidad depende de si se controla la carga o el desplazamiento. Lo que decide es el signo de la variación de $G$ con la longitud **a control fijo**, no cómo cambia $G$ a lo largo de la historia de carga. Con desplazamiento impuesto los tramos estables son más frecuentes, y una rama estable puede tener fuerza descendente: en la viga doble en voladizo ideal, a lo largo de la rama crítica la apertura crece con $a^2$ y la fuerza baja con $1/a$. Por eso se registran por separado el factor de control, el desplazamiento impuesto y la reacción.

**Límite del enfoque.** Un cálculo cuasiestático no predice el movimiento durante un tramo inestable. [Chao Correas y coautores (2024)](10-referencias.md#chaocorreas2024), con participación de J. Reinoso, muestran que ignorar la inercia puede cambiar trayectorias y cargas. El plan lo asume como limitación declarada.

Fuentes: [Leguillon (2002)](10-referencias.md#leguillon2002), [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016), [Sapora y Cornetti (2018)](10-referencias.md#sapora2018stability), [Weißgraeber, Hell y Becker (2016)](10-referencias.md#weissgraeberhell2016), [García y coautores (2014)](10-referencias.md#garcia2014crossply).

### 4.2 El criterio acoplado sobre una grieta existente

Sea $\Gamma$ la grieta actual y $\delta\Gamma$ un incremento candidato de longitud $\Delta a$ y dirección $\theta$. Todo se define igual que en la iniciación, con una diferencia: **el estado de referencia es el modelo con $\Gamma$**.

$$R_1=\Pi_1(\Gamma)-\Pi_1(\Gamma\cup\delta\Gamma),\qquad G_{inc}=\frac{R_1}{\Delta a},\qquad t_{EC}=\sqrt{\frac{G_c\,\Delta a}{R_1}},$$

$$t_{SC}=\frac{\sigma_c}{\min_{0\lt x\le\Delta a}\sigma^{\Gamma}_{nn}(x)},\qquad t_{CC}=\max\{t_{SC},t_{EC}\}.$$

La tensión $\sigma^{\Gamma}_{nn}$ se lee en el estado con la grieta actual. Las fórmulas anteriores están escritas por unidad de espesor. La suma de Betti del código da energía total. En ese caso $G_{inc}=R_1/\Delta S$ y $t_{EC}=\sqrt{G_c\,\Delta S/R_1}$, con $\Delta S=\int_{\delta\Gamma_{\mathrm{nueva,int}}} B(s)\,ds$ sobre el corte nuevo dentro del material. Con espesor constante, $\Delta S=B\,\Delta a$. La longitud interior se mide en el mismo camino que las tensiones. Se excluyen los tramos repetidos y las prolongaciones auxiliares. La regla del signo de $R_1$ se aplica en cada evaluación según [02](02-arquitectura-y-configuracion.md).

**Qué exige la expresión de Betti entre dos estados con grieta.** Los dos estados tienen que ser el mismo problema salvo por el corte nuevo: las mismas cargas y desplazamientos impuestos, la grieta antigua igual en los dos, la misma malla y el mismo dominio enriquecido. Las caras tienen que estar abiertas y libres de tracción en los dos. Así las caras antiguas no aportan trabajo. Con presión en las caras, fricción o un cambio de contacto entre un estado y otro, ese trabajo no se puede despreciar ni se puede dar por hecho que la energía escala con $t^2$: el caso queda fuera del alcance, o se comprueba aparte.

Qué predice:

- Junto a una punta abierta la tensión es singular, así que $t_{SC}\to0$ cuando $\Delta a\to0$. Manda la energía.
- Si $G_{inc}$ **decrece** con $\Delta a$, el mínimo está en $\Delta a\to0$ y la condición es $t^2\,G=G_c$: **Griffith**. El avance es continuo y estable.
- Si $G_{inc}$ **crece** con $\Delta a$, el mínimo está en un incremento finito: un **nuevo salto**.

Un mismo cálculo cubre el crecimiento continuo y los saltos. Es además el mismo problema de una variable de la [Fase 1](03-fase1-optimizacion.md): se reutiliza la estrategia `'crossing'` cambiando el estado de referencia.

**La punta XFEM no reproduce la singularidad.** La primera predicción supone un campo singular junto a la punta. La grieta que genera FFMcracking es del tipo que Abaqus permite propagar, y en ese tipo no hay funciones de punta: la grieta corta elementos completos y el campo junto a la punta es acotado ([documentación de XFEM](10-referencias.md#abaqusxfem)). Tiene tres consecuencias.

| Consecuencia | Tratamiento |
|---|---|
| La tensión leída en los uno o dos elementos contiguos a la punta es ruidosa y depende de la malla. Un valor bajo o negativo ahí haría subir $t_{SC}$, o lo haría infinito, sin motivo físico | **Regla de exclusión.** El mínimo de $\sigma_{nn}$ se toma sobre las muestras a más de $d_{ex}$ de la punta, con $d_{ex}$ del orden de dos elementos. Es una aproximación al criterio puntual. Vale para una prolongación en tracción en la que el campo, fuera de la zona omitida, decrece al alejarse de la punta: entonces el mínimo está en el extremo del incremento y no en lo que se excluye. Excluir puntos sólo puede bajar $t_{SC}$: puede esconder un cierre de caras, una dirección sin tracción o un mínimo real. Si no se puede justificar, el factor queda sin resolver. Con el criterio promediado no se puede omitir esa zona ni en modo I: su parte de la integral crece con $\sqrt{d_{ex}}$ |
| En la zona dominada por $K_I$ el mínimo de tensión está en el extremo del incremento y $t_{SC}\approx\sigma_c\sqrt{2\pi\,\Delta a}/K_I$, con $K_I$ a carga unitaria. Frente a la carga de Griffith, $\sqrt{G_c\,E'}/K_I$, el cociente es $\sqrt{2\pi\,\Delta a/l_{ch}}$ | **Condición sobre la malla.** Para que la tensión no tape a la energía, el incremento más pequeño que se ensaya tiene que quedar por debajo de $l_{ch}/(2\pi)$, con $l_{ch}=E'G_c/\sigma_c^2$. Lo que se compara con esa longitud es el paso mínimo, no el tamaño de elemento: con un paso de tres elementos, $3h\ll l_{ch}/(2\pi)$. Se busca una ventana $h\ll\Delta a\ll l_{ch}/(2\pi)$ dentro de la zona dominada por $K_I$. Si no existe, el criterio da una carga mayor que la de Griffith, gobernada por la tensión, y el paso 4 del apartado 6.2 lo registra como «límite inferior no resuelto» |
| Un incremento de menos de unos pocos elementos no tiene muestras de tensión fiables, y su energía liberada queda por debajo de la resolución medida en F1-T1 | **Paso mínimo.** $\Delta a_{\min}\ge3h$, con $h$ el tamaño de elemento junto a la punta. Es el valor de partida de `GROWTH_MIN_INCREMENT`. Tres elementos son un punto de partida, no una validación: si se excluyen dos, queda una sola muestra |

La longitud $l_{ch}/(2\pi)$ es además donde se cruzan las dos condiciones junto a una punta con campo singular: en incrementos menores manda la energía y en mayores la tensión. Vale 0.91 en la placa con taladro, unas 18 veces el tamaño de elemento en la zona de la punta ([Anexo A](anexos/A-benchmark-semianalitico.md), apartado A.8). Con los datos de la circona del apartado 10 vale 0.053 mm: ese caso necesita una malla mucho más fina junto a la punta que la del ejemplo. Con un paso mínimo de tres elementos, un elemento de 0.0175 mm sólo iguala esa longitud; para tener margen hace falta bastante menos.

Los valores de $d_{ex}$ y de $\Delta a_{\min}$ son de partida. Se fijan en F3-T1 midiendo el campo junto a una punta XFEM en la malla real.

![Teoría y resultados de la Fase 3: de la iniciación FFM a la historia completa de crecimiento](figuras/esquema-fase3-umbrales-y-historia.png)

> **Cómo leer la figura.** A la izquierda, el mismo criterio acoplado incremental sobre una grieta existente cubre los dos regímenes: si $G_{\mathrm{inc}}$ decrece con $\Delta a$, la curva $t_{EC}$ sube desde $t_G$ y el límite $\Delta a \to 0$ recupera Griffith; si $G_{\mathrm{inc}}$ crece con $\Delta a$, $t_{EC}$ baja y cruza a $t_{SC}$ en un nuevo salto finito $(\Delta a^\star, t^\star < t_G)$ por debajo de la escala $l_{ch}/(2\pi)$. A la derecha, la curva carga–longitud $t(a)$ que construye `modGrowth`: iniciación FFM (episodio 1), tramo inestable a control fijo hasta la parada cuasiestática y su cota de sobrepaso (episodio 2), rama estable tipo Griffith subiendo $t$ (episodio 3) y parada final (episodio 4).

### 4.3 El principio de mínima energía total con condición de tensión

Propuesto por [Mantič (2014)](10-referencias.md#mantic2014) como formulación alternativa del criterio acoplado. Para una carga dada:

$$\min_{\Delta S}\ \big[\Delta\Pi(\Delta S)+\Delta R(\Delta S)\big]\quad\text{entre los avances }\Delta S\text{ cuyos puntos cumplen el criterio tensional.}$$

$\Delta\Pi$ es la variación de energía potencial y $\Delta R=G_c\,\Delta S$ la energía disipada. La grieta avanza si existe un avance admisible que no aumente la energía total. La carga se sube por pasos hasta que eso ocurre.

| Aspecto | Criterio acoplado clásico | PMTE-SC |
|---|---|---|
| Qué se minimiza | La carga $\max(t_{SC},t_{EC})$ sobre las candidatas | La energía total a carga fija, entre candidatas admisibles en tensión |
| Cómo avanza la carga | Se obtiene directamente la carga crítica | Pasos de carga con bisección |
| Tras un inicio inestable | Hay que decidir cómo sigue | El mínimo de energía da directamente la longitud final del salto |
| Varias grietas | Una optimización por topología | Las trata en el mismo esquema |
| Equivalencia | Coinciden en la viga doble en voladizo estudiada analíticamente, con interfase elástica. No demuestra que den la misma historia con XFEM | [Muñoz-Reja, Mantič y Távara (2022)](10-referencias.md#munozreja2022) |

Las implementaciones del grupo modelan los avances posibles con una distribución de muelles y los activan o desactivan, minimizando de forma alternada en desplazamientos y daño. Usan subrutinas de usuario de Abaqus: `UINTER` en materiales homogéneos ([Ambikakumari y coautores, 2023](10-referencias.md#ambikakumari2023)) y `UMAT` en interfases ([Pimentel y coautores, 2025](10-referencias.md#pimentel2025)).

**Uso en este plan.** No se reimplementa ese esquema. Se toma su **regla de selección** para los tramos inestables y se evalúa con las herramientas de FFMcracking: a carga fija, entre los incrementos que cumplen el criterio tensional, se elige el que minimiza

$$\Delta\mathcal{E}(\Delta a)=G_c\,\Delta a-t^2\,R_1(\Delta a).$$

No necesita subrutinas de usuario. Cuatro precisiones:

- **Admisible en tensión** quiere decir que todo el tramo nuevo cumple la ley elegida con el campo del estado anterior y a la carga actual.
- **En el primer umbral las dos reglas coinciden**: con las mismas candidatas y las mismas leyes, existe un avance admisible que no aumenta la energía si y sólo si existe uno con $t_{CC}\le t$. Lo que puede diferir es la longitud elegida: en el umbral todas las candidatas que pasan minimizan $t_{CC}$, pero no tienen por qué empatar en energía.
- **No avanzar también compite**, y vale cero. Para disparar un avance se exige uno positivo y admisible que no aumente la energía; la igualdad con no avanzar se resuelve a favor del avance, y se anota.
- **El mínimo da el salto de esta regla y de esta familia de candidatas**, no la longitud física final. La bisección en la carga es una forma de implementarlo, no parte del principio.

![Crecimiento incremental (Fase 3): estados de referencia/candidata y reglas de salto](figuras/esquema-fase3-referencia-y-reglas.png)

> **Cómo leer la figura.** A la izquierda se contrastan los dos estados que simula Abaqus en cada paso: el Estado 1 (referencia con la grieta consolidada $\Gamma$) entrega gratis el perfil $\sigma_{nn}^{\Gamma}(x)$ (excluyendo $d_{\mathrm{ex}}$) y las reacciones de referencia; cada Estado 2 añade el tramo candidato $\delta\Gamma$ de longitud $\Delta a \ge 3h$ para calcular $R_1$ por Betti y $t_{EC}(\Delta a)$ pagando energía superficial $\Delta S$ sólo sobre $\delta\Gamma$. A la derecha, a carga fija en un tramo inestable, la regla `'local'` elige el menor incremento admisible y repite paso a paso, mientras PMTE-SC (`'min_energy'`) elige directamente el mínimo de la variación de energía total $\Delta\mathcal{E}(\Delta a)$ dentro de la ventana admisible en tensión ($t_{SC} \le t$).

### 4.4 Dirección de crecimiento

| Criterio | Regla | Qué necesita | Fuente |
|---|---|---|---|
| Máxima tensión circunferencial | Para una grieta abierta, $K_I\ge0$ y $(K_I,K_{II})\ne(0,0)$, $\theta=2\arctan\!\left[\dfrac{-2K_{II}}{K_I+\sqrt{K_I^2+8K_{II}^2}}\right]$. Para $K_{II}\ne0$ equivale a $2\arctan\!\left[\dfrac{K_I-\sqrt{K_I^2+8K_{II}^2}}{4K_{II}}\right]$ | $K_I$ y $K_{II}$ | [Erdogan y Sih (1963)](10-referencias.md#erdogan1963) |
| Máxima tasa de liberación de energía | Maximizar $G(\theta)$ en la punta del quiebro infinitesimal. Los factores de intensidad son los de esa punta después del giro | $K_I$ y $K_{II}$ del estado inicial con las funciones de quiebro, o energías para varios ángulos | [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992) |
| Simetría local | $K_{II}=0$ en la punta tras el quiebro | $K_I$ y $K_{II}$ | [Gol'dstein y Salganik (1974)](10-referencias.md#goldstein1974) |
| Criterio acoplado sobre el ángulo | Minimizar $t_{CC}$ sobre $(\Delta a,\theta)$ | Sólo lo que FFMcracking ya calcula | Apartado 4.2 |

Se toma positivo el giro antihorario y $K_{II}$ positivo para cortante positivo delante de la punta. La máxima tensión circunferencial da $\theta=0$ en modo I y $\theta=-\operatorname{sgn}(K_{II})\,70.53^\circ$ en modo II puro. La hipótesis de continuidad de Nuismer da ese mismo ángulo al maximizar la energía. Para el quiebro en modo II puro, Hussain, Pu y Underwood dan una magnitud de $75.2^\circ$. Otras evaluaciones publicadas dan entre $75.6^\circ$ y $77.4^\circ$ según la solución o aproximación empleada. El signo del giro se invierte al invertir $K_{II}$. [Erdogan y Sih (1963)](10-referencias.md#erdogan1963) · [Nuismer (1975)](10-referencias.md#nuismer1975) · [Hussain, Pu y Underwood (1974)](10-referencias.md#hussain1974)

El signo de la tensión $T$ determina la estabilidad de la dirección ante perturbaciones pequeñas. En el modelo XFEM 2D no se dispone directamente de $K_I$ y $K_{II}$ (apartado 4.5). Por eso se evalúa el criterio acoplado en varios ángulos. Con tenacidad constante y una dirección que abre la grieta, si el incremento elegido tiende a cero y la tensión deja de limitar, minimizar $t_{CC}$ equivale a maximizar $G(\theta)$ del quiebro. El ensayo debe reducir el incremento efectivamente evaluado. Con tenacidad direccional se maximiza el cociente entre tasa y tenacidad. [Cotterell y Rice (1980)](10-referencias.md#cotterell1980) · [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992)

### 4.5 Qué ofrece Abaqus

Según el dosier [R4](anexos/investigacion/R4-abaqus-capacidades.md), con la documentación de Abaqus 2025:

| Recurso | Base teórica | Qué da | Limitación para este proyecto |
|---|---|---|---|
| XFEM con segmentos cohesivos | Daño con ley tracción–separación: inicio por tensión o deformación máxima, evolución por energía | Inicio y propagación con trayectoria libre | Es otro modelo. Necesita la forma de la ley; convergencia difícil en tramos inestables |
| XFEM con LEFM y VCCT | Tasa de liberación de energía por cierre virtual de grieta frente a la tenacidad | Propagación de una grieta existente; dirección por máxima tensión tangencial; salida `ENRRTXFEM` | Avanza elemento a elemento. Necesita una grieta previa o un criterio de nucleación aparte |
| Integrales de contorno con XFEM | Integral $J$ de dominio | $J$, $K$, tensión $T$ | **Sólo en 3D** con grieta estacionaria. No disponible en el modelo 2D |
| Grieta convencional con malla adaptada | Integral $J$ | $J$, $K$, $T$ y dirección | Requiere geometría y remallado. Útil como referencia |
| Fatiga con ley de Paris | Crecimiento cíclico | Vida a fatiga | Fuera del alcance |

Abaqus incluye un caso de verificación oficial de propagación con XFEM en una placa con taladro. Sirve de plantilla para la comparación del apartado 7.

**Por qué no basta con usar la propagación de Abaqus.** Ninguna de las dos técnicas es el criterio acoplado. La cohesiva sustituye el salto finito por una zona de proceso; la de VCCT no predice la iniciación. Las comparaciones publicadas entre zona cohesiva y FFM muestran acuerdo en unos casos y diferencias en otros, según el problema y la ley ([García, Paggi y Mantič, 2014](10-referencias.md#garcia2014czm); [Cornetti, Sapora y Carpinteri, 2016](10-referencias.md#cornetti2016); [Doitrand, Estevez y Leguillon, 2019](10-referencias.md#doitrand2019czm)). Por eso se usan como contraste y no como motor.

## 5. Qué se programa y qué se reutiliza

### 5.1 Opciones

| Opción | Base | Esfuerzo | Coherencia con FFM | Riesgo principal | Decisión |
|---|---|---|---|---|---|
| **A. Propagación de Abaqus** | Cohesivo o VCCT | Medio | Baja: es otro modelo | Convergencia en tramos inestables | Comparación |
| **B. Bucle propio sobre FFMcracking** | Criterio acoplado incremental y límite de Griffith | Alto | Alta | $G$ ruidosa; muchos análisis por paso | **Motor** |
| **C. Librerías externas** | Elementos finitos generales | Muy alto | Sólo tras reescribir el modelo | Dependencias y reescritura | Descartada |

### 5.2 Arquitectura del bucle

La arquitectura sigue el mismo principio de desacoplamiento del resto del proyecto: `modGrowth.py` gobierna la historia de crecimiento sin duplicar el optimizador ni el motor FEM, reutilizando `minimize_cc` (Fase 1) y `Compute_crit_factor_FFM` (generalizada con referencia con grieta). La propagación propia de Abaqus (`XFEM-VCCT`) vive en un guion paralelo como comparador independiente.

```mermaid
flowchart TD
    M1["M1. Iniciación (Fases 1 y 2)<br/>Grieta inicial Γ (l_c) y carga t_c"]
    M2["M2. modGrowth.py<br/>Bucle de crecimiento incremental"]
    M3["M3. minimize_cc (modOptimization.py)<br/>Búsqueda del incremento candidato Δa*"]
    M4["M4. Compute_crit_factor_FFM (FFMcracking.py)<br/>Referencia con grieta consolidada Γ + Betti"]
    M5["M5. Abaqus/Standard<br/>XFEM de varios tramos (sin remallar)"]
    M6["M6. Historia y modVisualization.py<br/>Curva t(a), reacciones, trayectoria y ODB"]
    M7["M7. Comparador independiente (guion aparte)<br/>Abaqus XFEM-VCCT desde la misma Γ"]

    M1 -->|"Γ (l_c), t_c, config"| M2
    M2 -->|"grieta actual Γ + candidatos"| M3
    M3 -->|"candidata Γ ∪ δΓ"| M4
    M4 -->|"estado de ref. / candidato"| M5
    M5 -->|"ODB: σ_nn^Γ, U, RF"| M4
    M4 -->|"t_CC, t_SC, t_EC, R_1, DE"| M3
    M3 -->|"t*, Δa* y evaluaciones"| M2
    M2 -->|"historia paso a paso"| M6
    M2 -.->|"misma grieta inicial Γ"| M7

    classDef inOut fill:#f1f5f9,stroke:#475569,color:#0f172a,stroke-width:1.5px;
    classDef nuevo fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef ampliado fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.5px;
    classDef externo fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;

    class M1,M7 inOut;
    class M2 nuevo;
    class M3,M4,M6 ampliado;
    class M5 externo;
```

**Paso a paso bloque a bloque (`M1`–`M7`):**

1. **`M1` — Iniciación (Fases 1 y 2):**
   - **Entra:** el modelo intacto, la familia de grietas y `FFMConfig`.
   - **Se define / calcula:** la grieta de iniciación $\Gamma$ (con longitud $l_c$), su factor crítico $t_c$ y el diagnóstico inicial de estabilidad $t_c^2 G(l_c)/G_c$.
   - **Sale:** el estado de partida $(\Gamma, t_c)$ hacia `modGrowth.py`.
2. **`M2` — `modGrowth.py` (bucle de crecimiento incremental):**
   - **Entra:** $\Gamma$, $t_c$, el modelo base y las banderas `GROWTH_*` de `FFMConfig`.
   - **Se define / calcula:** gestiona la grieta consolidada actual, el control $t$, la decisión entre avanzar a control fijo o subir $t$, las reglas de salto (`'local'` / `'min_energy'`), la consolidación y las condiciones de parada (detalle completo en el apartado 6.1).
   - **Sale:** la lista de candidatos hacia `minimize_cc` en cada paso y, al terminar, la historia completa de crecimiento hacia `M6`.
3. **`M3` — `minimize_cc` (`src/modOptimization.py`, Fase 1):**
   - **Entra:** el intervalo de incrementos candidatos $[\Delta a_{\min}, \Delta a_{\max}]$, el perfil de tensiones del estado de referencia y `config`.
   - **Se define / calcula:** ejecuta la estrategia determinista `'crossing'` (con respaldo `'bayesian'` intacto si aplica) exactamente igual que en iniciación, pero tomando como variable el incremento $\Delta a$ desde la punta actual.
   - **Sale:** la mejor candidata finita $\Delta a^\star$, su factor $t^\star$ y el registro de evaluaciones/caché hacia `M2`.
4. **`M4` — `Compute_crit_factor_FFM` (`src/FFMcracking.py`):**
   - **Entra:** la grieta consolidada $\Gamma$ y el tramo candidato $\delta\Gamma$.
   - **Se define / calcula:** garantiza el ODB de referencia con $\Gamma$ (en lugar del modelo sin grieta), extrae $\sigma_{nn}^{\Gamma}$ excluyendo $d_{\mathrm{ex}}$, lanza la candidata $\Gamma \cup \delta\Gamma$, evalúa $R_1$ por Betti entre los dos estados con grieta y calcula $DE = G_c \Delta S$ sólo sobre $\delta\Gamma$.
   - **Sale:** $[t_{CC}, t_{SC}, t_{EC}]$ y `details` (`R_1`, `DE`, longitud medida, estado del job) de vuelta a `M3`.
5. **`M5` — Abaqus/Standard (XFEM de varios tramos):**
   - **Entra:** el modelo `.inp` base con la polilínea consolidada $\Gamma$ (Estado 1) o ampliada $\Gamma \cup \delta\Gamma$ (Estado 2) y los umbrales de daño artificiales de corte geométrico.
   - **Se define / calcula:** resuelve el equilibrio elástico lineal en doble precisión sin remallar.
   - **Sale:** los ODB con tensiones, desplazamientos `U` y fuerzas nodales `RF` en el contorno físico.
6. **`M6` — Historia y `modVisualization.py`:**
   - **Entra:** el registro paso a paso de `modGrowth.py` (longitudes, control $t$, reacciones, energías, $G_{\mathrm{inc}}$, $G$, regla aplicada y clasificación de cada episodio).
   - **Se define / calcula:** escribe la traza JSON y genera la curva carga–longitud $t(a)$, la trayectoria acumulada sobre el modelo y, como ampliación (issue #6), un ODB con un *frame* por paso.
   - **Sale:** resultados verificables y figuras listas para análisis.
7. **`M7` — Comparador independiente (`XFEM-VCCT` de Abaqus, guion aparte):**
   - **Entra:** la misma malla y la misma grieta inicial $\Gamma$ de longitud $l_c$.
   - **Se define / calcula:** propaga la grieta usando el criterio VCCT nativo de Abaqus para contrastar el disparo $\sqrt{G_c/G(l_c)}$, la curva $G(a)$ y la parada (apartado 7.1). No interviene en las decisiones de `M2`.
   - **Sale:** curva comparativa independiente.

### 5.3 Por qué no una librería de Python

| Recurso | Qué es | Por qué no se adopta |
|---|---|---|
| FEniCSx | Entorno general de elementos finitos | Separado de Abaqus, con dependencias nativas. No trae propagación con el criterio acoplado |
| `newfrac/fenicsx-fracture` | Cuadernos de la red NewFrac. Incluye un ejemplo del criterio acoplado para **nucleación** | No es un propagador. Útil como referencia externa |
| scikit-fem | Ensamblador de elementos finitos | Exige Python moderno y SciPy; no implementa el criterio |
| CrackPy | Posproceso de grietas a partir de campos medidos | No es un solver |
| FRANC3D, Zencrack | Propagación con remallado acoplada a Abaqus | Comerciales, orientados a 3D y a LEFM |

Todas chocan con la regla de cero dependencias dentro de Abaqus. Detalle y enlaces en el dosier [R7](anexos/investigacion/R7-crecimiento-grieta.md).

## 6. El algoritmo paso a paso

### 6.1 Flujo

Para seguir el algoritmo sin perder de vista qué es cada magnitud, esta tabla resume las variables que viajan por el bucle:

| Variable | Qué representa en el bucle de crecimiento |
|---|---|
| $\Gamma$ | Grieta **consolidada** actual (todas las porciones ya abiertas y aceptadas en pasos anteriores, empezando por la grieta inicial de longitud $l_c$) |
| $\delta\Gamma$ | Incremento **candidato** de grieta que se ensaya a continuación desde la punta de $\Gamma$, definido por su longitud $\Delta a$ y su ángulo $\theta$ |
| $h$, $d_{\mathrm{ex}}$, $\Delta a_{\min}$ | Tamaño de elemento junto a la punta ($h$), zona excluida al leer tensiones ($d_{\mathrm{ex}} \approx 2h$) y paso mínimo ensayable ($\Delta a_{\min} \ge 3h$) |
| $R_1(\Delta a)$, $\Delta S$ | Energía potencial liberada a carga unitaria al pasar de $\Gamma$ a $\Gamma \cup \delta\Gamma$ (calculada por Betti entre los dos estados con grieta) y superficie **nueva** creada ($\Delta S = B\,\Delta a$ si el espesor $B$ es constante) |
| $G_{\mathrm{inc}}$, $G$ | Tasa incremental $G_{\mathrm{inc}} = R_1 / \Delta S$ sobre el tramo $\Delta a$, y tasa diferencial $G$ en la punta (extrapolada desde dos incrementos pequeños y contrastada con integral $J$) |
| $t$, $t^\star$, $t_G$ | Factor de control actual ($t$, empieza en $t_c$), mejor umbral entre incrementos finitos ensayados ($t^\star = \min_{\Delta a \ge \Delta a_{\min}} t_{CC}$) y umbral de Griffith en la punta ($t_G = \sqrt{G_c / G}$) |
| $\Delta\mathcal{E}(\Delta a)$ | Variación de energía total a control fijo $t$: $\Delta\mathcal{E}(\Delta a) = G_c \Delta S - t^2 R_1(\Delta a)$, que minimiza la regla PMTE-SC (`'min_energy'`) entre candidatos admisibles en tensión |

#### Árbol principal del bucle de crecimiento (`CR0`–`CR7`)

El flujo global se organiza en siete bloques principales con tres subárboles dedicados (`CR2`, `CR3` y `CR4`) para que cada decisión quede aislada y sea fácil de verificar:

```mermaid
flowchart TD
    CR0(["CR0. Inicio: grieta consolidada Γ (l_c)<br/>y control t = t_c + diagnóstico inicial"])
    CR1["CR1. Estado de referencia con Γ<br/>(Abaqus a carga unitaria / caché)"]
    CR2["CR2. Candidatos (Δa, θ) y dos umbrales (t*, t_G)<br/>[Detalle en Subárbol CR2]"]
    CR3["CR3. Decisión a control fijo t<br/>[Detalle en Subárbol CR3]"]
    CR4["CR4. Regla de salto y control de progreso XFEM<br/>[Detalle en Subárbol CR4]"]
    CR5["CR5. Consolidar δΓ en la grieta actual Γ"]
    CR6["CR6. Registrar paso y clasificar episodio"]
    CR7{"CR7. ¿Se cumple alguna<br/>condición de parada?"}

    CR_NR(["Salida: primer evento o<br/>límite inferior no resuelto"])
    CR_NP(["Salida: parada sin progreso XFEM"])
    CR_OUT(["Salida final: historia t(a),<br/>trayectoria y traza"])

    CR0 --> CR1
    CR1 --> CR2
    CR2 --> CR3
    CR3 -->|"avance autorizado<br/>(t fija o subida)"| CR4
    CR3 -->|"no resuelto o parada<br/>en paso mínimo"| CR_NR
    CR4 -->|"sí cambia la grieta<br/>en el modelo"| CR5
    CR4 -->|"sin progreso XFEM"| CR_NP
    CR5 --> CR6
    CR6 --> CR7
    CR7 -->|"no · siguiente paso"| CR1
    CR7 -->|"sí"| CR_OUT

    classDef inOut fill:#f1f5f9,stroke:#475569,color:#0f172a,stroke-width:1.5px;
    classDef bloque fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;
    classDef sub fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.5px;
    classDef decision fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef alerta fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.5px;

    class CR0,CR_OUT inOut;
    class CR1,CR5,CR6 bloque;
    class CR2,CR3,CR4 sub;
    class CR7 decision;
    class CR_NR,CR_NP alerta;
```

**Paso a paso del árbol principal (`CR0`–`CR7`):**

1. **`CR0` — Punto de partida e informe inicial:**
   - **Entra:** la grieta de iniciación $\Gamma$ de longitud $l_c$, su factor crítico $t_c$ (de las Fases 1–2) y `FFMConfig`.
   - **Se define / calcula:** fija el control inicial $t = t_c$ y emite el diagnóstico de estabilidad inicial $t_c^2 G(l_c)/G_c$ del apartado 4.1.
   - **Sale:** el primer estado consolidado $(\Gamma, t)$ hacia `CR1`.
2. **`CR1` — Estado de referencia con la grieta actual $\Gamma$:**
   - **Entra:** la geometría consolidada $\Gamma$ y el modelo `.inp`.
   - **Se define / calcula:** resuelve en Abaqus (o recupera de caché por clave de `.inp` + paso + geometría de $\Gamma$, o reutiliza directamente el ODB de la candidata consolidada en el paso anterior) el equilibrio elástico lineal a carga unitaria con $\Gamma$ abierta.
   - **Sale:** el ODB de referencia (Estado 1) con sus tensiones $\sigma_{nn}^{\Gamma}$ y reacciones de contorno.
3. **`CR2` — Candidatos $(\Delta a, \theta)$ y dos umbrales $(t^\star, t_G)$ *(Subárbol CR2)*:**
   - **Entra:** el ODB de referencia de $\Gamma$, el ligamento restante y las banderas `GROWTH_DIRECTION`, `GROWTH_MIN_INCREMENT`, `GROWTH_MAX_INCREMENT`.
   - **Se define / calcula:** genera la familia de avances candidatos, evalúa el criterio acoplado incremental ($t_{SC}$ en Estado 1 y $t_{EC}$ por Betti entre Estado 1 y Estado 2), obtiene el mejor umbral finito $t^\star$ con `minimize_cc` y estima aparte el umbral de Griffith en la punta $t_G = \sqrt{G_c/G}$.
   - **Sale:** $(t^\star, \Delta a^\star)$, $t_G$ con su incertidumbre, la tendencia de $G$ y las evaluaciones cacheadas hacia `CR3`.
4. **`CR3` — Decisión a control fijo $t$ *(Subárbol CR3)*:**
   - **Entra:** el control actual $t$, los dos umbrales $(t^\star, t_G)$, las cotas por celdas de `minimize_cc` y la tendencia de $G$.
   - **Se define / calcula:** clasifica la situación en uno de los cuatro casos del paso 5: avanzar manteniendo $t$, subir $t$ hasta $\min(t^\star, t_G)$ (salto finito o equilibrio de Griffith en rama estable), detenerse por parada dentro del paso mínimo / límite inferior no resuelto, o parar por primer evento no resuelto.
   - **Sale:** autorización de avance (con $t$ mantenido o actualizado y el modo de avance) hacia `CR4`, o salida anticipada registrada (`CR_NR`).
5. **`CR4` — Regla de salto y control de progreso XFEM *(Subárbol CR4)*:**
   - **Entra:** la autorización de `CR3`, el control $t$ activo, `GROWTH_JUMP_RULE` (`'local'` o `'min_energy'`) y las evaluaciones ya disponibles.
   - **Se define / calcula:** elige el incremento concreto $\delta\Gamma = (\Delta a, \theta)$ según la regla activa (o el paso numérico de muestreo en rama estable de Griffith) y comprueba que el nuevo corte cambie realmente los elementos enriquecidos en Abaqus XFEM.
   - **Sale:** el tramo aceptado $\delta\Gamma$ hacia `CR5`, o terminación controlada (`CR_NP`) si no hay progreso real en el modelo.
6. **`CR5` — Consolidación del incremento en $\Gamma$:**
   - **Entra:** $\Gamma$ y el tramo aceptado $\delta\Gamma$.
   - **Se define / calcula:** incorpora $\delta\Gamma$ a la lista de tramos consolidados (`Γ ← Γ ∪ δΓ`). Si el ODB de esa candidata ya cumple las mismas condiciones de malla, contorno y salidas, queda listo para actuar como referencia del paso siguiente sin repetir el análisis.
   - **Sale:** la nueva grieta consolidada $\Gamma$ hacia `CR6`.
7. **`CR6` — Registro del paso y clasificación del episodio:**
   - **Entra:** geometrías antes y después, umbrales $(t^\star, t_G)$, control $t$, reacciones, energías, $G_{\mathrm{inc}}$, $G$ y regla aplicada.
   - **Se define / calcula:** anota el paso en la historia y en la traza JSON, separando el incremento que fija el umbral del incremento consolidado, y clasifica el episodio (avance continuo estable de Griffith, salto finito o subpaso inestable a control constante).
   - **Sale:** historia actualizada hacia `CR7`.
8. **`CR7` — Comprobación de parada:**
   - **Entra:** la geometría consolidada $\Gamma$, el control $t$, el contador de pasos y los límites de configuración (`GROWTH_MAX_STEPS`, `GROWTH_MAX_LOAD`).
   - **Se define / calcula:** comprueba si la grieta alcanzó un contorno o agotó el ligamento, si se superó `GROWTH_MAX_LOAD` o `GROWTH_MAX_STEPS`, o si hubo error de análisis/energía.
   - **Sale:** si no se cumple ninguna parada, vuelve a `CR1` para el siguiente paso; si se cumple, entrega la historia completa $t(a)$, la trayectoria y la traza (`CR_OUT`).

---

#### Subárbol CR2 — Candidatos y dos umbrales ($t^\star$ y $t_G$)

- **Entra:** el Estado 1 (referencia con $\Gamma$), el ligamento disponible y la configuración (`GROWTH_DIRECTION`, `GROWTH_MIN_INCREMENT`, `GROWTH_MAX_INCREMENT`).
- **Se define / calcula:** separa la lectura barata de tensiones sobre $\Gamma$ de las simulaciones XFEM con incremento $\Gamma \cup \delta\Gamma$, y obtiene los dos umbrales que compiten en la punta: el finito $t^\star$ y el diferencial de Griffith $t_G$.
- **Sale:** $(t^\star, \Delta a^\star)$, $t_G$ con su incertidumbre, la tendencia de $G$ y la tabla de evaluaciones cacheadas hacia `CR3`.

```mermaid
flowchart TD
    CR2_1["CR2.1 Generar familia de incrementos candidatos<br/>Δa ∈ [Δa_min, Δa_max] y dirección(es) θ"]
    CR2_2["CR2.2 Leer perfil σ_nn^Γ en Estado 1<br/>(regla de exclusión d_ex ≈ 2h) → t_SC(Δa) gratis"]
    CR2_3["CR2.3 Evaluar candidatas Γ ∪ δΓ en Abaqus<br/>Betti (Estado 1 vs. 2) + ΔS sólo en δΓ → t_EC(Δa)"]
    CR2_4["CR2.4 Buscar mínimo finito t* con minimize_cc<br/>(estrategia 'crossing' + respaldo 'bayesian')"]
    CR2_5["CR2.5 Estimar tasa diferencial G y umbral t_G = √(G_c/G)<br/>por extrapolación G ≈ 2·G_inc(Δa) − G_inc(2Δa)"]

    CR2_1 --> CR2_2 --> CR2_3 --> CR2_4 --> CR2_5

    classDef paso fill:#fefce8,stroke:#ca8a04,color:#713f12,stroke-width:1.4px;
    class CR2_1,CR2_2,CR2_3,CR2_4,CR2_5 paso;
```

**Paso a paso interno (`CR2.1`–`CR2.5`):**

1. **`CR2.1`:** construye el rango $[\Delta a_{\min}, \Delta a_{\max}]$ desde la punta actual (con $\Delta a_{\min} \ge 3h$ por defecto y $\Delta a_{\max}$ hasta el borde del ligamento). Con `GROWTH_DIRECTION='fixed'` usa la dirección del último tramo; con `'coupled'` genera un abanico de ángulos $\theta$.
2. **`CR2.2`:** extrae $\sigma_{nn}^{\Gamma}(x)$ del ODB de referencia a lo largo de cada dirección, descartando las muestras a menos de $d_{\mathrm{ex}} \approx 2h$ de la punta XFEM, y construye el perfil $t_{SC}(\Delta a)$ sin lanzar ningún job adicional.
3. **`CR2.3`:** para cada longitud solicitada, inserta $\Gamma \cup \delta\Gamma$ en la misma malla XFEM, calcula $R_1$ con la suma de Betti entre el Estado 1 y el Estado 2 (aplicando la regla del signo de $R_1$ de la Fase 1) y calcula $t_{EC}(\Delta a) = \sqrt{G_c \Delta S / R_1}$ cobrando $\Delta S$ sólo sobre el corte nuevo dentro del material.
4. **`CR2.4`:** `minimize_cc` minimiza $t_{CC}(\Delta a) = \max(t_{SC}, t_{EC})$ sobre $\Delta a \ge \Delta a_{\min}$ y devuelve la candidata finita $(\Delta a^\star, t^\star)$ junto con las cotas por celdas que acotan posibles valles no muestreados.
5. **`CR2.5`:** estima la tasa diferencial en la punta $G \approx 2\,G_{\mathrm{inc}}(\Delta a) - G_{\mathrm{inc}}(2\Delta a)$ a partir de dos incrementos pequeños (reutilizando caché si ya están evaluados), calcula $t_G = \sqrt{G_c / G}$ y compara su variación e incertidumbre frente a la tolerancia calibrada con la integral $J$.

---

#### Subárbol CR3 — Decisión a control fijo $t$

- **Entra:** el control actual $t$, los umbrales $(t^\star, t_G)$, las cotas por celdas y la tendencia de $G$ procedentes de `CR2`.
- **Se define / calcula:** decide si la grieta ya puede avanzar sin subir la carga, si hay que subir el control hasta el primer evento físico (salto finito $t^\star$ o equilibrio estable de Griffith $t_G$), o si la resolución no permite clasificar sin ambigüedad.
- **Sale:** autorización hacia `CR4` (con $t$ fijo o subido) o detención controlada (`CR_NR`).

```mermaid
flowchart TD
    CR3_0{"CR3.0 Clasificar el estado<br/>al control actual t"}
    CR3_1["CR3.1 Caso 1 · Hay candidato admisible (t_CC ≤ t)<br/>Mantener t constante → tramo inestable / salto"]
    CR3_2["CR3.2 Caso 2 · Punta subcrítica (t_G > t, sin valle previo)<br/>Subir control a min(t*, t_G)"]
    CR3_2a["CR3.2a Manda t* (o empate con candidata finita)<br/>Fijar t = t* y aplicar regla de salto"]
    CR3_2b["CR3.2b Manda t_G en rama estable (G decrece)<br/>Registrar equilibrio (a_k, t_G) y dar paso numérico"]
    CR3_3["CR3.3 Caso 3 · Punta crítica sin avance resuelto (t_G ≤ t < t*)<br/>Parada dentro del paso mínimo o límite inferior no resuelto"]
    CR3_4["CR3.4 Caso 4 · t_G incierto o valle sin descartar<br/>Detener como 'primer evento no resuelto'"]

    CR3_0 -->|"t_CC(Δa) ≤ t"| CR3_1
    CR3_0 -->|"ninguno admisible,<br/>t_G > t y cota cerrada"| CR3_2
    CR3_0 -->|"ninguno admisible,<br/>t_G ≤ t"| CR3_3
    CR3_0 -->|"t_G incierto o<br/>cota abierta"| CR3_4

    CR3_2 -->|"t* ≤ t_G"| CR3_2a
    CR3_2 -->|"t_G < t* y G decrece"| CR3_2b
    CR3_2 -->|"t_G < t* sin rama decreciente<br/>resuelta o tensión bloquea"| CR3_3

    classDef dec fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.4px;
    classDef ok fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.4px;
    classDef warn fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:1.4px;

    class CR3_0,CR3_2 dec;
    class CR3_1,CR3_2a,CR3_2b ok;
    class CR3_3,CR3_4 warn;
```

**Paso a paso interno (`CR3.1`–`CR3.4`):**

1. **`CR3.1` (hay incremento admisible a control actual):** al menos una candidata cumple $t_{CC}(\Delta a) \le t$. No se sube la carga: el control $t$ queda fijo y se pasa a `CR4` para aplicar la regla de salto (`'local'` o `'min_energy'`).
2. **`CR3.2` (punta subcrítica, $t_G > t$, con cota cerrada):** ningún avance es admisible al control actual y las cotas descartan un valle previo. El control se sube hasta $\min(t^\star, t_G)$:
   - **`CR3.2a`:** si manda $t^\star$ (o hay empate con candidata finita), se fija $t = t^\star$ y se pasa a `CR4` para elegir el salto.
   - **`CR3.2b`:** si manda $t_G$ sobre una rama estable verificada ($G$ decrece y la tensión no bloquea $\Delta a_{\min}$), se registra primero el punto de equilibrio $(a_k, t_G(a_k))$ con su reacción y se pasa a `CR4` con el paso numérico de muestreo.
   - Si $t_G < t^\star$ pero la rama decreciente no está resuelta o la tensión bloquea el paso mínimo, deriva a **`CR3.3`**.
3. **`CR3.3` (punta crítica sin incremento resuelto, $t_G \le t < t^\star$):** si $G$ decrece y $t_{EC}(\Delta a_{\min}) > t$, la parada cuasiestática cae dentro de $[a, a + \Delta a_{\min}]$; si la tensión bloquea o la tendencia de $G$ no está resuelta, se informa «límite inferior no resuelto».
4. **`CR3.4` (primer evento no resuelto):** si el ruido impide estimar $t_G$, ordenar los umbrales o descartar un valle anterior, el bucle guarda el intervalo y se detiene sin inventar un avance.

---

#### Subárbol CR4 — Regla de salto y verificación de progreso XFEM

- **Entra:** el control activo $t$, las evaluaciones ya cacheadas para $\Gamma$, el modo recibido de `CR3` y la bandera `GROWTH_JUMP_RULE`.
- **Se define / calcula:** selecciona el tramo concreto $\delta\Gamma = (\Delta a, \theta)$ que se va a consolidar y verifica que el corte XFEM realmente modifique los elementos agrietados del modelo.
- **Sale:** $\delta\Gamma$ aceptado hacia `CR5`, o terminación controlada `CR_NP` («parada: sin progreso»).

```mermaid
flowchart TD
    CR4_0{"CR4.0 ¿Qué modo de avance<br/>entra desde CR3?"}
    CR4_1["CR4.1 Regla 'local'<br/>Menor Δa ≥ Δa_min con t_CC(Δa) ≤ t<br/>(si hay varios ángulos, menor t_CC)"]
    CR4_2["CR4.2 Regla PMTE-SC ('min_energy')<br/>Minimizar ΔE(Δa) = G_c·ΔS − t²·R_1(Δa)<br/>en intervalos con t_SC ≤ t (ampliar ventana si trunca)"]
    CR4_3["CR4.3 Paso numérico en rama estable (Griffith)<br/>Tomar Δa = GROWTH_MIN_INCREMENT para muestrear la rama"]
    CR4_4{"CR4.4 ¿El avance elegido es ≥ Δa_min<br/>y cambia los elementos cortados por XFEM?"}

    CR4_0 -->|"salto / inestable<br/>GROWTH_JUMP_RULE='local'"| CR4_1
    CR4_0 -->|"salto / inestable<br/>GROWTH_JUMP_RULE='min_energy'"| CR4_2
    CR4_0 -->|"rama estable (CR3.2b)"| CR4_3
    CR4_1 --> CR4_4
    CR4_2 --> CR4_4
    CR4_3 --> CR4_4

    classDef dec fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.4px;
    classDef regla fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.4px;

    class CR4_0,CR4_4 dec;
    class CR4_1,CR4_2,CR4_3 regla;
```

**Paso a paso interno (`CR4.1`–`CR4.4`):**

1. **`CR4.1` (regla `'local'`):** escoge el menor $\Delta a \ge \Delta a_{\min}$ que verifica simultáneamente tensión y energía ($t_{CC}(\Delta a) \le t$), a partir de las evaluaciones cacheadas o con una búsqueda de raíz si hace falta. Con varios ángulos, a igual longitud gana el de menor $t_{CC}$. Al repetirse paso a paso a control constante, localiza el candidato cuasiestático de parada.
2. **`CR4.2` (regla PMTE-SC / `'min_energy'`):** extrae del perfil de referencia los intervalos admisibles en tensión ($t_{SC}(\Delta a) \le t$), barre y refina los valles de $\Delta\mathcal{E}(\Delta a) = G_c \Delta S - t^2 R_1(\Delta a)$ (incluyendo el avance cero $\Delta\mathcal{E}(0)=0$ y reutilizando energías cacheadas) y elige el mínimo global entre todos los pares $(\Delta a, \theta)$ admisibles. Si el mínimo cae en el borde de una ventana artificial menor que el ligamento, amplía la ventana **sin consolidar** y repite.
3. **`CR4.3` (muestreo en rama estable de Griffith):** cuando `CR3.2b` ya registró el equilibrio $(a_k, t_G(a_k))$, aplica el paso numérico `GROWTH_MIN_INCREMENT` sólo para avanzar al siguiente punto de la curva, donde se re-estimará $t_G(a_{k+1})$.
4. **`CR4.4` (control de progreso real XFEM):** comprueba que el incremento no sea nulo, no quede por debajo de $\Delta a_{\min}$ y corte al menos un elemento nuevo en la malla XFEM. Si dos longitudes nominales distintas producen exactamente el mismo corte discreto, detiene el bucle como «parada: sin progreso» (`CR_NP`); en caso contrario entrega $\delta\Gamma$ a `CR5`.

### 6.2 Pasos

**Paso 0. Punto de partida.** La grieta de iniciación y su carga, de las fases 1 y 2. El primer dato que se informa es el diagnóstico del apartado 4.1.

**Paso 1. Estado de referencia.** Se resuelve el modelo con la grieta actual a carga unitaria. Sustituye al análisis «sin grieta». Se guarda con una clave que identifica la geometría de la grieta, como hace con el `.inp` la caché validada de F0-T1.

**Paso 2. Candidatos.** Desde la punta se generan incrementos de varias longitudes, entre `GROWTH_MIN_INCREMENT` (`None` = derivado de unas tres veces el tamaño de elemento junto a la punta, apartado 4.2) y `GROWTH_MAX_INCREMENT` (`None` = todo el ligamento que queda). En la primera versión la dirección es la del último tramo. Con dirección libre se añaden unos pocos ángulos alrededor.

**Paso 3. Criterio acoplado incremental.** Para cada dirección:

- $t_{SC}(\Delta a)$ sale de una sola lectura de tensiones del estado de referencia a lo largo del camino, con la regla de exclusión junto a la punta del apartado 4.2.
- $t_{EC}(\Delta a)$ necesita un análisis por longitud, con la grieta actual más el incremento. La energía liberada se calcula por Betti **entre los dos estados con grieta**, con las condiciones del apartado 4.2: misma malla, mismo dominio enriquecido, grieta antigua igual y caras abiertas.

**Paso 4. Umbrales.** `minimize_cc` devuelve una candidata evaluada $\Delta a^\star$ y su factor $t^\star$ entre los incrementos de tamaño al menos $\Delta a_{\min}$. La selección sigue la regla común de [02](02-arquitectura-y-configuracion.md#visualización), incluida la cota superior si se usa margen de ruido. La traza conserva el factor observado, las cotas y su incertidumbre. Se estima por separado el umbral de Griffith en la punta, $t_G=\sqrt{G_c/G}$. Si $\Delta a^\star$ cae en el límite inferior hay dos posibilidades:

- El mínimo está realmente en $\Delta a\to0$: el avance es continuo y la carga tiende a la de Griffith.
- El intervalo de búsqueda no llega lo bastante abajo.

Para llamar continuo al avance se piden dos cosas. Primera, que la carga deje de cambiar al reducir el límite inferior, hasta donde permita la resolución de la grieta XFEM. Segunda, que esa carga coincida con la de Griffith, $\sqrt{G_c/G}$, con la tasa en la punta estimada por extrapolación a partir de dos incrementos pequeños, $\Delta a$ y $2\Delta a$: $G\approx2\,G_{inc}(\Delta a)-G_{inc}(2\Delta a)$. Una carga que deja de cambiar pero no coincide con ese valor puede ser una meseta gobernada por la tensión o por la resolución. Si falla cualquiera de las dos condiciones, el paso se registra como «límite inferior no resuelto», no como crecimiento continuo.

Una meseta puede además ser coherente consigo misma y estar sesgada. Si cada extremo efectivo de la grieta XFEM tiene una incertidumbre del orden de un elemento, el error relativo de $G_{inc}$ es del orden de $h/\Delta a$, y con el incremento ligado a la malla, $\Delta a=3h$, no desaparece al refinar. Por eso se varían por separado el tamaño de elemento y el incremento, y $G_{inc}$ se contrasta con la media analítica, donde la hay, o con energías de una malla conforme.

La extrapolación elimina el error de primer orden en $\Delta a$ en una prolongación recta y suave, pero amplifica el ruido. Si las dos estimaciones de $G_{inc}$ tienen la misma desviación $\varepsilon$ y sus errores una correlación $\rho$, la de $G$ es $\sqrt{5-4\rho}\,\varepsilon$: entre $\varepsilon$ y $3\,\varepsilon$, y $\sqrt5\,\varepsilon\approx2.2\,\varepsilon$ si son independientes. Las dos estimaciones comparten el estado de referencia, así que no tienen por qué serlo. Si $\varepsilon$ es una cota de cada error y no una desviación típica, $3\,\varepsilon$ acota el de $G$; no acota el error de truncamiento ni el del modelo. En un quiebro la tasa media tiene además un término en $\sqrt{\Delta a}$ que esta extrapolación no elimina. Además $\varepsilon$ crece al reducir el incremento, porque la energía liberada es una diferencia cada vez más pequeña. Por eso la tolerancia de la comparación con Griffith se fija con el error observado frente a la integral $J$ del apartado 7.3, y la estimación no se usa para clasificar antes de ese contraste.

En la viga doble en voladizo controlada en desplazamiento, la apertura que satisface la energía para un incremento del 10 % de la longitud supera en un 9.8 % a la apertura de Griffith en la longitud inicial. Sobre la rama de Griffith, al pasar de $a$ a $1.1a$ la apertura de equilibrio aumenta un 21 % y la fuerza disminuye un 9.1 %.

**Paso 5. Decisión.** Se mantienen el control $t$ y la grieta de referencia hasta identificar cuál de los cuatro casos se aplica. La estabilidad se diagnostica a control fijo, según el apartado 4.1.

- **Hay un incremento admisible.** Se ha evaluado al menos uno con $t_{CC}(\Delta a)\le t$, dentro de la precisión declarada. Se mantiene $t$ y se aplica la regla de salto activa.
- **La punta es subcrítica y se puede subir el control.** Se necesita $t_G\gt t$ y una cota que descarte un valle admisible entre los incrementos ensayados. Para subir hasta $\min(t^\star,t_G)$ hay que descartar también un evento anterior a ese umbral dentro de la precisión fijada. Se explicita la hipótesis de la cota por celdas y qué permite afirmar el tramo por debajo de $\Delta a_{\min}$. Si manda $t^\star$, o los umbrales coinciden y hay una candidata finita admisible, se aplica la regla activa a $t=t^\star$ antes de consolidar. Si $t_G\lt t^\star$ pero la rama no es decreciente resuelta (la tensión bloquea $\Delta a_{\min}$ o $dG/da$ no es negativa ni está resuelta), no se pasa a crecimiento continuo: se informa «límite inferior no resuelto» (o «primer evento no resuelto» si falta la tendencia de $t_G$). La regla local toma el menor avance admisible. En una meseta el PMTE-SC puede elegir otro al minimizar la energía. [Fase 1, apartado 7](03-fase1-optimizacion.md)
- **La punta ya es crítica y ningún incremento resuelto es admisible.** Con $t_G\le t\lt t^\star$, si $G$ decrece sobre el primer paso y $t_{EC}(\Delta a_{\min})\gt t$, el candidato de parada cuasiestática está entre $a$ y $a+\Delta a_{\min}$. La tasa pasa del valor crítico o superior a otro inferior, dado que su media es subcrítica. Se registra el intervalo. Si se continúa sobre la rama estable, se reanuda en una longitud resuelta con su propio control de equilibrio. Si la tensión bloquea el paso o la tendencia de $G$ queda sin resolver, se registra «límite inferior no resuelto».
- **Primer evento no resuelto.** Si falta una estimación fiable de $t_G$, queda un posible valle anterior o el ruido impide ordenar los umbrales, se guarda el intervalo y se detiene el bucle a ese control.

Cuando manda $t_G$ sobre una rama continua estable, el paso numérico de partida es `GROWTH_MIN_INCREMENT`. El estudio puede reducirlo mientras lo permita la resolución. Primero se registra el equilibrio $(a_k,t_G(a_k))$ y su reacción. Tras pasar a $a_{k+1}$ se vuelve a estimar $t_G(a_{k+1})$ antes de incorporar ese punto a la curva. El paso numérico sirve para muestrear esa rama.

Las reglas de salto, cuando hay un incremento admisible. Se implementan dos y se comparan:

- **Local.** El menor incremento admisible: el menor $\Delta a$, no inferior al paso mínimo, con $t_{CC}(\Delta a)\le t$. Se comprueba siempre el criterio completo, tensión y energía, en el incremento elegido. Que en la punta $t^2\,G>G_c$ sólo garantiza la energía para incrementos suficientemente pequeños, no para el paso mínimo disponible, y no dice nada de la tensión: orienta, no decide. El incremento se obtiene de las evaluaciones ya hechas y, si hace falta, con una búsqueda de raíz. Repetida paso a paso, la regla da el candidato cuasiestático de parada. En una punta sobrecrítica devuelve casi siempre el paso mínimo, porque es el primero admisible: eso no es crecimiento continuo de equilibrio. Los pasos mínimos seguidos con el mismo control se agrupan como subpasos de un mismo episodio, y lo que se clasifica es el episodio.
- **Mínima energía.** Para cada dirección se obtienen del perfil los intervalos donde $t_{SC}(\Delta a)\le t$. Se hace un barrido de $G_c\,\Delta a-t^2R_1$ por unidad de espesor, seguido de una minimización acotada de cada valle detectado (sección áurea o Brent para mínimos). Se incluyen los extremos y el avance cero, y se reutilizan las energías ya evaluadas con esa grieta de referencia. Se compara el menor valor evaluado entre todas las direcciones. La resolución y los posibles valles entre muestras quedan en la traza. `GROWTH_MAX_INCREMENT` (`None` por defecto) abarca todo el ligamento. Minimizar esta energía a control fijo es un problema distinto del que resuelve `'crossing'`.

Si el mínimo de energía cae en el límite de la búsqueda:

| Límite | Qué se hace |
|---|---|
| Una ventana menor que el ligamento | Se amplía la ventana **sin cambiar la grieta de referencia** y se repite. No se consolida el tramo para seguir desde ahí: al consolidar cambia el campo de tensiones con el que se juzga el resto, y dos búsquedas seguidas con una ventana no equivalen a una con la ventana doble. Si no se puede ampliar, se registra «mínimo truncado», sin longitud final |
| El ligamento completo | El mínimo está en el extremo. Se distingue qué extremo es: un contorno exterior, un taladro, o el final de uno de varios ligamentos. No es lo mismo que perder la capacidad portante de la pieza. Con fuerza impuesta, además, la pieza cortada del todo no tiene equilibrio estático y su energía no se puede evaluar |

Con dirección libre hay que decir cómo se desempata. La regla local elige, a igual longitud, el ángulo de menor $t_{CC}$. La de mínima energía compara todos los pares de longitud y ángulo admisibles. Elegir primero el ángulo de menor $t_{CC}$ y después la longitud no equivale a minimizar la energía a carga fija.

- **Sin progreso.** Si el incremento elegido es nulo, es menor que el paso mínimo o no cambia la grieta que ve el modelo, el bucle termina con ese estado. Con XFEM, dos longitudes nominales distintas pueden cortar los mismos elementos: repetir el mismo corte no es avanzar.

**Paso 6. Consolidación.** Se incorpora el incremento a la grieta actual. Los incrementos posteriores se evalúan desde ese nuevo estado. Si su geometría, contorno, cargas y salidas coinciden, el ODB de la candidata consolidada sirve como nueva referencia.

**Paso 7. Registro.** Se guardan las geometrías antes y después, los dos umbrales, el control, las reacciones, el incremento pedido y el que representa XFEM, la dirección, los dos factores, las energías, $G_{inc}$, $G$ con su incertidumbre, la regla y la causa de salida. El incremento que da el umbral y el que se consolida se registran por separado. En la rama de Griffith, cada punto de equilibrio lleva el control y la reacción calculados en esa misma longitud. La reacción inmediatamente posterior a un avance a control fijo se identifica como tal. Cada episodio se clasifica por el tipo de avance (continuo o salto) y la evolución del control (creciente o constante) si la resolución lo permite.

**Paso 8. Parada.** Ligamento agotado, grieta que alcanza un contorno, carga máxima, número máximo de pasos, avance nulo, análisis fallido o energía de signo incoherente.

| Parada | Cómo se detecta |
|---|---|
| Ligamento agotado o contorno alcanzado | F2-T3 devuelve la longitud en material y un indicador de salida. Se consolida como máximo hasta la primera intersección con el contorno, también cuando el extremo coincide con él. Se registra si se alcanza un taladro o el borde exterior. La pérdida de capacidad portante requiere una comprobación propia. Un camino que sale y reentra es una candidata inválida |
| Carga máxima | La carga necesaria para seguir supera `GROWTH_MAX_LOAD`. Con `None` no hay límite |
| Número de pasos | `GROWTH_MAX_STEPS` |
| Avance nulo | El incremento elegido es menor que `GROWTH_MIN_INCREMENT`, o no cambia los elementos cortados |
| Parada dentro del paso mínimo o límite inferior no resuelto | Con $t_G\le t$ se aplican los dos diagnósticos del paso 5 y se registra su resolución |
| Primer evento no resuelto | El valor de $G$, un posible valle o la incertidumbre de los umbrales impiden identificar el siguiente evento |
| Análisis fallido o energía de signo incoherente | Error con el paso en que ocurre. No se sigue |

### 6.3 Cómo se estima $G$

| Método | Coste | Observación |
|---|---|---|
| Diferencia de energía entre incrementos pequeños y extrapolación del paso 4 | Hasta dos análisis adicionales por dirección diagnosticada cuando las dos longitudes aún no están en caché | El incremento debe superar la resolución medida en F1-T1. La extrapolación puede multiplicar el ruido de $G_{inc}$ hasta por 3 |
| `ENRRTXFEM` del enfoque VCCT | Un análisis aparte | No sale del análisis de corte geométrico: exige definir la grieta con el criterio VCCT. Depende del resultado de F1-T8 |
| Grieta convencional con integral $J$ en unas pocas longitudes | Modelos aparte | Referencia independiente: valida las otras dos y da el $G(l_c)$ de F3-T6 |

### 6.4 Coste

Como estimación para 10 pasos, `minimize_cc` requeriría entre 6 y 10 análisis con incremento por dirección y paso. Con una referencia nueva en cada paso, son de 70 a 110 análisis en dirección fija y de 310 a 510 con cinco direcciones, antes de estimar $G$. La extrapolación añade hasta dos análisis por paso y dirección diagnosticada si faltan en caché (hasta 130 en total en dirección fija). Para identificar el primer evento con dirección libre se diagnostican las direcciones que aún puedan gobernar. Reutilizar la candidata consolidada como referencia en los nueve pasos siguientes ahorra hasta nueve análisis. La regla de mínima energía añade su barrido y el refinamiento de los valles admisibles de cada dirección. La traza desglosa estos costes y los refinamientos de malla.

## 7. Comparación con los recursos de Abaqus

### 7.1 XFEM con VCCT, partiendo de la grieta de iniciación

| Paso | Detalle |
|---|---|
| 1 | Mismo modelo y malla. Grieta inicial con la geometría de $l_c$ |
| 2 | Propiedad de interacción con criterio de fractura VCCT y tenacidad $G_c$ |
| 3 | Dos experimentos distintos. Para medir el **disparo**: desplazamiento impuesto creciente desde cero, con el crecimiento activo. Para medir la **parada**: llevar la pregrieta hasta $t_c$ con el crecimiento desactivado y activarlo después manteniendo el control; la documentación describe un interruptor de la propagación por paso |
| 4 | Salidas: `PHILSM`, `PSILSM`, `STATUSXFEM`, `ENRRTXFEM`, `U`, `RF` |
| 5 | Reconstruir la longitud de grieta en cada incremento a partir de los campos de nivel y del estado de los elementos |
| 6 | Comparar: carga a la que empieza a crecer, curva carga–longitud, parada |

Qué se espera. Con la grieta de longitud $l_c$ ya presente, Abaqus empezará a propagarla cuando $t^2\,G(l_c)=G_c$, es decir, a $t=\sqrt{G_c/G(l_c)}$, **por debajo de $t_c$**. En el modelo semianalítico esa carga es 3.105, frente a $t_c=3.753$. No es una contradicción: confirma que a $t_c$ la grieta recién iniciada es inestable. Lo comparable es la curva $G(a)$ y el punto de parada. Si se deja propagar la pregrieta cargando desde cero, al llegar a $t_c$ ya no mide $l_c$, y su parada no es la del episodio que sigue a la iniciación: por eso son dos experimentos.

Dos cautelas sobre la referencia. Si la estimación de $G$ de F3-T2 sale de `ENRRTXFEM`, no es independiente de este cálculo. Y la tolerancia del criterio VCCT, que por defecto admite superar la tenacidad en un 20 % según el dosier [R4](anexos/investigacion/R4-abaqus-capacidades.md), equivale a un 9.5 % en el factor de carga: hay que reducirla para poder pedir un 5 %.

Dificultades previstas: recortes de incremento en el tramo inestable. Abaqus tiene una tolerancia específica para crecimiento inestable; hay que estudiar su efecto.

Cuidado con el paso 5. La longitud de la grieta propagada no se lee directamente:

- Abaqus documenta `PSILSM` como la distancia al frente **inicial**. No está comprobado que siga al frente cuando la grieta avanza ([R4](anexos/investigacion/R4-abaqus-capacidades.md)).
- `STATUSXFEM` dice qué elementos están agrietados, del todo o en parte. Un valor intermedio no es una fracción de longitud.
- Los nodos donde un campo de nivel no está definido llevan un valor de relleno. En los ODB leídos es $-3.4\cdot10^{38}$; la documentación no lo fija. Hay que enmascarar cualquier valor fuera de rango antes de interpolar: si no, aparece un cruce por cero que no existe ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)).

Por eso, antes de usar la reconstrucción se comprueba en un caso pequeño qué variables cambian al propagarse la grieta. Y la longitud se informa como un **intervalo**: desde el borde del último elemento agrietado del todo hasta el borde del elemento que contiene la punta.

### 7.2 XFEM cohesivo, partiendo del sólido sin grieta

Inicio por tensión principal máxima igual a $\sigma_c$ y evolución con energía $G_c$. Se compara la carga de inicio con $t_c$. Es la comparación clásica entre zona cohesiva y FFM. Necesita estabilización viscosa, cuyo efecto hay que acotar. Nivel Ampliación.

### 7.3 Grieta convencional con integral $J$

F3-T2 prepara modelos auxiliares con grieta convencional y malla adaptada en dos o tres longitudes. Se obtiene $J$ a carga unitaria y se contrasta con la extrapolación de $G$ para fijar su tolerancia. F3-T1, F3-T3 y F3-T6 reutilizan esa referencia. La malla conforme se prepara fuera del bucle de crecimiento.

## 8. Diseño en el código

| Pieza | Contenido |
|---|---|
| `modGrowth.py` | Función de crecimiento que recibe la grieta, el modelo y la configuración, y devuelve la historia |
| `FFM_Crack` | La versión de varios tramos de F2-T2: tramos consolidados y tramos candidatos |
| `Compute_crit_factor_FFM` | El estado de referencia pasa a ser «modelo con los tramos consolidados». Si no hay ninguno, coincide con el actual |
| Trabajo de Betti | Resolver las mismas claves físicas de F0-T4 en los ODB de referencia y candidata. Identificar las instancias auxiliares de cada modelo con el contrato de F2-T2, aunque cambien sus nombres o su número entre estados |
| Caché | Clave del estado de referencia: hash del `.inp`, del paso y de la geometría consolidada. Amplía la caché validada de F0-T1 |
| Jobs | F3-T1 asigna nombres por papel al estado intacto, a la referencia con grieta y a la candidata. Sólo se borran los archivos cuyo nombre base coincide con el del job que se relanza. `CrackResults` recibe la ruta al ODB de la candidata. F2-T1 ya restaura la carpeta de trabajo al salir |
| Banderas | `GROWTH_DIRECTION`, `GROWTH_JUMP_RULE`, `GROWTH_MAX_STEPS`, `GROWTH_MIN_INCREMENT` (`None` = derivado de $3h$), `GROWTH_MAX_INCREMENT` (`None` = ligamento restante) y `GROWTH_MAX_LOAD`. F3-T6 compara XFEM-VCCT mediante su propio script. [Configuración de 02](02-arquitectura-y-configuracion.md) |
| Visualización | Curva carga–longitud y trayectoria sobre el modelo. Es una ampliación de `CrackResults`, que hoy sólo dibuja la longitud frente al factor y la componente `S22` |
| Issue #6 | ODB propio con un *frame* por iteración del algoritmo, marcado como iteración y no como tiempo físico |

## 9. Plan paso a paso

### Árbol principal por etapas (`F3-E1`–`F3-E4`)

La implantación de la Fase 3 se organiza en cuatro etapas secuenciales para validar la física del estado de referencia y de $G$ antes de lanzar historiales largos de crecimiento:

```mermaid
flowchart TD
    E0(["Prerrequisitos de Fases 0–2<br/>F0-T4 (contorno físico), F1-T3 (energía con signo)<br/>y F2-T2/T3 (geometría y tensiones por tramos)"])
    E1["F3-E1. Base del núcleo y diagnóstico<br/>F3-T1 (referencia con grieta) + F3-T2 (estabilidad y ref. J)"]
    E2["F3-E2. Motor de crecimiento y reglas de salto<br/>F3-T3 (bucle fijo) + F3-T4 (PMTE-SC) + F3-T8 (dirección libre)"]
    E3["F3-E3. Validación y comparadores de Abaqus<br/>F3-T5 (casos Mínimo/Objetivo) + F3-T6 (VCCT) + F3-T7 (cohesivo)"]
    E4["F3-E4. Salidas y documentación<br/>F3-T9 (traza, figuras, ODB) + F3-T10 (wiki y guías)"]

    E0 --> E1 --> E2 --> E3 --> E4

    classDef inOut fill:#f1f5f9,stroke:#475569,color:#0f172a,stroke-width:1.5px;
    classDef etapa fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px;

    class E0 inOut;
    class E1,E2,E3,E4 etapa;
```

**Paso a paso por etapas (`F3-E1`–`F3-E4`):**

1. **`F3-E1` — Base del núcleo y diagnóstico (`F3-T1`, `F3-T2`):**
   - **Entra:** el núcleo de Fase 2 con grietas por tramos, el contorno físico de `F0-T4` y la energía con signo de `F1-T3`.
   - **Se hace:** generaliza el estado de referencia al modelo con grieta consolidada (`F3-T1`), verifica la prueba de aditividad $RE(a\to a+b)$ y calibra la extrapolación de $G$ frente a modelos conformes con integral $J$ (`F3-T2`).
   - **Sale:** `Compute_crit_factor_FFM` lista para avances incrementales y diagnóstico de estabilidad en cada iniciación.
2. **`F3-E2` — Motor de crecimiento y reglas de salto (`F3-T3`, `F3-T4`, `F3-T8`):**
   - **Entra:** la evaluación incremental validada de `F3-E1`.
   - **Se hace:** construye `modGrowth.py` en dirección fija con la regla `'local'` (`F3-T3`), añade la regla PMTE-SC `'min_energy'` (`F3-T4`) y extiende el bucle a dirección libre (`F3-T8`).
   - **Sale:** motor completo capaz de generar historias $t(a)$ y trayectorias rectas o curvas.
3. **`F3-E3` — Validación y comparadores de Abaqus (`F3-T5`, `F3-T6`, `F3-T7`):**
   - **Entra:** el motor `modGrowth.py` y la referencia de integral $J$ de `F3-T2`.
   - **Se hace:** ejecuta los casos de referencia (grieta central, viga doble, placa con taladro, circona PMTE-SC, grieta inclinada y trayectoria curva en `F3-T5`) y los contrastes independientes con XFEM-VCCT (`F3-T6`) y XFEM cohesivo (`F3-T7`).
   - **Sale:** evidencia cuantitativa frente a soluciones analíticas, bibliografía y recursos nativos de Abaqus.
4. **`F3-E4` — Salidas y documentación (`F3-T9`, `F3-T10`):**
   - **Entra:** las trazas e historias validadas de `F3-E3`.
   - **Se hace:** cierra las figuras de `CrackResults` (curva $t(a)$ y trayectoria), el ODB opcional del issue #6 (`F3-T9`) y actualiza la wiki bilingüe, ejemplos y `AGENTS.md` (`F3-T10`).
   - **Sale:** Fase 3 entregada y documentada.

### Subárbol de dependencias entre tareas (`F3-T1`–`F3-T10`)

```mermaid
flowchart TD
    subgraph PRE["Prerrequisitos"]
        direction LR
        P["F2-T2 y F2-T3<br/>Geometría y tensiones por tramos"]
        C["F0-T4<br/>Contorno físico por instancia/etiqueta"]
        I["F1-T3<br/>Iniciación y energía con signo"]
    end

    subgraph S1["Etapa F3-E1 · Núcleo y diagnóstico"]
        direction LR
        T1["F3-T1<br/>Referencia con grieta"]
        T2["F3-T2<br/>Estabilidad y referencia J"]
    end

    subgraph S2["Etapa F3-E2 · Motor de crecimiento"]
        direction LR
        T3["F3-T3<br/>Bucle en dirección fija"]
        T4["F3-T4<br/>Regla de mínima energía (PMTE-SC)"]
        T8["F3-T8<br/>Dirección de crecimiento"]
    end

    subgraph S3["Etapa F3-E3 · Validación y comparadores"]
        direction LR
        T5m["F3-T5 · Mínimo<br/>Grieta central, viga doble y taladro"]
        T5c["F3-T5 · Objetivo<br/>Circona con PMTE-SC"]
        T5d["F3-T5 · Objetivo<br/>Grieta inclinada y curva"]
        T6["F3-T6<br/>Comparación XFEM-VCCT"]
        T7["F3-T7<br/>Comparación XFEM cohesivo"]
    end

    subgraph S4["Etapa F3-E4 · Salidas y documentación"]
        direction LR
        T9["F3-T9<br/>Salida de resultados"]
        T10["F3-T10<br/>Documentación"]
    end

    P --> T1
    C --> T1
    I --> T2
    T1 --> T3
    T2 --> T3
    T3 --> T4
    T3 --> T5m
    T3 --> T9
    T2 --> T6
    T3 -.->|"historia para comparar"| T6
    T6 --> T7
    P --> T8
    T5m --> T8
    T4 --> T5c
    T8 --> T5d
    T5m --> T10
    T5c -.-> T10
    T5d -.-> T10
    T6 -.-> T10

    classDef pre fill:#f1f5f9,stroke:#475569,color:#0f172a,stroke-width:1.3px;
    classDef min fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.4px;
    classDef obj fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.4px;
    classDef amp fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:1.3px;

    class P,C,I pre;
    class T1,T2,T3,T5m,T9,T10 min;
    class T4,T5c,T5d,T6,T8 obj;
    class T7 amp;
```

### F3-T1. Estado de referencia con grieta

| | |
|---|---|
| **Para qué** | Es lo que le falta a la rama de Israel para ser un cálculo de avance |
| **Pasos** | 1. Generalizar `ensure_uncracked_job` a una función de referencia que resuelve o reutiliza el estado consolidado. Conservar la entrada para el caso sin grieta. Asignar nombres de job por papel, limitar el borrado al nombre base exacto y entregar a `CrackResults` la ruta de la candidata. 2. Leer el perfil de tensiones del ODB de referencia con F2-T3, admitiendo una distancia de exclusión en la punta. 3. Calcular el trabajo de Betti entre referencia y candidata y aplicar la regla del signo de F1-T3. 4. Calcular $DE$ sólo sobre los tramos nuevos en material según F2-T2 y F2-T3. 5. Incluir la geometría consolidada en la clave de caché. 6. Medir el campo junto a la punta XFEM y fijar la distancia de exclusión y el paso mínimo del apartado 4.2. 7. Variar por separado $h$ y $\Delta a$ y contrastar $G_{inc}$ con la media analítica cuando exista. Para el límite en la punta se comparte la referencia $J$ de F3-T2 |
| **Entregable** | `Compute_crit_factor_FFM` generalizada y pruebas |
| **Aceptación** | Sin tramos consolidados reproduce los valores de referencia. Con una grieta consolidada de longitud $a$ y un incremento $b$, la suma de energías liberadas en dos pasos iguala a la de un paso de longitud $a+b$, con una diferencia del orden del redondeo. La energía del estado intermedio se cancela, así que una diferencia mayor no es ruido: delata que Abaqus no representa igual una grieta de dos tramos que una de uno, un cierre de caras o un fallo en el cálculo. Esta prueba comprueba la coherencia entre estados (no detecta por sí sola un signo invertido ni una escala duplicada, que se contrastan con los estados de referencia, y tampoco mide la precisión en la punta, paso 7). La energía disipada de un incremento no incluye la longitud consolidada ni tramos fuera del material. Con el criterio puntual en un perfil exterior decreciente y resuelto en modo I, se comparan exclusiones de uno y dos elementos frente al extremo (informando «no resuelto» si la exclusión queda sin justificar); además se comprueba la recuperación de un mínimo interior en un perfil con mínimo interior conocido |
| **Abaqus** | Sí |
| **Confirmación** | **Sí**: cambia la función central |

**Comprobación de las instancias XFEM para F3-T1.** Usar el mismo contorno físico bajo la misma carga y condiciones en la referencia con grieta consolidada y en la candidata con el avance. Resolver las claves por separado en ambos ODB y comprobar que el conjunto físico esperado coincide. Si falta un nodo físico o su identidad es ambigua, detener la evaluación con el campo, nodo y estado afectados. Comparar $RE(a\to a+b)$ con el balance energético independiente y aplicar también la prueba de aditividad de [07](07-validacion-y-pruebas.md#71-invariantes). Registrar qué instancias y campos auxiliares están presentes en cada ODB. Repetir con la referencia reutilizada desde caché para comprobar que la correspondencia sigue siendo válida. Los nombres auxiliares generados no sustituyen a la geometría consolidada ni a la selección física en la identidad del estado cuando ésta cambia el modelo resuelto.

### F3-T2. Diagnóstico de estabilidad

| | |
|---|---|
| **Para qué** | Saber, con cada resultado de iniciación, si la grieta sigue |
| **Pasos** | 1. Para la grieta de iniciación de longitud $a$, calcular $R_1(\Delta a)=RE_0(a+\Delta a)-RE_0(a)$ con ambas energías referidas al mismo estado intacto. Es la misma diferencia de energías potenciales que entre dos estados con grieta, si coinciden controles, malla y representación de la grieta. Así F3-T2 puede avanzar aunque F3-T1 siga abierta. 2. Construir los modelos con integral $J$ del apartado 7.3 y contrastar la extrapolación en dos o tres longitudes, variando por separado malla e incremento. 3. Informar $t_c^2G/G_c$, su incertidumbre y la clasificación del apartado 4.1. Cerca de 1 se necesita además el signo de la pendiente de $G$ a control fijo |
| **Entregable** | Campo nuevo en el resultado y línea en la salida de los ejemplos |
| **Aceptación** | Antes de clasificar, el cambio de $G$ al reducir el incremento y la diferencia frente a $J$ quedan dentro de la tolerancia acordada (propuesta inicial, 5 %). Si la incertidumbre impide decidir, se registra el diagnóstico indeterminado. En la placa con taladro se informa de la diferencia respecto al 1.46 del modelo semianalítico, cuya rama energética sólo se ha contrastado con Abaqus en una longitud |
| **Abaqus** | Sí |
| **Confirmación** | No si es una función aparte |

### F3-T3. Bucle de crecimiento en dirección fija

| | |
|---|---|
| **Para qué** | La historia carga–longitud completa |
| **Pasos** | Los del apartado 6, con la regla local y dirección fija |
| **Entregable** | `modGrowth.py`, un ejemplo y la figura carga–longitud |
| **Aceptación** | Ver el apartado 10 |
| **Abaqus** | Sí |
| **Confirmación** | No. Es un módulo nuevo |

### F3-T4. Regla de mínima energía

| | |
|---|---|
| **Para qué** | Contrastar la regla del grupo de Sevilla con la regla local en los tramos inestables |
| **Pasos** | 1. Con la misma referencia y a control fijo, aplicar el barrido y la minimización acotada del paso 5 a los tramos admisibles en tensión. Comparar con el avance cero. 2. Contrastar el salto con la parada local y la cota por balance. 3. Comprobar la selección cuando se alcanza $t^\star$ y hay varias longitudes empatadas en factor |
| **Entregable** | Opción de configuración y nota comparativa |
| **Aceptación** | A igualdad de candidatas, ambas reglas dan el mismo primer umbral. La elección de longitud concuerda con la función que minimiza cada regla. En la circona se compara la tensión crítica frente a la longitud inicial y se cuantifica la diferencia con el salto del modelo de muelles según el apartado 10 |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F3-T5. Validación

El nivel Mínimo cubre la grieta central, la viga doble en voladizo y la placa con taladro tras F3-T3. En el nivel Objetivo, la circona requiere la regla de F3-T4. La grieta inclinada y la trayectoria curva requieren la dirección libre de F3-T8. Incluye la **creación y archivo de los archivos `.inp` de prueba** (con su geometría, malla, cargas y condiciones de contorno) para cada caso nuevo del apartado 10 con el fin de confirmar que el bucle de crecimiento funciona correctamente. Se usa Abaqus.

### F3-T6. Comparación con XFEM-VCCT de Abaqus

| | |
|---|---|
| **Pasos** | Los del apartado 7.1, a partir del caso oficial de la placa con taladro |
| **Entregable** | Script de comparación y figura con las dos curvas |
| **Aceptación** | La carga a la que Abaqus empieza a propagar la grieta coincide con $\sqrt{G_c/G(l_c)}$ dentro del 5 %, con la tolerancia del criterio VCCT reducida lo necesario y habiendo refinado malla e incrementos. $G(l_c)$ es la tasa a carga unitaria y sale de una vía independiente del VCCT de Abaqus: la estimación de F3-T2 por diferencia de energías, ya contrastada, o la integral $J$ del apartado 7.3. Se explica cualquier diferencia en la parada. Es una comparación entre dos formulaciones del mismo programa, no una validación externa |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F3-T7. Comparación con XFEM cohesivo

Apartado 7.2. Nivel Ampliación.

### F3-T8. Dirección de crecimiento

| | |
|---|---|
| **Pasos** | 1. Construir candidatos angulares con F2-T3. 2. Comparar umbrales y aplicar por dirección la regla activa del paso 5. 3. Ensayar una grieta inclinada con signos opuestos de $K_{II}$ y después un caso con trayectoria curva |
| **Aceptación** | Con tenacidad constante, se compara el ángulo del primer avance en una grieta inclinada con el de máxima tasa de liberación de energía del quiebro infinitesimal al mismo cociente de modos. Se informa también del ángulo de máxima tensión circunferencial. Se reducen por separado incremento, paso angular y malla con las tolerancias propuestas en el apartado 10. [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992) |
| **Abaqus** | Sí |

### F3-T9. Salida de resultados

Traza y figuras como mínimo. ODB propio como ampliación, para el issue #6.

### F3-T10. Documentación

Página nueva de la wiki sobre crecimiento, en ambos idiomas, guía del ejemplo, README y `AGENTS.md`.

## 10. Validación

| Caso | Referencia | Qué valida | Criterio |
|---|---|---|---|
| Grieta central en placa a tracción | $G=\pi\sigma^2a/E'$, con $a$ la semilongitud. Si cada punta avanza $\delta$, la longitud nueva es $2\delta$ y $G_{inc}=\dfrac{\pi\sigma^2}{E'}\left(a+\dfrac{\delta}{2}\right)$. Son fórmulas de placa infinita con la tensión remota fija | Tres cosas distintas: $G_{inc}$ para avances fijados, el límite de Griffith y el mínimo finito del criterio | $G_{inc}$ a menos del 3 % de la fórmula, donde el tamaño de la placa lo permita. El mínimo del criterio se compara con su propio valor analítico, no con Griffith |
| El mismo caso con los datos de [Ambikakumari y coautores (2023)](10-referencias.md#ambikakumari2023) | Placa de 80 × 60 mm, circona, $E=210$ GPa, $\nu=0.22$, $\sigma_c=564$ MPa, $G_c=476$ J/m², deformación plana | Tensión crítica frente a longitud inicial y salto aceptado por PMTE-SC | Reproducir la tendencia con la longitud inicial, cuantificar la diferencia en el salto y acotar la diferencia en tensión crítica respecto a los muelles de interfase. Propuesta, menos del 10 % |
| Placa con taladro | [Anexo A](anexos/A-benchmark-semianalitico.md): $G(a)$ y cociente 1.46 | Continuidad entre iniciación y crecimiento | Comparación informativa: la rama energética del modelo sólo está contrastada con Abaqus en una longitud |
| Viga doble en voladizo | Con apertura total $\delta$ fijada, brazo de canto $h$ y tensión plana, $G=3E h^3\delta^2/(16a^4)$. En deformación plana se usa $E'$ | Rama estable bajo desplazamiento impuesto | Asociar a cada $a$ su apertura y su reacción de equilibrio. Se compara además un incremento finito con la media integrada. Diferencia propuesta inferior al 5 % tras la corrección de giro en la raíz |
| Grieta inclinada | Máxima tasa de liberación de energía del quiebro al cociente de modos del ensayo. [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992) | Ángulo y signo del primer avance | Propuesta de cambio inferior a $2^\circ$ entre los dos últimos refinamientos de ángulo, incremento y malla por separado, y diferencia menor de $5^\circ$ respecto a la referencia energética |
| Trayectoria curva | Placa con taladros de [Bittencourt y coautores (1996)](10-referencias.md#bittencourt1996) | Trayectoria | Comparación cualitativa. Hay que recuperar la geometría antes de fijar el caso |

Convención de la grieta central. La energía disipada usa la longitud nueva total, $2\delta$: por eso `evaluate_DE` tiene que sumar los dos tramos candidatos (F2-T2). En un modelo de media placa con simetría hay una sola punta, la longitud nueva es $\delta$ y la energía liberada es la mitad: $G_{inc}$ no cambia.

Por qué el mínimo del criterio en la grieta central no es Griffith. $G_{inc}$ crece con el avance, así que la energía prefiere un avance finito: $t_{EC}(\delta)/t_G(a)=(1+\delta/2a)^{-1/2}$, menor que 1. Quien lo limita es la tensión. Con el campo exacto delante de la grieta, $t_{SC}=(\sigma_c/\sigma)\sqrt{1-a^2/(a+\delta)^2}$. El mínimo está donde se cruzan, en un avance finito, y su carga queda por debajo de la de Griffith. La diferencia es pequeña si la grieta es larga frente a $l_{ch}$, pero no es un error del cálculo.

Para el caso de la circona se reproducen la media placa, el control remoto y la definición de avance de la fuente. En su figura se distinguen los tanteos rechazados de los aceptados. La comparación recoge la diferencia entre el modelo de muelles con elementos cuadráticos y el corte XFEM.

En la viga doble, la longitud efectiva $a+0.64h$ recoge el giro en la raíz en el modelo de Kanninen con ligamento intacto largo. La sustitución es exacta a fuerza fijada dentro de ese modelo. A apertura fijada reproduce la corrección hasta primer orden en $h/a$. A un cociente mayor se usa la expresión completa de la ecuación 11a. [Kanninen (1973)](10-referencias.md#kanninen1973)

Nivel de cada caso. Son de nivel Mínimo la grieta central, la viga doble en voladizo y la placa con taladro: entre las tres cubren un tramo inestable, uno estable y el paso de la iniciación al crecimiento. El caso de la circona, la grieta inclinada y la trayectoria curva son de nivel Objetivo; los dos últimos necesitan F3-T8.

Los criterios son propuestas a acordar con Israel.

## 11. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| $G$ estimada con ruido | Clasificación dudosa cerca de $t^2G=G_c$ | Incrementos por encima de la resolución medida, regresión con varios incrementos y referencia con integral $J$ |
| Coste | Cientos de análisis | Dirección fija primero; presupuesto por paso; malla más gruesa lejos de la grieta |
| La grieta XFEM de varios tramos no se comporta como se espera | Energías incoherentes | Prueba de aditividad de F3-T1 antes de construir el bucle |
| El campo junto a la punta XFEM no es singular | Factor tensional dependiente de la malla en incrementos pequeños; avance continuo mal clasificado | Regla de exclusión, paso mínimo y condición $h\ll l_{ch}/(2\pi)$ del apartado 4.2, medidos en F3-T1 |
| Confundir un salto con un paso numérico | Interpretación física errónea | Registrar el tipo de cada episodio y distinguir el paso numérico de la rama de Griffith del salto predicho |
| Subir el control habiendo pasado por un evento anterior | Historia de carga errónea | Comparar siempre los dos umbrales del paso 4 y admitir la salida «primer evento no resuelto» |
| Sobreinterpretar la parada | Predicción sin base dinámica | Informar candidato cuasiestático y cota superior; citar la limitación |
| La comparación con Abaqus no converge | F3-T6 incompleto | Control por desplazamiento, tolerancia de crecimiento inestable, estabilización acotada |

## 12. Preguntas para Israel

1. ¿Está de acuerdo en que FFMcracking gobierne el bucle de crecimiento y que XFEM–VCCT de Abaqus se use sólo como comparador independiente (guion aparte, no un segundo motor)? Dentro del bucle propio, ¿seguimos el criterio acoplado clásico, el PMTE-SC o comparamos ambos?
2. ¿Se retoma su rama `5-calculate-advancing-cracks` o se rehace sobre `main`? Hoy la rama no se puede importar ([04](04-fase2-generalizacion.md), apartado 9.2); la propuesta es rehacerla conservando su diseño.
3. ¿Hay acceso al código PMTE-SC del grupo para comparar en el caso de Griffith?
4. ¿Interesa guardar los resultados en un ODB (issue #6) en esta fase?
5. ¿Qué caso de trayectoria curva prefiere como demostración?

## 13. Referencias de esta fase

FFM tras la iniciación: [Leguillon (2002)](10-referencias.md#leguillon2002) · [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016) · [Weißgraeber, Hell y Becker (2016)](10-referencias.md#weissgraeberhell2016) · [Sapora y Cornetti (2018)](10-referencias.md#sapora2018stability) · [García y coautores (2014)](10-referencias.md#garcia2014crossply) · [Mantič y García (2012)](10-referencias.md#mantic2012) · [Li y Leguillon (2018)](10-referencias.md#li2018) · [Leguillon y coautores (2015)](10-referencias.md#leguillon2015)

PMTE-SC e interfases elásticas: [Mantič (2014)](10-referencias.md#mantic2014) · [Muñoz-Reja, Mantič y Távara (2022)](10-referencias.md#munozreja2022) · [Muñoz-Reja y coautores (2016)](10-referencias.md#munozreja2016) · [Muñoz-Reja y coautores (2020)](10-referencias.md#munozreja2020) · [Ambikakumari y coautores (2023)](10-referencias.md#ambikakumari2023) · [Pimentel y coautores (2025)](10-referencias.md#pimentel2025)

LEFM y estabilidad: [Griffith (1921)](10-referencias.md#griffith1921) · [Irwin (1957)](10-referencias.md#irwin1957) · [Francfort y Marigo (1998)](10-referencias.md#francfort1998) · [Negri y Ortner (2008)](10-referencias.md#negri2008) · [Chao Correas y coautores (2024)](10-referencias.md#chaocorreas2024)

Dirección: [Erdogan y Sih (1963)](10-referencias.md#erdogan1963) · [Hussain, Pu y Underwood (1974)](10-referencias.md#hussain1974) · [Nuismer (1975)](10-referencias.md#nuismer1975) · [Gol'dstein y Salganik (1974)](10-referencias.md#goldstein1974) · [Cotterell y Rice (1980)](10-referencias.md#cotterell1980) · [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992)

Algoritmos de propagación y XFEM: [Bittencourt y coautores (1996)](10-referencias.md#bittencourt1996) · [Moës, Dolbow y Belytschko (1999)](10-referencias.md#moes1999) · [Stolarska y coautores (2001)](10-referencias.md#stolarska2001)

Zona cohesiva frente a FFM: [García, Paggi y Mantič (2014)](10-referencias.md#garcia2014czm) · [Cornetti, Sapora y Carpinteri (2016)](10-referencias.md#cornetti2016) · [Doitrand, Estevez y Leguillon (2019)](10-referencias.md#doitrand2019czm) · [Martin y coautores (2016)](10-referencias.md#martin2016)

Soluciones de referencia: [Tada, Paris e Irwin (2000)](10-referencias.md#tada2000) · [Kanninen (1973)](10-referencias.md#kanninen1973)

Abaqus: [XFEM](10-referencias.md#abaqusxfem) · [XFEM con VCCT](10-referencias.md#abaqusvcct) · [XFEM cohesivo](10-referencias.md#abaquscohesive) · [caso oficial de la placa con taladro](10-referencias.md#abaqusbenchmark)

Dosieres: [R7](anexos/investigacion/R7-crecimiento-grieta.md) · [R4](anexos/investigacion/R4-abaqus-capacidades.md) · [R1](anexos/investigacion/R1-grupo-us.md)
