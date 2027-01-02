# 04. Fase 2 — Generalización

[← Índice del plan](README.md) · Anterior: [03 Fase 1](03-fase1-optimizacion.md) · Siguiente: [05 Fase 3 →](05-fase3-crecimiento-de-grieta.md)

Punto 2 de la hoja de ruta: *generalizar la librería para usarla con otras geometrías*. Este documento explica qué conceptos cambian con cada tipo de geometría y de grieta, y qué exige cada uno al código.

## 1. Objetivo y entregables

**Objetivo.** Que FFMcracking deje de estar atado a una placa con taladro y una grieta recta de longitud variable.

| Entregable | Nivel |
|---|---|
| Núcleo robusto para modelos 2D generales: espesor, signo de la energía, varias instancias, comprobación de hipótesis | Mínimo |
| Grietas de varios segmentos y tensiones sobre caminos generales, con el diseño de la rama `5-calculate-advancing-cracks` | Mínimo |
| Grieta definida por punto de inicio, ángulo y longitud, con optimización del ángulo | Mínimo |
| Un caso nuevo validado con concentrador singular (entalla en V) | Mínimo |
| Criterio tensional intercambiable: puntual, promediado y combinado tensión–cortante | Objetivo |
| Competencia entre una grieta y dos simétricas | Objetivo |
| Reproducción de las predicciones lineales del grupo de Sevilla (placas de PMMA con taladro; no validación independiente) | Objetivo |
| Menú / selector interactivo de modelo `.inp` en Abaqus/CAE (con «Ejemplo 2» por defecto y omisión automática en `noGUI`) | Objetivo |
| Tenacidad dependiente del modo | Ampliación |
| Tensiones residuales y carga no proporcional | Ampliación |
| Grietas de interfase | Ampliación |
| Estudio de viabilidad en 3D | Ampliación |

Las grietas de varios segmentos son de nivel Mínimo por dos motivos. La optimización del ángulo se apoya en la extracción de tensiones sobre caminos generales, que llega con ellas. Y las fases 3 y 4 las necesitan desde su propio nivel Mínimo: sin tramos consolidados y tramos candidatos no hay crecimiento ni trayectorias. El hito H4 de [08](08-cronograma-hitos-y-riesgos.md) ya las incluía.

## 2. Qué significa generalizar

Hay seis ejes independientes. La columna de casos verificados describe lo comprobado en los ejemplos del repositorio, no límites rígidos del núcleo: `src/` ya admite segmentos rectos 2D arbitrarios e importa otros modelos `.inp` sin validar su admisibilidad.

| Eje | Casos verificados hasta hoy | Hacia dónde |
|---|---|---|
| **El modelo** | Una instancia, espesor 1, desplazamiento impuesto, tensión plana | Varias instancias, cualquier espesor, cargas y desplazamientos, deformación plana |
| **La grieta** | Un segmento recto entre dos puntos; sólo varía la longitud | Punto de inicio, ángulo, varios segmentos, grieta interior, varias grietas |
| **El criterio** | Tensión normal puntual; $G_c$ constante | Variantes tensionales y energéticas intercambiables |
| **La carga** | Proporcional a un factor | Estado fijo más carga variable |
| **El material** | Homogéneo e isótropo | Interfases y capas con propiedades propias |
| **La dimensión** | 2D | 3D como estudio de viabilidad |

Para organizar la generalización sin mezclar dependencias, el alcance se divide en **tres bloques progresivos** (cada uno se apoya en el anterior):

1. **Bloque Mínimo (base obligatoria):** endurecer el núcleo 2D (`F2-T1`), introducir grietas de varios tramos + tensiones rotadas (`F2-T2`/`F2-T3`), optimizar inicio/ángulo/longitud con `'nested'` (`F2-T4`) y validar en una entalla en V (`F2-T7-M`).
2. **Bloque Objetivo (amplitud de modelos y usabilidad):** añadir criterios tensionales intercambiables (`F2-T5`), comparar 1 grieta frente a 2 simétricas (`F2-T6`), reproducir placas de PMMA (`F2-T7-O`) y ofrecer el menú selector de `.inp` en GUI (`F2-T13`).
3. **Bloque Ampliación (opcional según tiempo):** mixticidad energética (`F2-T8`), carga no proporcional/residual (`F2-T9`), interfases 2D (`F2-T10`) y estudio de viabilidad 3D (`F2-T11`).

```mermaid
flowchart TD
    subgraph N1["Nivel Mínimo (base generalizable)"]
        A1["Núcleo robusto 2D (F2-T1)"]:::min
        A4["Grieta multi-tramo y tensiones rotadas (F2-T2, T3)"]:::min
        A2["Familias y optimización 'nested' (F2-T4)"]:::min
        A3["Validación entalla en V (F2-T7-M)"]:::min
        A1 --> A4 --> A2 --> A3
    end

    subgraph N2["Nivel Objetivo"]
        B2["Criterios intercambiables (F2-T5)"]:::obj
        B3["Competencia 1 vs. 2 grietas (F2-T6)"]:::obj
        B4["Casos Objetivo y PMMA (F2-T7-O)"]:::obj
        B5["Menú selector .inp en GUI (F2-T13)"]:::obj
    end

    subgraph N3["Ampliaciones opcionales"]
        C1["Mixticidad (F2-T8) · Carga no prop. (F2-T9)"]:::amp
        C2["Interfases 2D (F2-T10) · Viabilidad 3D (F2-T11)"]:::amp
    end

    N1 --> N2
    N2 --> N3

    classDef min fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef obj fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef amp fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
```

## 3. Conceptos por tipo de concentrador

Lo que distingue a un concentrador de otro es **cómo se comportan la tensión y la energía incremental para grietas cortas**. De ahí salen la forma de las curvas, dónde cae el mínimo y qué ocurre después.

![Tensión y factores críticos según el concentrador](figuras/concentradores-exponentes.png)

| Concentrador | Tensión sin grieta | $t_{SC}$ para $l\to0$ | $G_{inc}$ para $l\to0$ | $t_{EC}$ para $l\to0$ | Tras el salto |
|---|---|---|---|---|---|
| **No singular**: taladro, elipse, entalla en U, probeta lisa a flexión | Finita, con gradiente | Constante | $\propto l$ | $\propto l^{-1/2}$ | Habitualmente inestable |
| **Singular débil**: entalla en V, esquina reentrante | $\propto r^{\lambda-1}$, con $\tfrac12<\lambda<1$ | $\propto l^{1-\lambda}$ | $\propto l^{2\lambda-1}$ | $\propto l^{1/2-\lambda}$ | Inestable: $t_c^2\,G(l_c)=2\lambda\,G_c$ |
| **Singular fuerte**: grieta previa | $\propto r^{-1/2}$ (en dirección con componente de apertura $K_I$) | $\propto l^{1/2}$ | Constante | Constante | Estable o no, según cómo cambie $G$ al crecer la grieta y según la rama energética admisible. Con $K_I\gt0$ la carga tiende a Griffith cuando el incremento tiende a cero; en modo II puro recto ($K_{II}\neq0$, $\sigma_{nn}=0$) ese límite no aplica automáticamente |

Fuentes: [Leguillon (2002)](10-referencias.md#leguillon2002), [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016), [Doitrand y coautores (2024)](10-referencias.md#doitrand2024).

### 3.1 Concentradores no singulares

**Longitud característica y número de fragilidad.** La resistencia $\sigma_c$, la tenacidad $G_c$ y el módulo efectivo $E'$ definen $l_{ch}=E'G_c/\sigma_c^2$. Para un material isótropo, $E'=E$ en tensión plana y $E'=E/(1-\nu^2)$ en deformación plana, donde $E$ es el módulo de Young y $\nu$ el coeficiente de Poisson. El número de fragilidad $\gamma=\sqrt{l_{ch}/L}$ compara esa longitud con la dimensión $L$ que caracteriza el concentrador, como el radio de un taladro. Para un material fijo, reducir $L$ aumenta $\gamma$. En familias comparables de concentradores suaves, cuando $L$ es grande frente a $l_{ch}$ se recupera el límite tensional local. Cuando $L$ es pequeño, el coste energético del salto tiene más peso. [García (2014), §3.5](10-referencias.md#garcia2014tesis).

En la placa con taladro del repositorio, $l_{ch}\approx 5.71\,\text{mm}$. Con el radio $L=1\,\text{mm}$ se obtiene $\gamma\approx 2.39$. El modelo semianalítico aplica esta escala al caso de referencia. [Anexo A](anexos/A-benchmark-semianalitico.md).

**Concepto.** La tensión en la raíz es finita, $K_t\,\sigma_\infty$. El criterio de tensión por sí solo daría la misma carga para cualquier tamaño de concentrador; el acoplado introduce el **efecto de tamaño**: un taladro pequeño frente a $l_{ch}$ rompe con una carga cercana a la de la placa sin taladro, y uno grande con $\sigma_c/K_t$.

| Geometría | Qué la caracteriza | Fuente |
|---|---|---|
| Taladro circular | Kirsch: $3\sigma_\infty$ en el borde. Una grieta o dos simétricas | [Sapora y coautores (2018)](10-referencias.md#sapora2018), [Li y Zhang (2006)](10-referencias.md#li2006), [Leite, Mantič y París (2021)](10-referencias.md#leite2021) |
| Taladro elíptico | $K_t=1+2a/b$ en el extremo del semieje $a$ bajo tracción remota perpendicular a $a$, con control de ancho finito; el radio local $\rho=b^2/a$ gobierna el gradiente | [Weißgraeber y coautores (2016)](10-referencias.md#weissgraeberfelger2016) |
| Entalla en U o en V redondeada | Para $l\ll\rho$ la raíz se ve suave; para $\rho\ll l$ se comporta como singular | [Leguillon y coautores (2007)](10-referencias.md#leguillon2007), [Carpinteri y coautores (2012)](10-referencias.md#carpinteri2012) |
| Probeta lisa a flexión | Gradiente sin entalla. La fuente aplica el criterio promediado a flexión en tres puntos; no compara puntual frente a promediada en flexión | [Cornetti y coautores (2006)](10-referencias.md#cornetti2006) |
| Hueco romboidal a compresión | Carga remota de compresión con tracción local en los vértices traccionados (inicio en modo I; no es un taladro circular ni un caso de contacto entre caras) | [Doitrand, Estevez y Leguillon (2019)](10-referencias.md#doitrand2019rhombus) |

**Qué exige al código.** Leer bien la tensión junto al contorno, donde hay que extrapolar desde los puntos de integración. No imponer por simetría el número de grietas. Si las caras pueden cerrar, modelar el contacto.

### 3.2 Concentradores singulares débiles

**Concepto.** En el vértice de una entalla en V la tensión es infinita, pero más débilmente que en una grieta. El campo local es

$$\sigma_{nn}(r)=t\,k_1\,c_\sigma\,r^{\lambda-1},\qquad RE(l)=A\,k_1^2\,l^{2\lambda},$$

donde $k_1$ es el **factor de intensidad generalizado** a carga unitaria y $\lambda$ el exponente de la singularidad, que depende del ángulo de la entalla. $c_\sigma$ es un coeficiente geométrico. $A$ no lo es del todo: vale $H/E'$, con $H$ un número que depende del ángulo de la entalla y del coeficiente de Poisson, y lleva por tanto la rigidez del material. $RE$ es aquí energía por unidad de espesor. En [Leguillon (2002)](10-referencias.md#leguillon2002) (leído por un asistente) el balance energético se escribe $-\delta W_p = k^2 K(\omega,\theta_0) l^{2\lambda} d$ (ec. 12, donde $K(\omega,\theta_0)$ absorbe $1/E'$, mientras que $A=H/E'$ procede de formulaciones posteriores), la ec. 18 da la longitud de iniciación $l_0$, la ec. 24 conserva $s_\theta(\theta_0)$ y la ec. 28 da la forma normalizada ($s_\theta(\theta_c)=1$, ec. 26). Las dos ramas son leyes de potencia y su cruce es cerrado:

$$l_c=\frac{G_c\,c_\sigma^2}{A\,\sigma_c^2},\qquad t_c=\frac1{k_1}\left(\frac{G_c}{A}\right)^{1-\lambda}\left(\frac{\sigma_c}{c_\sigma}\right)^{2\lambda-1}.$$

Cuatro consecuencias:

- $l_c$ no depende de la carga ni del tamaño de la pieza: es una fracción fija de $l_{ch}$, en concreto $(c_\sigma^2/H)\,l_{ch}$.
- Todo esto es asintótico: vale mientras $l_c$ sea pequeña frente a las dimensiones de la pieza y la entalla trabaje en modo I.
- La carga crítica interpola entre el criterio de tensión ($\lambda\to1$, borde recto) y el de Griffith ($\lambda\to\tfrac12$, grieta).
- En modo mixto hay dos exponentes distintos y la **dirección de inicio es una incógnita**. Se obtiene minimizando la carga crítica sobre el ángulo y la longitud a la vez ([Yosibash, Priel y Leguillon, 2006](10-referencias.md#yosibash2006)).

**Qué exige al código.** No usar el valor nodal de la tensión en el vértice: depende de la malla. El código actual incluye ambos extremos del camino y toma el mínimo de todos los puntos muestreados; en una entalla ideal en modo I, donde la tensión decrece, el mínimo cae en $l$, pero conviene verificar que la extrapolación en el vértice no introduce un mínimo espurio y comprobar la convergencia de malla respecto de $l_c$, que aquí puede ser de centésimas de milímetro. Optimizar ángulo y longitud.

### 3.3 Grieta previa

**Concepto.** La tensión es singular como $r^{-1/2}$, así que el criterio tensional se cumple para cualquier incremento pequeño. Manda la energía y, cuando $\Delta l\to0$, $G_{inc}\to G$: **el criterio acoplado recupera a Griffith**. Si $G_{inc}$ crece con el incremento, el mínimo puede estar en un salto finito. Es la base de la [Fase 3](05-fase3-crecimiento-de-grieta.md).

**Qué exige al código.** El estado de referencia deja de ser «sin grieta»: es el modelo con la grieta actual.

### 3.4 Estabilidad tras el salto

Se deduce de $G=G_{inc}+l\,\dfrac{dG_{inc}}{dl}$, evaluado en $l_c$. En el taladro del ejemplo, el modelo semianalítico predice para $t_c^2\,G(l_c)/G_c$ el valor 1.461, pendiente de medir directamente a partir de energías XFEM. En una entalla en V ideal el cociente vale $2\lambda$. Un valor superior a uno señala que la punta tiene energía para avanzar bajo el mismo control de carga. [Anexo A](anexos/A-benchmark-semianalitico.md) · [Fase 3, §4.1](05-fase3-crecimiento-de-grieta.md#41-qué-pasa-justo-después-del-salto).

## 4. Conceptos por tipo de grieta

![Parametrización de la grieta candidata](figuras/parametrizacion-grieta.png)

### 4.1 Conjunto admisible

El criterio acoplado minimiza sobre una **familia de grietas candidatas**. El resultado depende de esa familia: si la grieta real no está en ella, la carga calculada es una cota superior del mínimo del criterio sobre la familia completa del mismo modelo (no una cota experimental garantizada).

| Tipo de grieta | Parámetros | Qué cambia |
|---|---|---|
| Recta desde el contorno | Punto de inicio $s$, ángulo $\theta$, longitud $l$ | Hoy $s$ y $\theta$ son datos |
| De varios segmentos o curva | Vértices, o parámetros de forma | Normal distinta en cada tramo; longitud de arco |
| Interior | Posición, orientación, longitud total | Dos puntas: la energía y la longitud son las de la grieta entera |
| Varias grietas | Número y parámetros de cada una | La energía de dos grietas no es la suma de las de cada una: hay interacción |

### 4.2 Cómo reducir la búsqueda

Son hipótesis físicas para acotar el espacio, no demostraciones.

| Hipótesis | Cuándo sirve | Cuándo falla |
|---|---|---|
| El inicio está en el punto de máxima tensión principal del contorno | Raíces suaves | Vértices singulares, donde el máximo numérico depende de la malla |
| La grieta es perpendicular a la tensión principal máxima | Modo I dominante | Modo mixto; el campo cambia al abrirse la grieta |
| La grieta sigue una trayectoria de tensiones principales del modelo sin grieta | Como semilla de formas curvas | No garantiza el mínimo del criterio |
| La forma sigue un isocontorno de tensión | Reduce una superficie 3D a un parámetro ([Doitrand y Leguillon, 2018](10-referencias.md#doitrand2018)) | Casos gobernados por la energía |
| La rotura es simétrica si el problema lo es | Taladro a tracción: el par simétrico es además el de menor carga | Flexión en el plano y despegue fibra–matriz: ver 4.3 |

La alternativa general es no suponer nada y **optimizar**: doble minimización sobre dirección y longitud, como en las entallas en modo mixto.

### 4.3 Una grieta o varias

Un problema simétrico no obliga a una rotura simétrica. Cuál de las dos topologías necesita menos carga depende de cómo interactúen las grietas, y no es igual en todos los problemas:

| Problema | Interacción | Topología de menor carga | Fuente |
|---|---|---|---|
| Taladro a tracción uniaxial | Las dos grietas se refuerzan: a igual longitud, cada punta tiene más factor de intensidad de tensiones que la de una grieta sola | El **par simétrico**. La diferencia máxima con una sola grieta en la fuente es ~3 % con el criterio puntual (ec. 8) y ~5.3 % en $R/l_{ch}\approx0.16$ con el promediado (ec. 9); factores de intensidad de Tada, Paris e Irwin (1985) y ensayos en deformación plana | [Sapora y coautores (2018)](10-referencias.md#sapora2018) |
| Taladro con flexión en el plano | Tracción y flexión combinadas: la carga deja de ser simétrica y la grieta única puede nacer en el borde exterior (no sólo en el taladro) | Una grieta en el lado más tensionado o en el borde exterior según la razón de flexión; umbrales exactos por cotejar | [Rosendahl y coautores (2017)](10-referencias.md#rosendahl2017) |
| Despegue fibra–matriz | Los dos despegues se apantallan | Un solo despegue, con diferencias que pueden superar el 10 % | [García, Mantič y Graciani (2015)](10-referencias.md#garcia2015debonds) |

Los límites de grieta muy corta y grieta muy larga sirven como comprobación de coherencia, pero no demuestran la ordenación en longitudes intermedias. Los ajustes de Tada, la Tabla I de [Newman (1971)](10-referencias.md#newman1971) y los valores de [Bowie (1956)](10-referencias.md#bowie1956) confirman $K_I(\text{1 grieta})\le K_I(\text{2 grietas})$ para todo $a/R\gt0$ en placa infinita bajo tracción remota (iguales cuando $a/R\to0$; y cuando $a/R\to\infty$, $F_1\to 1/\sqrt{2}$ frente a $F_2\to 1$). Para la placa finita bajo desplazamiento impuesto sigue siendo una hipótesis a contrastar en F2-T6. Las cifras de Sapora y coautores fueron leídas por un asistente y quedan pendientes de cotejo en la memoria ([Anexo C](anexos/C-revisiones-8-diciembre.md)); Rosendahl y coautores quedan por cotejar por falta de acceso al texto completo. Una versión anterior de este apartado decía lo contrario para el taladro: trasladaba a él el apantallamiento del despegue fibra–matriz.

El ejemplo actual modela media placa con simetría en $x=0$. La grieta candidata no está sobre el plano de simetría, así que el modelo representa **dos grietas simétricas**. Energía y longitud se duplican a la vez y el factor no cambia. La hipótesis de dos grietas queda impuesta sin haberla comparado con la de una; para esta carga es además la que la literatura da como de menor carga.

#### Cómo se calcula y optimiza con varias grietas (un único evento vs. competencia de topologías)

Con varias grietas hay que distinguir siempre **dos conceptos** que no deben confundirse:

1. **Un evento simultáneo con $N$ grietas produce UN ÚNICO factor crítico $t_{CC}$ (nunca se suman energías aisladas):**
   Cuando probamos que nazcan dos grietas a la vez ($\Gamma_1$ y $\Gamma_2$), **ambas se insertan simultáneamente en el mismo modelo de Abaqus**:
   - **Criterio tensional ($t_{SC}$):** exige superar $\sigma_c$ en **todos** los puntos de $\Gamma_1 \cup \Gamma_2$ a la vez:
     $$t_{SC}(\mathbf{x}) = \frac{\sigma_c}{\min_{x \in \Gamma_1 \cup \Gamma_2}\sigma_{nn}(x)}$$
     *(sigue saliendo gratis de la única simulación sin grieta).*
   - **Criterio energético ($t_{EC}$):** $RE_{\text{total}}(\mathbf{x})$ sale de **un solo teorema de Betti** entre la pieza intacta y la pieza **con las dos grietas abiertas simultáneamente** (así incluye toda su interacción elástica de refuerzo o apantallamiento), y la energía disipada paga la superficie nueva de **todas** las grietas: $DE_{\text{total}}(\mathbf{x}) = G_c B \sum_k l_k$, dando un único $t_{EC}(\mathbf{x}) = \sqrt{DE_{\text{total}} / RE_{\text{total}}}$ y un único $t_{CC}(\mathbf{x}) = \max(t_{SC}, t_{EC})$.
2. **Lo que SÍ se calcula por separado y se compara al final son las topologías competidoras:**
   Se optimiza por separado la **Topología A** («nace 1 sola grieta» $\to t_c^{(A)}$) y la **Topología B** («nacen 2 grietas simultáneas» $\to t_c^{(B)}$). La predicción física es la que rompe primero al subir la carga: $\min\!\big(t_c^{(A)}, t_c^{(B)}\big)$.
3. **Qué contiene el vector de diseño $\mathbf{x}$ cuando no hay una única longitud $l$:**
   - **Caso 1 — Varias grietas simétricas ($l_1 = l_2 = l$, cubierto en `F2-T6`):** sigue habiendo **1 sola incógnita de longitud $l$** (o $(\theta, l)$ en 2D). Se optimiza directamente con `'crossing'` (1D) o `'nested'` (2D), simplemente insertando el par de grietas a la vez en Abaqus y pagando $DE = 2\,G_c B l$.
   - **Caso 2 — Varias grietas independientes $\mathbf{x} = (l_1, l_2)$:** las dos curvas 1D pasan a ser **dos superficies 2D** sobre el plano $(l_1, l_2)$, donde $t_{SC}(l_1, l_2) = \max\big(t_{SC}^{(1)}(l_1),\, t_{SC}^{(2)}(l_2)\big)$ sigue siendo gratis y no decreciente en cada variable. El mínimo de $\max(t_{SC}, t_{EC})$ se busca con el **mismo esquema anidado `'nested'`** (bucle exterior en $l_1$ + `'crossing'` interior en $l_2$), comparando siempre además con las fronteras $l_1 = 0$ y $l_2 = 0$ (las topologías de 1 sola grieta). Para $\ge 3$ longitudes independientes simultáneas se recurriría a la ampliación futura `'bayesian_composite'`.

![Generalización a varias grietas (Fase 2): competencia de topologías y búsqueda en 2D](figuras/esquema-fase2-varias-grietas.png)

**Qué exige al código.** Poder evaluar varias grietas simultáneas en un modelo completo con nombres XFEM únicos, comparar topologías distintas en igualdad de condiciones y dejar registrado `CRACKS_PER_MODEL` y la topología en el resultado.

## 5. Variantes del criterio tensional

| Variante | Condición | Observaciones | Fuente |
|---|---|---|---|
| **Puntual** (actual) | $t\,\sigma_{nn}(x)\ge\sigma_c$ en todo el camino | Exige tracción en todo el camino | [Leguillon (2002)](10-referencias.md#leguillon2002) |
| **Promediada** | $\dfrac{t}{l}\displaystyle\int_0^l\sigma_{nn}\,dx\ge\sigma_c$ | Menos restrictiva. Admite tramos por debajo de $\sigma_c$, incluso comprimidos | [Cornetti y coautores (2006)](10-referencias.md#cornetti2006) |
| **Combinada tensión–cortante** | $\left(\dfrac{\langle\sigma_{nn}\rangle_+}{\sigma_c}\right)^2+\left(\dfrac{\sigma_{nt}}{\tau_c}\right)^2\ge1$ | Necesita $\tau_c$. La parte positiva evita tratar la compresión como apertura | [Weißgraeber y Becker (2013)](10-referencias.md#weissgraeberbecker2013) |
| **Máximo de cocientes** | $\max\left(\dfrac{\sigma_{nn}}{\sigma_c},\dfrac{\lvert\sigma_{nt}\rvert}{\tau_c}\right)\ge1$ | Alternativa usada en uniones adhesivas. Se cita como referencia: no está entre los valores iniciales de `STRESS_CRITERION` | [Doitrand y Leguillon (2018)](10-referencias.md#doitrand2018scarf) |

Puntual y promediada **no son equivalentes**. En una entalla en V ideal de exponente $\lambda$:

$$\frac{l_{c}^{\,prom}}{l_{c}^{\,punt}}=\lambda^{-2},\qquad\frac{t_{c}^{\,prom}}{t_{c}^{\,punt}}=\lambda^{\,2\lambda-1}.$$

Para $\lambda=0.73$ la longitud es 1.9 veces mayor y la carga un 13.5 % menor ([Carpinteri y coautores, 2008](10-referencias.md#carpinteri2008); [Doitrand y coautores, 2024](10-referencias.md#doitrand2024)). En general la discrepancia entre ambas variantes depende de la forma del gradiente; cambiar de variante es cambiar de modelo y exige volver a validar.

**Consecuencia para la optimización.** Que $t_{SC}$ no decrezca con la longitud es una propiedad del criterio puntual y de los que, como el combinado, exigen la condición en cada punto del camino. La variante promediada no la garantiza: si la tensión crece a lo largo del camino, la media sube y el factor baja. Tampoco excluye un camino por tener un tramo comprimido. Por eso la estrategia `'crossing'`, la poda y el recorte del intervalo de la [Fase 1](03-fase1-optimizacion.md) dependen del criterio elegido:

| Criterio | $t_{SC}$ no decrece | Estrategia `'crossing'` | Poda | Recorte del intervalo |
|---|---|---|---|---|
| Puntual y combinado | Siempre | Aplicable | Por un solo punto (o cota que no mejora al mejor candidato) | Hasta donde deje de existir factor finito; en el combinado no basta comprobar los nodos muestreados: hay que interpolar las componentes y minimizar también en el interior de cada tramo separando los cambios de signo de $\sigma_{nn}$ (con $\sigma_{nn}=0.1\sigma_c$ y $\sigma_{nt}/\tau_c$ lineal de $+1$ a $-1$, $t_{SC}\approx0.995$ en extremos y $10$ en el punto medio) |
| Promediado | No garantizado. Se comprueba sobre el perfil | Si el perfil no decrece, `'crossing'` usa su **modo monótono** (poda exacta + Brent); si decrece, conmuta automáticamente a su **modo no monótono determinista** (barrido completo + valles por sección áurea/Brent, con `'bayesian'` sólo como respaldo por presupuesto) | Con el mínimo de $t_{SC}$ a la derecha, como filtro barato | No se recorta en el primer punto en que la media deja de ser positiva: si el perfil no es monótono, puede volver a serlo más adelante. Ahí el factor es infinito y se sigue. Sólo se recorta el tramo final en el que ya no vuelve a ser positiva |

En los concentradores habituales la tensión decae al alejarse de la raíz, la media también, y el perfil promediado no decrece. La comprobación está para los casos en que no es así. Con el promediado, además, comparar el factor en los puntos leídos no prueba que no decrezca entre dos de ellos: la derivada de la media, $(\sigma-\bar\sigma)/l$, puede cambiar de signo dentro de un tramo.

**Cortante bajo compresión.** Con tensión normal negativa y cortante, la variante combinada da un factor finito: admite un inicio por cortante en una zona comprimida. Una tensión normal intacta negativa ($\sigma_{nn}\lt0$) es una alerta, no una prueba de que las caras de la grieta cierren o se interpenetren en el modelo agrietado; sin embargo, el modelo XFEM actual no tiene contacto entre las caras y puede dejar que se atraviesen liberando energía no física e ignorando el rozamiento. Sin comprobar la apertura, no se acepta la energía de una candidata potencialmente cerrada. `modCriteria` registra un aviso siempre que aparezca compresión sin contacto y permite rechazar el camino mediante el parámetro de política `reject_compressed=False` (sin añadir banderas nuevas al boceto de Fase 1 en [02](02-arquitectura-y-configuracion.md)).

**Qué exige al código.** `evaluate_stress_criterion` ya recibe las tres componentes pero sólo usa la normal. La variante se elige con la bandera `STRESS_CRITERION`. $\tau_c$ existe en `FFM_Material` y no se usa.

## 6. Variantes del criterio energético

### 6.1 Espesor, simetría y signo

| Aspecto | Hoy | Qué hay que hacer |
|---|---|---|
| Espesor | `DE = Gc * longitud`. Correcto sólo con espesor 1, porque las fuerzas nodales y las energías de Abaqus son totales, con el espesor del modelo | Fórmula general $DE=\int_{\Gamma_{\text{nueva}}} G_c(s)\,B(s)\,ds$. La versión de espesor constante multiplica por el espesor de la sección sólida del dominio enriquecido (1 si no se declara); con varias secciones sólo se admite si todo el corte queda en una sección válida o si los espesores coinciden. Los elementos axisimétricos se rechazan: ahí el espesor no es constante |
| Simetría | Implícita | Registrar cuántas grietas representa el modelo. No tocar el factor |
| Signo de la energía | `sqrt(fabs(DE/RE))` | Quitar el valor absoluto en **F1-T3** y verificarlo sobre modelos generales en **F2-T1**. Con carga proporcional y caras libres, $RE$ no puede ser negativa: $\lvert RE\rvert\le\varepsilon_{RE}T$ da $t_{EC}=\infty$ con aviso, y $RE\lt-\varepsilon_{RE}T$ es error de evaluación ([02](02-arquitectura-y-configuracion.md)) |
| Control en carga o en desplazamiento | La expresión de Betti vale para ambos | Nada; conviene una prueba con cargas aplicadas |
| Espesor y tipo de carga | El factor no depende del espesor si la carga de referencia es un desplazamiento o una presión. Sí depende si es una fuerza total: con el doble de espesor, la tensión de referencia y $RE$ bajan a la mitad, $DE$ se duplica y el factor se duplica | La invariancia vale al escalar **todo el espesor** de manera uniforme bajo desplazamiento puro, presión pura o fuerza total pura con apoyos homogéneos (no con fuerza total más desplazamiento no nulo). Declarar en cada caso si la carga de referencia es total o por unidad de espesor. Vale también al comparar con *phase field* |

### 6.2 Tenacidad dependiente del modo

**Concepto.** En modo mixto la tenacidad depende de la proporción de apertura y deslizamiento. Hay que definir esa proporción para una grieta **finita**. La integral de cierre separa la energía en dos partes:

$$G_{inc}^{I}=\frac{1}{2l}\int_0^l\sigma^{(1)}_{nn}\,\delta^{(2)}_n\,dx,\qquad G_{inc}^{II}=\frac{1}{2l}\int_0^l\sigma^{(1)}_{nt}\,\delta^{(2)}_t\,dx .$$

Con ellas se evalúa una ley de tenacidad, por ejemplo la de [Hutchinson y Suo (1992)](10-referencias.md#hutchinson1992) o la de [Benzeggagh y Kenane (1996)](10-referencias.md#benzeggagh1996). La mixticidad de grietas finitas está tratada en [Talmon l'Armée y coautores (2017)](10-referencias.md#talmon2017).

**Qué exige al código.** Leer la apertura y el deslizamiento de la grieta XFEM. La documentación de Abaqus los ofrece en la salida `CRKDISP`, para grietas que pueden propagarse en elementos sólidos de primer orden. Hay que pedirla: el código pide hoy `CDISP`, que es una salida de contacto, y los ODB archivados no la tienen. Por comprobar en Abaqus que se obtiene en este modelo. Con espesor $B$, cerrar $B\,l\,(G_{inc}^{I}+G_{inc}^{II})=RE$ es necesario pero insuficiente (intercambiar modos I y II conserva la suma): hay que verificar el salto y la base local en modo I puro, modo II puro y modo mixto. Además debe declararse la variable de mixticidad y el dominio de validez de la ley de tenacidad; si las componentes negativas sacan el cociente de ese dominio, se informa y ni se aplica la ley ni se truncan componentes en silencio. $G_{c2}$ existe en `FFM_Material` y no se usa.

**Cautela.** Estas leyes vienen de interfases y delaminación. Usarlas en un sólido homogéneo exige datos del material.

### 6.3 Carga no proporcional

**Concepto.** Con un estado fijo (tensiones residuales, térmicas) más una carga mecánica de factor $t$, la tensión es afín en $t$ y la energía liberada es un polinomio:

$$\sigma=\sigma^{r}+t\,\sigma^{m},\qquad RE(t)=a_2\,t^2+a_1\,t+a_0 .$$

$a_1$ es el acoplamiento entre los dos estados y $a_0$ la energía que se libera aunque no haya carga mecánica. Todo este apartado está escrito por unidad de espesor. El factor energético sale de una ecuación de segundo grado y ya no vale $t_{EC}=\sqrt{DE/RE}$. Referencia del grupo: [García, Mantič y Blázquez (2018)](10-referencias.md#garcia2018residual), donde ignorar las tensiones residuales sobreestima la deformación crítica en más del 100 % para el material estudiado.

**Qué raíz es la física.** La regla general es intersecar el intervalo tensional admisible en $t$ con $\{t\ge 0 : RE(t)\ge DE\}$ (con $RE(t)=a_2\,t^2+a_1\,t+a_0$ y $DE=G_c\,l$) y tomar el **menor $t$ de la intersección**; si está vacía, la candidata es inadmisible. Con carga proporcional ambas definiciones coinciden con $\max(t_{SC},t_{EC})$. Para interpretar el polinomio:

- Si $a_0\ge DE$ y $a_1\ge 0$ (con $a_2\ge 0$), el estado fijo libera la energía necesaria desde $t=0$ y decide el criterio tensional. Pero $a_0\ge DE$ **no** implica $t_{EC}=0$ en todo el rango cuando $a_1\lt 0$ (p. ej. $RE=(t-2)^2$, $DE=1$ falla para $t\in(1,3)$): cuando $a_1^2-4a_2\,(a_0-DE)\gt 0$, la condición energética deja de cumplirse entre las dos raíces no negativas.
- Si $a_0\lt DE$ y $a_2\gt 0$, la ecuación tiene una raíz negativa y una positiva; el límite inferior energético es $t_{EC}=\dfrac{-a_1+\sqrt{a_1^2+4a_2\,(DE-a_0)}}{2a_2}$.
- En el problema lineal con caras libres de tracción se cumple $a_2\ge 0$ y si $a_2=0$ entonces $a_1=0$ (decide directamente $a_0$ frente a $DE$): $a_2=0$ **no** es por sí solo un error (y un modo II puro puede liberar energía sin apertura normal). Sólo un $a_2$ claramente negativo por debajo de la tolerancia numérica dispara diagnóstico de error.

**El criterio tensional define un intervalo de cargas**, no un solo número. En cada punto del camino hace falta $\sigma^{r}_{nn}+t\,\sigma^{m}_{nn}\ge\sigma_c$:

| Signo de $\sigma^{m}_{nn}$ en el punto | Qué impone |
|---|---|
| Positivo | Una carga mínima, $(\sigma_c-\sigma^{r}_{nn})/\sigma^{m}_{nn}$. Si la tensión residual ya supera $\sigma_c$ sale negativa y se toma cero |
| Nulo | Nada sobre la carga. El camino sólo es admisible si la tensión residual ya alcanza ahí $\sigma_c$ |
| Negativo | Una carga máxima, $(\sigma^{r}_{nn}-\sigma_c)/\lvert\sigma^{m}_{nn}\rvert$: por encima, la carga mecánica descarga ese punto |

La carga mínima del camino es la mayor de las mínimas, y la máxima la menor de las máximas. Si la mínima supera a la máxima, el camino no es admisible con ninguna carga.

**Caras abiertas.** Todo lo anterior supone que la grieta está abierta. Con $a_1\lt0$ los dos estados tiran en sentidos contrarios, y en algún tramo de cargas la grieta puede cerrarse. El modelo no tiene contacto: ahí la energía calculada no es física. Hay que comprobar la apertura antes de dar por buena la raíz.

**La expresión de Betti cambia.** Con deformaciones propias conocidas $\varepsilon^{th}$, idénticas en las dos geometrías, a la suma sobre el contorno se le añade un término de volumen:

$$RE=\frac12\int_{\Gamma}\left(\mathbf{T}^{(1)}\cdot\mathbf{u}^{(2)}-\mathbf{T}^{(2)}\cdot\mathbf{u}^{(1)}\right)d\Gamma-\frac12\int_\Omega\left(\sigma^{(1)}-\sigma^{(2)}\right):\varepsilon^{th}\,d\Omega .$$

Sale de escribir la energía potencial total $\Pi$ con la deformación elástica $\varepsilon-\varepsilon^{th}$. Para contrastarla hay que comparar la variación del **potencial total** $\Pi_1-\Pi_2$ (incluyendo el trabajo exterior y todas las componentes activas, como $\sigma_{33}\varepsilon^{th}_{33}$ en deformación plana), no sólo `ALLSE`. Una comprobación: en un cuerpo libre con deformación propia que un corte relaja del todo, el contorno no aporta nada y el término de volumen da la energía elástica almacenada. Importar tensiones iniciales arbitrarias sin deformación propia conocida es otro problema distinto.

**Qué exige al código.** Para reconstruir $(a_0,a_1,a_2)$, bien calcular el trabajo cruzado con dos estados base por geometría, o bien evaluar $RE(0)$, $RE(1)$ y $RE(2)$ y exigir una cuarta carga de comprobación. La integral de volumen no sale de los nodos de contorno: requiere leer tensiones en todo el modelo o evaluar la diferencia de potencial total.

## 7. Interfases, compuestos y tres dimensiones

Se plantean como ampliación. El detalle está en el dosier [R6](anexos/investigacion/R6-generalizacion-interfaces-3d.md).

| Extensión | Concepto nuevo | Cambio tensional | Cambio energético | Con XFEM de Abaqus |
|---|---|---|---|---|
| Grieta de interfase | Dos materiales; propiedades de la interfase, no de los materiales | Tracción normal y tangencial sobre la interfase | $G_c$ de la interfase, dependiente del modo | Arriesgado justo sobre la frontera. Mejor malla conforme con nodos duplicados |
| Interfase elástica (LEBIM) | La unión tiene rigidez propia | Ley de muelles | Incluir la energía de los muelles | Superficies o elementos de interfase |
| Laminado capa a capa | Anisotropía y confinamiento | Resistencias por capa y dirección | Tenacidades por trayectoria | Posible en volumen |
| Superficie 3D | La incógnita es un área con un frente | Condición en toda la superficie | Integral sobre el área | Posible. En 3D Abaqus ofrece integrales de contorno, pero sólo para grietas XFEM estacionarias |
| Contacto y fricción | Cierre y deslizamiento | Compresión y rozamiento | El contacto unilateral sin holgura con fricción de Coulomb constante es positivamente homogéneo (bajo carga proporcional monótona puede conservar el escalado en $t^2$), pero rompe superposición, reciprocidad de Betti y conservación de energía (hay disipación e historia). Con holgura inicial rompe también el escalado | Disponible; requiere validación |

Trabajos del grupo de Sevilla que sirven de referencia: despegue fibra–matriz ([Mantič, 2009](10-referencias.md#mantic2009); [Mantič y García, 2012](10-referencias.md#mantic2012)), interfases elásticas ([Cornetti, Mantič y Carpinteri, 2012](10-referencias.md#cornetti2012); [Muñoz-Reja y coautores, 2020](10-referencias.md#munozreja2020)), laminados ([García y coautores, 2014](10-referencias.md#garcia2014crossply); [García y coautores, 2016](10-referencias.md#garcia2016)) y entalla con adhesivo ([García y Leguillon, 2012](10-referencias.md#garcia2012)).

**Fuera del alcance:** plasticidad, dinámica y fatiga. Cambian el balance de energía y necesitan modelos propios.

## 8. Limitaciones actuales del código

| Limitación | Dónde | Lo exige |
|---|---|---|
| El criterio tensional acepta caminos que entran en compresión | `evaluate_stress_criterion` | Corrección básica. F0-T1 |
| El dominio XFEM sólo incluye los elementos de la última instancia | `generate_crack` | Modelos con varias instancias. F0-T1 |
| El análisis sin grieta se reutiliza sin comprobar el `.inp` | `Compute_crit_factor_FFM` | Cualquier cambio de modelo. F0-T1 |
| Las rutas se construyen concatenando cadenas | `FFMcracking.py` y los ejemplos | Portabilidad. F0-T1 |
| La grieta son dos puntos | `FFM_Crack.tips_coordinates`, usado en `generate_crack`, `evaluate_DE` y `extractStresses_crackpath` | Polilíneas y Fase 3 |
| El sistema local de tensiones se define para un único segmento | `extractStressesBetween2points` | Caminos de varios tramos |
| Sólo se usa la tensión normal | `evaluate_stress_criterion` | Variantes del criterio |
| La energía disipada ignora el espesor | `evaluate_DE` | Modelos con espesor distinto de 1 |
| El signo de la energía queda oculto | `Compute_crit_factor_FFM` | Robustez |
| Los nodos con condiciones de contorno se identifican sólo por su etiqueta | `extractNodesForce`, `extractNodesDesp`, `extractDespForcefromNodes` | Modelos con varias instancias: $RE$ sale mal sin aviso. Se adelanta a F0-T4 |
| La huella de la caché no incluye los archivos de `*INCLUDE` | Caché validada de F0-T1 | Modelos repartidos en varios archivos. F2-T1 |
| `NFORC` se lee con `.data`. En los ODB de precisión completa de Abaqus 2024 da error al encontrar valores en doble precisión en nodos conectados a elementos. Comprobado el 7 de diciembre | `extractDespForcefromNodes` | Modelos con cargas aplicadas en nodos de elementos (`U` y `RF` leen `dataDouble` siempre; inicializar a cero oculta claves ausentes). Hoy no falla en los ejemplos por tener sólo desplazamientos impuestos. F0-T4 |
| En un nodo con carga y con desplazamiento impuesto, la reacción se cuenta dos veces. Comprobado en un modelo mínimo | `extractDespForcefromNodes` | Modelos con cargas y desplazamientos en nodos comunes. F0-T4 |
| Sólo se contemplan cargas con región asociada | `extractNodesForce` | Cargas de volumen y térmicas |
| `evaluate_DE` mide la longitud con un camino de 100 puntos sobre el ODB con grieta y devuelve infinito si falla, mientras que la extracción de tensiones sólo captura `VisError` y devuelve ceros; además un segmento nulo da valores no numéricos y `sigmac=0` divide por cero en `FFM_Material`. El optimizador bayesiano clásico no filtra los `inf` | `evaluate_DE`, `extractStressesBetween2points`, `FFM_Material` | Polilíneas, grietas con dos puntas y Fase 3. La longitud dentro del material debe salir de la misma lectura que las tensiones ([02](02-arquitectura-y-configuracion.md)) |
| Los ODB se abren con permiso de escritura, y `mdb.close()` al inicio descarta cualquier base de datos del usuario sin guardar; si falla un análisis, los ficheros quedan abiertos | `Compute_crit_factor_FFM` | Evitar pérdida de datos del usuario y archivos `.lck` huérfanos |
| No se pide `ALLSE`: sólo está en el ODB si el archivo de entrada pide la salida de historia por defecto o una petición explícita | `Compute_crit_factor_FFM` | Comprobación cruzada de la energía |
| El daño MAXPS se añade a todos los materiales del modelo | `Compute_crit_factor_FFM` | Menor. En un material sin enriquecer Abaqus sólo avisa y el resultado no cambia. Sí es obligatorio en los materiales enriquecidos |
| El estado de referencia es siempre el modelo sin grieta | `Compute_crit_factor_FFM` | Fase 3 |
| Una sola grieta, y nombres fijos para pieza, instancia, característica, interacción y objetos de sesión (`Crack`, `Crack-Instance`, `Crack-1`, `Int-1`, `EC0`, `__profile__`, `Path-1`, `CSYS-1`, `XYData-1`) | `generate_crack`, `Compute_crit_factor_FFM` | Varias grietas, y cualquier modelo que ya use uno de esos nombres. F2-T2 |
| Los dos análisis se dan por buenos sin comprobar que terminaron | `Compute_crit_factor_FFM` | Un análisis interrumpido deja un ODB a medias que se lee sin aviso. F2-T1 |
| Las regiones de cargas y de condiciones se buscan sin distinguir paso, sin descartar las suprimidas y sin tratar los tipos no previstos | `extractNodesForce`, `extractNodesDesp` | Modelos con varios pasos, con cargas de volumen o con regiones de otro tipo. F0-T4 |
| El dominio enriquecido son todas las instancias | `generate_crack`, tras F0-T1 | Ensamblajes con cuerpos rígidos, piezas sin elementos sólidos o piezas que no deben agrietarse. F2-T2 |
| `extract_Gc` devuelve siempre `Gc1` | `FFM_InputModel` | Tenacidad dependiente del modo. F2-T8 |
| Un procesador y el 90 % de la memoria, fijos | `Compute_crit_factor_FFM` | Menor. Parámetros del job configurables |
| No se comprueba que el modelo sea lineal | `Compute_crit_factor_FFM` | Evitar resultados sin sentido con no linealidad geométrica, contacto o material no lineal |
| Geometría plana | `generate_crack` | 3D |
| 100 puntos de muestreo fijos | `extractStressesBetween2points`, `evaluate_DE` | Concentradores con $l_c$ muy pequeña |
| Las tensiones y la longitud de la grieta se leen sobre un camino sin fijar paso ni frame: se usa lo que muestre el visor, que en un ODB recién abierto es el último frame del último paso. La función de lectura admite el paso y el frame como argumentos. La energía de Betti sí lee el último frame del paso indicado | `extractStressesBetween2points`, `evaluate_DE` | Modelos con varios pasos: el factor tensional y el energético pueden salir de estados distintos, sin aviso. F2-T1 |
| La petición de salida del código no incluye las tensiones `S`. El ejemplo las tiene porque su archivo de entrada pide la salida por defecto | `Compute_crit_factor_FFM` | Un modelo sin esa petición falla al leer el camino. F2-T1 |
| La energía sólo suma el trabajo de las fuerzas en $x$ y en $y$. No lee momentos ni giros, la fuerza de un nodo sin elementos sale nula, y las regiones basadas en puntos de referencia (`referencePoints`, sin `nodes`) se pierden también al imponer traslaciones o giros | `evaluate_RE`, `extractDespForcefromNodes`, `extractNodesDesp` | Modelos accionados desde un punto de referencia acoplado, con fuerza, momento, giro o traslación impuesta. F0-T4 los detecta y los rechaza |
| Un tramo de longitud nula divide por cero al calcular la tangente y el sistema local de coordenadas, dando valores no numéricos o fallando al crear `CSYS` | `extractStressesBetween2points` | Polilíneas simplificadas y candidatas degeneradas. F2-T2 |
| El tamaño de la hoja del boceto de la grieta es la longitud de la grieta. En la rama de Israel es 1.0 fijo | `generate_crack` | Grietas muy cortas lejos del origen y polilíneas. Dimensionarla con la caja que envuelve todos los tramos. Según la documentación ese tamaño es la escala del dibujo, no un límite de la geometría, y recomienda igualarlo a la mayor dimensión; no se ha encontrado que cambie la tolerancia geométrica. F2-T2 |
| Antes de cada análisis con grieta `remove_files` borra por subcadena todo archivo que contenga `with.`; la carpeta de trabajo se cambia y no se restaura; el archivo de entrada se importa en cada evaluación | `Compute_crit_factor_FFM`, `remove_files` | Fase 3 y evaluaciones en paralelo. Diseño en [02](02-arquitectura-y-configuracion.md), «Jobs y archivos de trabajo» |

La extracción de tensiones deja además la vista del visor transformada al sistema local del último tramo, y no la restaura: lo corrige F2-T3.

Las cuatro primeras son los defectos que corregía el commit retirado `66ec51b` ([02b](02b-fase0-correcciones.md)). Se resuelven en F0-T1; si no, pasan a ser los primeros pasos de F2-T1. Las de los nodos de contorno y la lectura de `NFORC` se resuelven en F0-T4, y la de `*INCLUDE` en F2-T1. Las comprobaciones del 7 de diciembre están en el [Anexo B](anexos/B-comprobaciones-7-diciembre.md).

## 9. Diseño

### 9.1 Piezas (árbol principal y subárboles de evaluación generalizada)

Para mantener el diseño igual de limpio que en [02](02-arquitectura-y-configuracion.md) y [03](03-fase1-optimizacion.md), el ciclo de evaluación generalizada de la Fase 2 se estructura en un **árbol principal de 6 bloques (`G1` a `G6`)** y en **3 subárboles dedicados** (`G2`, `G3`, `G4`) en el orden exacto en que se ejecutan.

#### Paso a paso bloque a bloque (Árbol principal · bloques `G1` a `G6`)

1. **`G1` Vector de parámetros de diseño `x`**
   - **Entra:** la candidata numérica `x` propuesta por el optimizador (`L` en 1D, `(\theta, L)` o `(s, L)` en 2D, `(l_1, l_2)` en dos grietas independientes).
   - **Se define / calcula:** valida dimensión y límites frente a `bounds` y `CrackFamily`.
   - **Sale:** el vector validado `x` hacia `G2` (y sirve como base de la clave física completa de la caché).
   - **Qué ocurre en detalle:** gracias a esta entrada puramente numérica, el optimizador nunca contiene código geométrico específico de taladros, entallas o polilíneas.

2. **`G2` Construcción geométrica de la grieta (`modCrackGeometry` + `FFM_Crack` · detalle en Subárbol `G2`)**
   - **Entra:** `x` y la instancia de `CrackFamily` configurada para el problema (rayo desde punto, rayo desde contorno, par simétrico o polilínea).
   - **Se define / calcula:** traduce `x` a listas explícitas de segmentos `(p1, p2, seg_type)` separadas en `consolidated` (tramos previos ya abiertos) y `candidates` (tramos nuevos a evaluar), validando que no haya segmentos nulos ni retrocesos.
   - **Sale:** el objeto `FFM_Crack` hacia la rama tensional (`G3`) y hacia la rama energética (`G4`).
   - **Qué ocurre en detalle:** un mismo `FFM_Crack` representa indistintamente una recta inclinada, una polilínea de varios tramos, una grieta interior de dos puntas o varias grietas simultáneas.

3. **`G3` Rama tensional general (`FFMcracking` + `modCriteria` · detalle en Subárbol `G3`)**
   - **Entra:** `FFM_Crack` (tramos `candidates`), el ODB del estado de referencia (sin grieta en Fase 2) y `config.STRESS_CRITERION`.
   - **Se define / calcula:** extrae las componentes globales cartesianas `S11`, `S22`, `S12` tramo a tramo, las rota con `numpy` a la normal y tangente locales $(\sigma_{nn}, \sigma_{nt})$, mide la longitud interior dentro del material y evalúa la variante elegida (`'point'`, `'average'` o `'quadratic'`).
   - **Sale:** el factor tensional $t_{SC}(\mathbf{x})$ (y la longitud real dentro del material para `G4`) hacia `G5`.
   - **Qué ocurre en detalle:** en los casos en que `stress_profile` ya se precalculó para ese camino/ángulo, `G3` se evalúa en memoria sin reabrir Abaqus y sirve además como filtro gratuito antes de entrar en `G4`.

4. **`G4` Rama energética general (`FFMcracking` + Abaqus + `modCriteria` · detalle en Subárbol `G4`)**
   - **Entra:** `FFM_Crack` (`consolidated + candidates`), el modelo de entrada, el espesor real $B$ y los datos del contorno del estado de referencia.
   - **Se define / calcula:** inserta todos los segmentos XFEM simultáneamente con nombres únicos, ejecuta Abaqus verificando `.sta`, calcula $RE$ con signo mediante Betti por `(instancia, etiqueta)` (excluyendo instancias auxiliares) y calcula $DE = \int G_c B\,ds$ únicamente sobre `candidates` dentro del material.
   - **Sale:** el factor energético $t_{EC}(\mathbf{x})$ y el diccionario `details` (`RE`, `DE`, longitud interior, `ALLSE`/`ALLAE`) hacia `G5`.
   - **Qué ocurre en detalle:** concentra todo el coste de Abaqus; por eso cualquier candidata ya descartada por `G3` (filtro de $t_{SC}$) o ya presente en la caché física nunca llega a ejecutar `G4`.

5. **`G5` Acoplamiento de criterios (`modCriteria`)**
   - **Entra:** $t_{SC}(\mathbf{x})$ (de `G3`) y $t_{EC}(\mathbf{x})$ (de `G4`).
   - **Se define / calcula:** bajo carga proporcional calcula $t_{CC}(\mathbf{x}) = \max(t_{SC}(\mathbf{x}),\, t_{EC}(\mathbf{x}))$ (en la ampliación de carga no proporcional `F2-T9`, toma la menor carga de la intersección de los intervalos tensional y energético).
   - **Sale:** la evaluación completa (`[t_CC, t_SC, t_EC]`, `details`) hacia `G6`.
   - **Qué ocurre en detalle:** entrega exactamente el mismo contrato de datos que en la Fase 1, manteniendo compatibilidad total con `CachedObjective`, `ffm-trace.json` y `CrackResults`.

6. **`G6` Motor de optimización (`minimize_cc`: `'crossing'` en 1D / `'nested'` en 2D)**
   - **Entra:** la evaluación devuelta por `G5` y el presupuesto global `MAX_EVALUATIONS`.
   - **Se define / calcula:** actualiza la caché física completa, la traza y el mejor ODB (`on_best`), decide si continuar refinando y propone el siguiente vector candidato `x` (en 2D mediante el bucle exterior/interior `'nested'`, detallado en `§9.3`).
   - **Sale:** un nuevo candidato `x` de vuelta a `G1`, o el `OptimizationResult` definitivo al converger o agotar el presupuesto.
   - **Qué ocurre en detalle:** cierra el bucle de forma idéntica para cualquier geometría o topología de grietas.

#### Diagrama principal (Evaluación generalizada · Fase 2)

```mermaid
flowchart TD
    G1["G1. Vector de parámetros x"]:::prep
    G2["G2. Geometría de grieta<br/>(Subárbol G2)"]:::geom
    G3["G3. Rama tensional general<br/>(Subárbol G3)"]:::stress
    G4["G4. Rama energética XFEM + Betti<br/>(Subárbol G4)"]:::energy
    G5["G5. Acoplamiento t_CC = max(t_SC, t_EC)"]:::crit
    G6["G6. Optimizador minimize_cc<br/>('crossing' 1D / 'nested' 2D)"]:::opt

    G1 --> G2
    G2 --> G3
    G2 --> G4
    G3 --> G5
    G4 --> G5
    G5 --> G6
    G6 -->|"nuevo x"| G1

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef geom fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef stress fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef energy fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef crit fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    classDef opt fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
```

---

#### Subárbol G2 — Geometría y familias (`modCrackGeometry` + `FFM_Crack`)

##### Paso a paso bloque a bloque (`G2.1` a `G2.3`)

1. **`G2.1` Traducción en `CrackFamily`**
   - **Entra:** el vector `x` y el tipo de familia (recta desde punto, recta desde contorno, par simétrico, polilínea).
   - **Se define / calcula:** calcula los vértices 3D de todos los segmentos de la candidata y devuelve los límites dependientes `[l_min(ext), l_max(ext)]` y tipos de parámetro (`'angle'`, `'position'`, `'length'`).
   - **Sale:** la lista de tramos candidatos `(p1, p2, seg_type)` hacia `G2.2`.
   - **Qué ocurre en detalle:** permite que un par simétrico genere dos ramas simultáneas y que una polilínea genere $k$ segmentos consecutivos sin cambiar nada aguas abajo.
   - **Paso a paso interno:**
     1. Desempaqueta `x` según el esquema de la familia (p. ej. `(theta, L)` o `(s, L)`).
     2. Construye la lista ordenada de tuplas `(p1, p2, 'line')`.

2. **`G2.2` Validación geométrica del camino**
   - **Entra:** los tramos candidatos y los posibles tramos consolidados.
   - **Se define / calcula:** rechaza segmentos de longitud nula, tipos de segmento desconocidos, solapes o retrocesos que harían ambigua la superficie nueva.
   - **Sale:** listas validadas `consolidated` y `candidates` hacia `G2.3`.
   - **Qué ocurre en detalle:** evita divisiones por cero al calcular tangentes/normales o longitudes negativas en `evaluate_DE`.
   - **Paso a paso interno:**
     1. Verifica que `||p2 - p1|| > 0` y que `seg_type` sea un tipo admitido.
     2. Comprueba que no existan retrocesos ni solapes con `consolidated`.

3. **`G2.3` Instanciación de `FFM_Crack`**
   - **Entra:** `consolidated` y `candidates`.
   - **Se define / calcula:** crea el contenedor inmutable `FFM_Crack(consolidated=..., candidates=...)` con sus métodos `all_segments()`, `candidate_length()` y `consolidate()`.
   - **Sale:** `FFM_Crack` hacia `G3` y `G4`.
   - **Qué ocurre en detalle:** mantiene compatibilidad total con `FFM_Crack([p1, p2])` de los Ejemplos 1 y 2.
   - **Paso a paso interno:**
     1. Construye `FFM_Crack` copiando las listas (sin valores por defecto mutables).

##### Diagrama (Subárbol `G2`)

```mermaid
flowchart TD
    G21["G2.1 CrackFamily traduce x a tramos"]:::geom
    G22["G2.2 Validación geométrica (sin nulos/retrocesos)"]:::geom
    G23["G2.3 FFM_Crack (consolidated + candidates)"]:::geom
    G21 --> G22 --> G23

    classDef geom fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
```

---

#### Subárbol G3 — Rama tensional general (`FFMcracking` + `modCriteria`)

##### Paso a paso bloque a bloque (`G3.1` a `G3.3`)

1. **`G3.1` Lectura global de `S11`, `S22`, `S12` y cobertura en material (`F2-T3`)**
   - **Entra:** tramos `candidates` de `FFM_Crack`, el ODB del estado de referencia, el paso y el frame exactos.
   - **Se define / calcula:** fija paso, frame y base cartesiana global (guardando y restaurando el visor en `try/finally`), lee `S11`, `S22`, `S12` tramo a tramo con sus abscisas reales y mide la longitud efectiva dentro del material (activando bandera de salida si cruza un borde exterior y rechazando caminos vacíos o que salten huecos).
   - **Sale:** los arrays globales `(s, S11, S22, S12)` por tramo y la longitud interior real hacia `G3.2`.
   - **Qué ocurre en detalle:** elimina por completo la dependencia de `CSYS-1` y del estado previo del visor en Abaqus/CAE.
   - **Paso a paso interno:**
     1. Fija paso, frame y sistema cartesiano global en un bloque `try/finally`.
     2. Extrae `S11`, `S22`, `S12` y las abscisas reales de cada segmento (conservando los dos extremos en quiebros).
     3. Detecta salida por borde exterior y calcula la longitud interior `L_interior`.

2. **`G3.2` Rotación con `numpy` a normal y tangente locales**
   - **Entra:** `(S11, S22, S12)` y el ángulo $\alpha$ de cada tramo respecto al eje $x$.
   - **Se define / calcula:** aplica las ecuaciones exactas de transformación plana en `numpy`: $\sigma_{nn} = \sigma_{xx}\sin^2\alpha + \sigma_{yy}\cos^2\alpha - 2\sigma_{xy}\sin\alpha\cos\alpha$ y $\sigma_{nt} = (\sigma_{yy}-\sigma_{xx})\sin\alpha\cos\alpha + \sigma_{xy}(\cos^2\alpha - \sin^2\alpha)$.
   - **Sale:** el perfil rotado $(\sigma_{nn}(s), \sigma_{nt}(s))$ frente a la longitud de arco $s$ hacia `G3.3`.
   - **Qué ocurre en detalle:** en un quiebro entre dos tramos con ángulos $\alpha_1 \neq \alpha_2$, el perfil conserva explícitamente las dos normales distintas sin mezclarlas.
   - **Paso a paso interno:**
     1. Calcula $\sin\alpha, \cos\alpha$ por segmento a partir de `(p1, p2)`.
     2. Obtiene $\sigma_{nn}$ y $\sigma_{nt}$ vectorialmente en `numpy`.

3. **`G3.3` Evaluación de `STRESS_CRITERION` (`modCriteria` · `F2-T5`)**
   - **Entra:** $(\sigma_{nn}(s), \sigma_{nt}(s))$, `sigmac`, `tauc` y `config.STRESS_CRITERION`.
   - **Se define / calcula:** evalúa la variante seleccionada: `'point'` (mínimo puntual), `'average'` (integral promediada en $[0, l]$) o `'quadratic'` (combinada tensión–cortante minimizando también en el interior de cada tramo al cambiar el signo de $\sigma_{nn}$ y avisando si hay compresión sin contacto).
   - **Sale:** el factor tensional $t_{SC}(\mathbf{x})$ hacia `G5`.
   - **Qué ocurre en detalle:** el mismo módulo informa a `'crossing'` si el perfil es `non_decreasing` para activar modo monótono o no monótono.
   - **Paso a paso interno:**
     1. Selecciona la función de criterio según `config.STRESS_CRITERION`.
     2. Valida propiedades activas (`tauc > 0` si `'quadratic'`) y devuelve $t_{SC}$.

##### Diagrama (Subárbol `G3`)

```mermaid
flowchart TD
    G31["G3.1 Lectura global S11, S22, S12 y L_interior"]:::stress
    G32["G3.2 Rotación numpy a σ_nn y σ_nt por tramo"]:::stress
    G33["G3.3 Evaluación STRESS_CRITERION (modCriteria)"]:::stress
    G31 --> G32 --> G33

    classDef stress fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
```

---

#### Subárbol G4 — Rama energética general (`FFMcracking` + Abaqus)

##### Paso a paso bloque a bloque (`G4.1` a `G4.4`)

1. **`G4.1` Selección de dominio enriquecido e inserción XFEM (`F2-T1`, `F2-T2`)**
   - **Entra:** todos los segmentos (`consolidated + candidates`) de `FFM_Crack` y el modelo base.
   - **Se define / calcula:** comprueba hipótesis lineales al inicio, selecciona únicamente elementos sólidos compatibles del dominio enriquecido, añade MAXPS inalcanzable sólo a sus materiales, dimensiona el boceto con la caja envolvente e inserta todas las grietas/tramos simultáneamente con prefijos únicos registrando las instancias auxiliares.
   - **Sale:** el modelo agrietado listo para enviar a Abaqus hacia `G4.2`.
   - **Qué ocurre en detalle:** evita colisiones de nombres en modelos con varias grietas y protege piezas rígidas o no enriquecidas.
   - **Paso a paso interno:**
     1. Comprueba paso estático lineal y selecciona dominio sólido configurable.
     2. Genera las geometrías XFEM con prefijo único y registra las instancias auxiliares para excluirlas de Betti.

2. **`G4.2` Ejecución de Abaqus y verificación de terminación**
   - **Entra:** el modelo agrietado con nombre de job separado por papel.
   - **Se define / calcula:** lanza el solver en doble precisión restaurando `os.getcwd()` en `try/finally` y verifica tanto el estado del job como el cierre del `.sta` y el último frame del paso.
   - **Sale:** el ODB agrietado verificado (abierto en sólo lectura) hacia `G4.3`.
   - **Qué ocurre en detalle:** impide leer silenciosamente ODBs incompletos o crear `.lck` huérfanos si el análisis se interrumpe.
   - **Paso a paso interno:**
     1. Lanza el job con nombre exacto (sin borrar referencias consolidadas por subcadena).
     2. Comprueba estado, `.sta` y último frame; si falla, lanza error con el nombre del job.

3. **`G4.3` Trabajo recíproco de Betti con signo (`evaluate_RE`)**
   - **Entra:** desplazamientos `U` y fuerzas `RF`/`NFORC` (en `dataDouble`) de los nodos físicos del contorno identificados por `(instancia, etiqueta)` en ambos estados (excluyendo instancias auxiliares).
   - **Se define / calcula:** calcula $RE$ con signo (incluyendo toda la interacción elástica si hay varias grietas), aplica la tolerancia relativa $\varepsilon_{RE} T$ (`t_EC = inf` si $|RE| \le \varepsilon_{RE} T$, `NegativeEnergyError` si $RE < -\varepsilon_{RE} T$) y opcionalmente contrasta con `ALLSE`/`ALLAE` si `ENERGY_CHECK = True`.
   - **Sale:** $RE$ validado hacia `G4.4`.
   - **Qué ocurre en detalle:** funciona con desplazamientos impuestos, fuerzas concentradas y presiones repartidas en modelos multi-instancia.
   - **Paso a paso interno:**
     1. Empareja nodos activos del contorno por `(instancia, etiqueta)` sin contar doble en nodos mixtos.
     2. Evalúa $RE$ con signo y, si `ENERGY_CHECK`, comprueba la energía de historia.

4. **`G4.4` Energía disipada con espesor real (`evaluate_DE`) y $t_{EC}$**
   - **Entra:** la longitud interior de `candidates` dentro del material (procedente de `G3.1`), el espesor real $B$ leído de la sección sólida, $G_c$ y $RE$.
   - **Se define / calcula:** integra $DE = \int_{\Gamma_{\text{nueva, int}}} G_c(s)\,B(s)\,ds$ (excluyendo `consolidated` y extensiones auxiliares al vacío) y calcula $t_{EC} = \sqrt{DE / RE}$.
   - **Sale:** $t_{EC}(\mathbf{x})$ y `details` hacia `G5`.
   - **Qué ocurre en detalle:** al tomar la longitud interior de la misma lectura que las tensiones, `evaluate_DE` no necesita volver a muestrear el ODB agrietado y paga exactamente la superficie nueva creada por todas las grietas candidatas.
   - **Paso a paso interno:**
     1. Lee el espesor $B$ de la sección sólida del dominio enriquecido (rechaza axisimétricos).
     2. Calcula $DE$ sobre `candidates` dentro del material y devuelve $t_{EC} = \sqrt{DE/RE}$.

##### Diagrama (Subárbol `G4`)

```mermaid
flowchart TD
    G41["G4.1 Dominio sólido e inserción XFEM simultánea"]:::energy
    G42["G4.2 Job Abaqus (doble precisión) + verificación .sta"]:::energy
    G43["G4.3 Betti por (instancia, etiqueta) y signo de RE"]:::energy
    G44["G4.4 DE con espesor B sobre candidates → t_EC"]:::energy
    G41 --> G42 --> G43 --> G44

    classDef energy fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
```

### 9.2 Decisiones

| Aspecto | Decisión | Motivo |
|---|---|---|
| Representación de la grieta | Adoptar el diseño de la rama de Israel: listas `consolidated` y `candidates` de tuplas `(p1, p2, seg_type)` (puntos 3D, `seg_type='line'` por defecto). Método `consolidate()` devuelve una nueva `FFM_Crack` con los candidatos movidos a `consolidated` y `candidates=[]`; `candidate_length()` y `all_segments()` como utilidades. `FFM_Crack([p1, p2])` equivale a `consolidated=[]`, `candidates=[(p1, p2, 'line')]` | Sirve a la vez para grietas de varios tramos y para la Fase 3 |
| Compatibilidad | `FFM_Crack([(x1,y1,0),(x2,y2,0)])` sigue funcionando y equivale a un segmento candidato | Los ejemplos 1 y 2 no cambian |
| Familias | Objetos que traducen un vector de parámetros en segmentos y dan sus límites | El optimizador no necesita saber de geometría |
| Tensiones | Extraer las componentes globales cartesianas explícitamente una sola vez a lo largo de todo el camino (sin depender de la transformación activa del visor ni de la orientación material local) y rotarlas con `numpy` a la normal de cada tramo; usar visor temporal o guardar y restaurar el estado del visor en `try/finally` | Un solo sistema de coordenadas; vale para cualquier polilínea |
| Criterios | Funciones intercambiables elegidas por bandera | Añadir una variante no toca el orquestador |
| Nodos de contorno | Clave física `(instancia, etiqueta)` y regiones activas según F0-T4. Las instancias auxiliares identificadas por su función quedan fuera del trabajo de Betti | Conserva los nodos físicos aunque sus piezas se llamen `Crack-*` |
| Hipótesis | Comprobación al inicio: paso estático lineal, sin no linealidad geométrica; las ampliaciones activan únicamente su propio permiso (p. ej. deformación propia en F2-T9) sin desactivar las demás | Fallo temprano y claro |
| Dominio enriquecido | Selector básico en F2-T1 (devuelve secciones y materiales asignados), ampliado en F2-T2 a selección configurable. Por defecto, los elementos sólidos de todas las instancias; el daño MAXPS se añade sólo a los materiales del dominio | Un ensamblaje puede tener cuerpos rígidos, piezas sin elementos sólidos o piezas que no deben agrietarse |
| Nombres y sesión | Prefijo propio e identificador por grieta en pieza, instancia, característica, interacción, peticiones de salida, bocetos y objetos de sesión; limpiar sólo los objetos creados en la evaluación; ejecutar en sesión dedicada o negarse a descartar una MDB de usuario sin guardar (API para detectar MDB sin guardar: por comprobar) | No chocar con el modelo del usuario, sus datos ni una segunda grieta |
| Familias | Una interfaz común (`modCrackGeometry`): construir la grieta a partir de los parámetros, dar los límites de cada uno con su tipo (`'angle'`, `'position'` o `'length'`) y unidad, devolver el `StressProfile` y los límites en longitud `[l_min(ext), l_max(ext)]` para cualquier parámetro exterior dado, y decir cuál es la longitud. Rayo desde un punto y rayo desde un contorno en F2-T4; par simétrico en F2-T6; prefijo de una polilínea en la Fase 4 | Las fases siguientes cuentan con familias que F2-T4 no crea, y `'nested'` necesita obtener del parámetro exterior la tolerancia (`ANGLE_TOLERANCE` o `POSITION_TOLERANCE`), el intervalo de longitudes y el `StressProfile` sin romper la firma de `minimize_cc` |

**Efecto del #17 en F2-T1 y F2-T2.** F2-T1 selecciona los elementos sólidos compatibles del dominio enriquecido. F2-T2 registra por identidad las instancias auxiliares de `crackLocation` al generarlas, reúne las preexistentes que pueda identificar de forma inequívoca y pasa esa información al selector y a la extracción de F0-T4. En modelos importados se comprobará si Abaqus permite recuperar su identidad por la definición XFEM. Si esa información no está disponible, los modelos con geometría auxiliar preexistente requieren una declaración explícita. Los nombres generados sirven para evitar colisiones y para limpiar objetos propios. La selección de elementos del dominio y la selección de nodos de contorno son independientes: una pieza física puede quedar fuera del dominio enriquecido y seguir aportando trabajo exterior.

**Aceptación adicional en F2-T2.** Comprobar un ensamblaje con geometría auxiliar identificada y una pieza física `Crack-Plate` con condiciones activas. La geometría auxiliar aporta aristas a `crackLocation` y queda fuera del dominio sólido y de las claves de Betti. La pieza física aporta trabajo aunque el dominio configurable excluya sus elementos. La prueba cubre que la clasificación conserva la identidad al introducir otra grieta.

**Estado del código de la rama.** Es un trabajo a medio hacer y no se puede usar tal cual. Leído en `src/FFMcracking.py` de la rama:

| Qué | Dónde | Efecto |
|---|---|---|
| Los valores por defecto del constructor usan `added_crack_geom` y `curr_crack_geom`, que en ese punto todavía no existen | `FFM_Crack.__init__` | `NameError` al evaluar esa definición de clase de forma aislada (en módulo completo falla antes Python 3 en las importaciones locales) |
| Listas vacías como valores por defecto | `FFM_Crack.__init__` | Todos los objetos comparten la misma lista |
| `evaluate_DE` y `extractStresses_crackpath` siguen usando `tips_coordinates`, que la clase ya no tiene | Funciones de energía y de tensiones | Error en cuanto se llaman |
| Importaciones con asterisco dentro de funciones | Cuatro funciones | Primer error al compilar el módulo en Python 3 (`SyntaxError`), antes que el `NameError` del constructor. Es lo que se corrigió en `main` para Abaqus 2024 |
| El método `consolidade_crack_extension` sólo añade un segmento recibido sin mover ni vaciar `candidates`, los tipos desconocidos se omiten con un mensaje y el orquestador no construye la referencia agrietada | `FFM_Crack` y orquestador | Errata en el nombre y semántica incompleta; se conserva la separación en tramos actuales y añadidos, pero consolidando de una vez, vaciando `candidates` y rechazando tipos desconocidos |

Por eso la propuesta del plan para el punto de decisión P5 es rehacer la grieta de varios tramos sobre `main`, conservando el diseño de la rama: grieta actual, grieta añadida y un tipo por segmento. La decisión es de Israel. El detalle está en el dosier [R7](anexos/investigacion/R7-crecimiento-grieta.md).

### 9.3 Optimización con varios parámetros

Enlaza con el apartado 9 de la [Fase 1](03-fase1-optimizacion.md).

| Parámetros | Estrategia | Coste orientativo |
|---|---|---|
| Longitud y ángulo | Anidada, `'nested'`: para cada ángulo, cruce en longitud; búsqueda escalar exterior sobre el ángulo | Unos 8 análisis con grieta por ángulo para un arco unimodal. Con sección áurea, reducir un arco de 90° a 5° pide 8 ángulos (7 contracciones), y a 1°, 11 (10 contracciones): de 64 a 88 análisis con grieta sin poda (excluye referencia, barrido exterior grueso y mínimos extra) |
| Longitud, ángulo e inicio *(ampliación futura)* | `'bayesian_composite'` con filtro de $t_{SC}$ y refinamiento local (fuera del núcleo de 2 estrategias de Fase 1) | 30 a 60 análisis |
| Con varias topologías | Una optimización por topología y comparación | Se multiplica por el número de topologías |

El filtro barato reduce mucho estos números: toda candidata cuyo $t_{SC}$ supere el mejor valor encontrado se descarta sin análisis. Antes de lanzar nada, un mapa de $t_{SC}$ sobre ángulo e inicio ya indica dónde no hay que buscar.

![Optimización con 2 parámetros en Fase 2 ('nested'): filtro gratuito de t_SC y arranque en caliente](figuras/esquema-fase2-nested-optimizacion.png)

#### Árbol y paso a paso de la estrategia anidada `'nested'` (`N1` a `N6`)

1. **`N1` Mapa gratuito de $t_{SC}$ sobre el parámetro exterior**
   - **Entra:** `CrackFamily` (con el rango exterior de ángulos $\theta$ o posiciones $s$ o primera longitud $l_1$), el ODB sin grieta y `config`.
   - **Se define / calcula:** genera la malla gruesa exterior y, sin lanzar ninguna grieta en Abaqus, calcula el `StressProfile` y los límites dependientes `[l_min(ext), l_max(ext)]` de cada valor exterior.
   - **Sale:** los perfiles tensionales gratuitos y la cola inicial de valores exteriores hacia `N2`.
   - **Qué ocurre en detalle:** permite ordenar primero los ángulos/posiciones más prometedores (menor $t_{SC}$) para obtener pronto un buen valor `t_mejor` que maximice la poda en `N2`.

2. **`N2` Filtro y poda exterior sin Abaqus**
   - **Entra:** el siguiente valor exterior candidato (`ext_k`), su `StressProfile` y el mejor factor global conocido `t_mejor`.
   - **Se define / calcula:** si el perfil es no decreciente y ya cumple $t_{SC}(l_{\min}(\text{ext}_k)) \ge t_{\text{mejor}}$ (o, en criterio promediado, si el mínimo global de $t_{SC}$ en ese camino supera $t_{\text{mejor}}$), **descarta ese valor exterior entero sin lanzar Abaqus**; si pasa el filtro y $t_{SC}$ no decrece, recorta además $l_{\max}$ donde $t_{SC}$ alcanza `t_mejor`.
   - **Sale:** si pasa el filtro, envía `ext_k` y su dominio recortado hacia `N3`; si se poda, pasa directamente al siguiente valor exterior en `N4`.
   - **Qué ocurre en detalle:** en una búsqueda de ángulo sobre $[-45^\circ, +45^\circ]$, este paso elimina gratuitamente gran parte de los ángulos extremos sin consumir presupuesto.

3. **`N3` Búsqueda interior 1D con `'crossing'` y arranque en caliente**
   - **Entra:** `ext_k`, su `StressProfile`, `[l_min, l_max]` recortado, la longitud óptima vecina $l^*_{\text{prev}}$ (si existe) y el presupuesto global restante `budget_left`.
   - **Se define / calcula:** ejecuta la estrategia determinista **`'crossing'`** de la Fase 1 (en modo monótono o no monótono) sobre la longitud interior $l$, usando $l^*_{\text{prev}}$ para orientar el barrido inicial y compartiendo la caché física completa `(referencia, familia, topología, ext_k, l)`. El respaldo interior `'bayesian'` sólo se lanza si su cuota fija cabe en `budget_left`.
   - **Sale:** el mínimo interior $t_c(\text{ext}_k)$ y su longitud óptima $l^*(\text{ext}_k)$ hacia `N4`.
   - **Qué ocurre en detalle:** reutiliza exactamente el motor de Fase 1 sin duplicar lógica; al actualizar `t_mejor`, vuelve todavía más exigente la poda en `N2` para los ángulos siguientes.

4. **`N4` Decisor exterior (`ANGLE_TOLERANCE` / `POSITION_TOLERANCE` / presupuesto)**
   - **Entra:** los valores exteriores ya resueltos `(ext_i, t_c(ext_i))`, la tolerancia exterior (`ANGLE_TOLERANCE` o `POSITION_TOLERANCE`) y `budget_left`.
   - **Se define / calcula:** comprueba si quedan puntos de la malla gruesa, si el intervalo alrededor del mejor valor exterior ya cumple la tolerancia pedida o si se agotó `MAX_EVALUATIONS`.
   - **Sale:** si falta refinar y hay presupuesto, pasa a `N5`; si ya cerró o agotó presupuesto, pasa a `N6`.
   - **Qué ocurre en detalle:** usa una búsqueda exterior robusta de intervalo (malla gruesa + refinamiento acotado) en lugar de parábolas sensibles al ruido interior.

5. **`N5` Selección del siguiente valor exterior candidato**
   - **Entra:** los mínimos locales detectados en el parámetro exterior y el mejor vecino evaluado.
   - **Se define / calcula:** propone el siguiente ángulo $\theta$ o posición $s$ para estrechar el intervalo del mejor mínimo exterior (sin repetir puntos ya en caché).
   - **Sale:** el nuevo `ext_k` de vuelta a `N2`.
   - **Qué ocurre en detalle:** cada candidato nuevo vuelve a pasar por el filtro gratuito `N2` antes de gastar análisis en `N3`.

6. **`N6` Resultado 2D (`OptimizationResult`) y comparación de topologías**
   - **Entra:** el historial completo de evaluaciones y el ganador global `(ext*, l*)` según la regla única de selección.
   - **Se define / calcula:** empaqueta `OptimizationResult` (con `x = (ext*, l*)`, `t_c`, contadores globales, ángulos descartados sin análisis y traza `ffm-trace.json`); si compiten varias topologías (p. ej. 1 grieta vs. 2 simétricas en `F2-T6`), compara sus $t_c$ y selecciona la de menor carga.
   - **Sale:** el resultado final hacia `exampleN.py` y `modVisualization.py` (mapa o cortes 2D + contorno con tensión normal al tramo).
   - **Qué ocurre en detalle:** mantiene el mismo formato de salida y trazabilidad que en 1D.

#### Diagrama (Estrategia anidada `'nested'` · `N1`–`N6`)

```mermaid
flowchart TD
    N1["N1. Mapa gratuito de t_SC y malla exterior"]:::prep
    N2{"N2. ¿Pasa el filtro t_SC<br/>(< t_mejor)?"}:::decision
    N3["N3. Búsqueda interior 1D con 'crossing'<br/>(arranque en caliente + caché física)"]:::work
    N4{"N4. ¿Cumple tolerancia exterior<br/>o sin presupuesto?"}:::decision
    N5["N5. Proponer siguiente ángulo / posición"]:::work
    N6["N6. OptimizationResult 2D<br/>(y comparación entre topologías)"]:::out

    N1 --> N2
    N2 -->|"sí"| N3
    N2 -->|"no · podado (0 Abaqus)"| N4
    N3 --> N4
    N4 -->|"no · seguir"| N5
    N5 --> N2
    N4 -->|"sí · fin"| N6

    classDef prep fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef work fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef out fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
```

Lo que hay que fijar en `'nested'` antes de programarla:

| Aspecto | Propuesta |
|---|---|
| Tolerancia exterior | `ANGLE_TOLERANCE`, en grados, y `POSITION_TOLERANCE`, en unidades de longitud. Se eligen según el tipo de parámetro exterior (`'angle'`, `'position'` o `'length'`) que declara la familia (o mediante el argumento opcional `param_types` en pruebas sintéticas N2 sin `CrackFamily`) |
| Interfaz con `minimize_cc` | Extensión retrocompatible: `minimize_cc` recibe un gancho opcional `family` / `stress_evaluator` (o adaptador de problema) que, para cualquier vector exterior, entrega el `StressProfile` (o perfil de $t_{SC}$ para el filtro) y los límites dependientes `[l_min(ext), l_max(ext)]` a la búsqueda interior 1D |
| Presupuesto | `MAX_EVALUATIONS` es el total global: el contador se comprueba antes de **cada** análisis con grieta, incluido cualquier respaldo (no se lanza un respaldo `'bayesian'` clásico si su cuota fija no cabe). Al agotar el presupuesto devuelve el mejor punto realmente evaluado y motivo `presupuesto agotado` (no `convergido`). El valor inicial, 15, no alcanza para una búsqueda anidada: hay que subirlo |
| Búsqueda exterior | La función del ángulo, el mínimo sobre la longitud, tiene ruido, por la tolerancia interior y por el escalonado, y puede tener varios mínimos. Una malla gruesa de ángulos seguida de un refinamiento acotado es más segura que una búsqueda por parábolas |
| Poda entre ángulos | La búsqueda interior recibe el mejor valor encontrado hasta ese momento. Descartar un ángulo completo por $t_{SC}(l_{\min})$ y recortar $l_{\max}$ en el primer cruce con el óptimo actual sólo es válido cuando $t_{SC}$ está garantizada no decreciente; si no (criterio promediado), usar una cota inferior válida en las longitudes restantes o no podar el ángulo entero (la poda individual de cada candidata por su propio $t_{SC}$ sí vale) |
| Arranque en caliente | La longitud óptima del ángulo vecino centra el barrido del siguiente. Propone puntos; no traslada resultados |
| Clave de la caché | Estado de referencia, familia, identificador de topología/configuración si coexisten varios y **todos los parámetros físicos libres** (`(theta, l)` en ángulo, `(s, l)` en inicio), nunca la longitud sola ([02](02-arquitectura-y-configuracion.md)) |

## 10. Plan paso a paso

Para seguir las dependencias sin flechas cruzadas, las tareas de la Fase 2 (`F2-T1` a `F2-T13`) se agrupan en **4 etapas (`F2-E1` a `F2-E4`)**, seguidas de su **subárbol de dependencias internas**:

#### Paso a paso por etapas (`F2-E1` a `F2-E4`)

1. **`F2-E1` Base robusta y grieta multi-tramo (`F2-T1`, `F2-T2`, `F2-T3`)**
   - **Entra:** el núcleo de Fase 1 + F0-T4 y la decisión de diseño sobre `FFM_Crack`.
   - **Se define / calcula:** endurece el núcleo 2D (`F2-T1`: espesor $B$, cargas aplicadas, validación `.sta`/huella con `*INCLUDE`), adapta `FFM_Crack` y `generate_crack` a segmentos múltiples (`F2-T2` 1/2), implementa la extracción global rotada con `numpy` y longitud en material (`F2-T3`), y cierra `evaluate_DE` + pruebas colineales/curvas (`F2-T2` 2/2).
   - **Sale:** un núcleo capaz de evaluar cualquier polilínea 2D en cualquier orientación y espesor, base común para `F2-E2` y para las Fases 3 y 4.
   - **Qué ocurre en detalle:** es el principal cuello de botella técnico de la Fase 2; una vez cerrado, desbloquea en paralelo familias, criterios y múltiples grietas.

2. **`F2-E2` Familias, criterios y múltiples grietas (`F2-T4`, `F2-T5`, `F2-T6`)**
   - **Entra:** el núcleo multi-tramo de `F2-E1` y `minimize_cc` de la Fase 1.
   - **Se define / calcula:** crea `modCrackGeometry.py` y la estrategia anidada `'nested'` (`F2-T4`, Mínimo), implementa `modCriteria.py` con `'point'`/`'average'`/`'quadratic'` (`F2-T5`, Objetivo) y valida la competencia entre 1 y 2 grietas simultáneas (`F2-T6`, Objetivo).
   - **Sale:** todas las capacidades de generalización geométrica, tensional y topológica listas para validarse en `F2-E3`.
   - **Qué ocurre en detalle:** separa claramente el nivel Mínimo (`F2-T4`) del Objetivo (`F2-T5`, `F2-T6`), de modo que los hitos H4 y H5 avanzan sin bloquearse.

3. **`F2-E3` Validación con modelos `.inp` nuevos, selector GUI y cierre (`F2-T7`, `F2-T13`, `F2-T12`)**
   - **Entra:** las capacidades de `F2-E2` y el catálogo de casos del apartado 11.
   - **Se define / calcula:** genera los archivos `.inp` de prueba y ejecuta el catálogo de validación Mínimo (`F2-T7-M`, casos 1–4 con estudio GCI) y Objetivo (`F2-T7-O`, casos 5–10 incluidas placas de PMMA); añade el menú selector interactivo de `.inp` en GUI (`F2-T13`) y actualiza wiki bilingüe, READMEs y `AGENTS.md` (`F2-T12`).
   - **Sale:** la Fase 2 validada (Hitos H4 y H5) y utilizable desde Abaqus/CAE sobre cualquier `.inp` sin editar código.
   - **Qué ocurre en detalle:** garantiza que cada caso emite un veredicto explícito con archivos `.inp` reproducibles.

4. **`F2-E4` Ampliaciones opcionales (`F2-T8` a `F2-T11`)**
   - **Entra:** el núcleo validado de `F2-E1`–`F2-E2` (si hay tiempo y acuerdo con Israel).
   - **Se define / calcula:** mixticidad energética con `CRKDISP` (`F2-T8`), carga no proporcional/residual (`F2-T9`), interfase 2D (`F2-T10`) y estudio de viabilidad 3D (`F2-T11`).
   - **Sale:** extensiones acotadas con criterio explícito de entrada y sin retrasar las Fases 3 y 4.
   - **Qué ocurre en detalle:** son independientes entre sí y se abordan sólo si cumplen sus condiciones previas de la tabla `F2-T8` a `F2-T11`.

#### Árbol principal por etapas (Fase 2)

```mermaid
flowchart TD
    E1["F2-E1. Núcleo robusto y grieta multi-tramo<br/>(F2-T1 → F2-T2 / F2-T3)"]:::min
    E2["F2-E2. Familias 'nested', criterios y 1 vs. 2 grietas<br/>(F2-T4 · F2-T5 · F2-T6)"]:::obj
    E3["F2-E3. Validación (.inp), selector GUI y docs<br/>(F2-T7-M/O → F2-T13 → F2-T12)"]:::val
    E4["F2-E4. Ampliaciones opcionales<br/>(F2-T8 · F2-T9 · F2-T10 · F2-T11)"]:::amp

    E1 --> E2 --> E3
    E2 -.->|"opcional"| E4

    classDef min fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef obj fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef val fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    classDef amp fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
```

#### Subárbol de dependencias internas (`F2-T1` a `F2-T13`)

```mermaid
flowchart TD
    subgraph S1["Etapa F2-E1 · Núcleo y multi-tramo (Mínimo)"]
        T1["F2-T1 Núcleo robusto"]:::min
        T2a["F2-T2 (1/2) FFM_Crack y corte XFEM"]:::min
        T3["F2-T3 Tensiones globales y L_interior"]:::min
        T2b["F2-T2 (2/2) evaluate_DE y pruebas"]:::min
        T1 --> T2a --> T3 --> T2b
    end

    subgraph S2["Etapa F2-E2 · Familias, criterios y topologías"]
        T4["F2-T4 Familias y 'nested' (Mín.)"]:::min
        T5["F2-T5 Criterios intercambiables (Obj.)"]:::obj
        T6["F2-T6 Una o dos grietas (Obj.)"]:::obj
        T4 --> T6
    end

    subgraph S3["Etapa F2-E3 · Validación, menú GUI y docs"]
        T7M["F2-T7-M Casos 1–4 y entalla V (Mín.)"]:::min
        T7O["F2-T7-O Casos 5–10 y PMMA (Obj.)"]:::obj
        T13["F2-T13 Selector interactivo .inp (Obj.)"]:::obj
        T12["F2-T12 Documentación y wiki"]:::val
        T7M --> T12
        T7O --> T13 --> T12
    end

    subgraph S4["Etapa F2-E4 · Ampliaciones opcionales"]
        T8["F2-T8 Mixticidad energía"]:::amp
        T9["F2-T9 Carga no proporcional"]:::amp
        T10["F2-T10 Interfase 2D"]:::amp
        T11["F2-T11 Viabilidad 3D"]:::amp
        T8 -.-> T10
    end

    T3 --> T4
    T3 --> T5
    T2b --> T6
    T4 --> T7M
    T4 --> T7O
    T5 -.->|"otros criterios"| T7O
    T6 -->|"caso 9"| T7O
    T5 --> T8
    T1 --> T9
    T2b --> T10
    T1 --> T11

    classDef min fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef obj fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef val fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87
    classDef amp fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#334155
```

La ejecución de `F2-T2` y `F2-T3` sigue una secuencia acoplada: primero `FFM_Crack` y `generate_crack` (`F2-T2`, parte 1), después la lectura general de tensiones y de longitud dentro del material (`F2-T3`), y por último la reescritura de `evaluate_DE` y las pruebas colineales y geométricas (`F2-T2`, parte 2). Los casos de validación de nivel Mínimo (1 a 4, incluida la entalla en V en modo I) sólo usan el criterio puntual: dependen de F2-T4 y no de F2-T5, y desbloquean su documentación (F2-T12) sin esperar al nivel Objetivo. Las dos grietas de F2-T6 necesitan los tramos y nombres por grieta de F2-T2, la interfaz de familias de F2-T4, y alimentan el caso 9 del nivel Objetivo. La interfase de F2-T10 necesita además el criterio combinado y la tenacidad por modo.

### F2-T1. Núcleo robusto para modelos generales

| | |
|---|---|
| **Para qué** | Que el resultado sea correcto fuera del ejemplo actual |
| **Pasos** | Organizados en tres bloques comprobables: **Bloque 1 (admisión y dominio):** 1. Espesor en `DE` leído de la sección sólida del dominio enriquecido (múltiples secciones sólo si todo el corte cae en una o coinciden espesores; rechazar axisimétricos; apartado 6.1). 2. Selector básico de elementos compatibles (devuelve secciones y materiales asignados; base de F2-T2) y comprobación de hipótesis al inicio (paso estático, sin no linealidad geométrica ni contacto, material elástico lineal, sin cargas de volumen ni campos predefinidos; ampliaciones como F2-T9 activan sólo su permiso explícito). **Bloque 2 (extracción y energía):** 3. Contrastar en modelos generales la regla de energía con signo implantada en **F1-T3** (sin `math.fabs`, tolerancia relativa $\varepsilon_{RE} T$). 4. Validación con cargas aplicadas (carga concentrada y presión repartida), comparando $-\sum\text{NFORC}$ con la carga aplicada (nodos sólo cargados) y carga + reacción (nodos mixtos), y pidiendo `ALLSE` y `ALLAE` cuando `ENERGY_CHECK` esté activa. 5. Entradas del criterio tensional: perfil no vacío, valores finitos y `sigmac`/`Gc` positivos finitos antes de derivar parámetros; propagar errores de lectura con contexto. **Bloque 3 (jobs y caché):** 6. Proteger una MDB de usuario sin guardar (API por comprobar) y garantizar limpieza/cierre en `try/finally` abriendo ODBs en sólo lectura (`session.openOdb`) y limpiando objetos temporales (`Path-1`, `CSYS-1`, vista, colisiones de nombre). 7. Rutas absolutas antes de cambiar de carpeta, restaurar `os.getcwd()` en `try/finally`, nombre de modelo con `os.path.splitext`, igualar `explicitPrecision` y MAXPS sólo en materiales del dominio. 8. Huella de la caché con `*INCLUDE`, salidas pedidas y precisión; al reutilizar, validar existencia de paso, último frame y campos; verificar que los dos análisis terminaron y llegaron al final del paso (si no, error con nombre del job). Los nodos por instancia/etiqueta y la lectura por precisión de `NFORC` se adelantan a F0-T4 |
| **Entregable** | Cambios en `FFMcracking.py`, incorporación de `ENERGY_CHECK` en `modConfig.py` y pruebas con dobles de los módulos de Abaqus, como las del commit retirado `66ec51b` |
| **Aceptación** | En copias limpias del repositorio, el ejemplo 1 coincide en ambas ramas, $RE$ y $DE$ dentro de tolerancia declarada, y el ejemplo 2 coincide con la misma lista de longitudes o mismo estado RNG. Al escalar todo el espesor por 2 de forma uniforme, el factor se mantiene bajo desplazamiento puro y presión pura y se duplica bajo fuerza total pura con apoyos homogéneos. En un modelo con dos pasos lineales de distinta amplitud, pidiendo el primero, el factor es el del primero aunque el visor muestre el segundo. Cambiar un `*INCLUDE` invalida la caché. Oráculo energético (`U = ALLSE + ALLAE`, o elementos de integración completa): fuerza pura con apoyos homogéneos da $RE=U_2-U_1$; desplazamiento puro da $U_1-U_2$; control mixto da $RE=U_1-U_2+P^\top(u_2-u_1)$. Un análisis fallido o una excepción intermedia no dejan `.lck` ni MDB abierta y respetan una MDB previa sin guardar; dos llamadas consecutivas con rutas relativas devuelven lo mismo; colisiones de nombre e invalidez de salidas en caché se rechazan con claridad. El modelo de dos instancias se comprueba en F0-T4 |
| **Abaqus** | Sí, para los modelos de comprobación |
| **Confirmación** | **Sí**: cambia la función central |

Qué se sabe ya de los pasos 6 a 8, por las comprobaciones del 7 de diciembre ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)):

- **Sólo lectura.** Con el ODB abierto en sólo lectura, la extracción de tensiones y la energía disipada dan exactamente lo mismo que hoy, y no se crea el archivo `.lck`. La prueba se hizo con `odbAccess.openOdb`. La forma que la documentación describe para una sesión de CAE es `session.openOdb`, que registra el ODB en la sesión y abre en sólo lectura por defecto: es la que se propone.
- **`explicitPrecision`** sólo afecta a Abaqus/Explicit. Hoy vale `DOUBLE` en un análisis y `SINGLE` en el otro, sin efecto. Igualarlo es limpieza.
- **Daño MAXPS.** En un material sin enriquecer sólo produce avisos; el resultado es idéntico. Si le falta a un material enriquecido, Abaqus da error. Cuando el dominio enriquecido abarque todas las instancias, todos los materiales lo necesitan.
- **Objetos temporales.** La extracción deja en la sesión el camino `Path-1`, el sistema `CSYS-1` y la vista transformada. No se ha comprobado que causen un fallo; se limpian por higiene.

### F2-T2. Grieta de varios tramos

| | |
|---|---|
| **Para qué** | Base común de las grietas no rectas y del crecimiento |
| **Pasos** | 1. Llevar el diseño de `origin/5-calculate-advancing-cracks` a `main` con la API de `FFM_Crack` del apartado 9.2 (`consolidated`, `candidates`, `consolidate()`, `candidate_length()`, `all_segments()`); la rama no se puede importar. 2. Constructor sin valores por defecto mutables ni referencias a otros argumentos, manteniendo la firma de dos puntos y validando la geometría (ningún tramo nulo ni tipo de segmento desconocido). 3. Adaptar `generate_crack` a listas de segmentos (el perfil de tensiones sobre `candidates` llega con F2-T3). 4. Rehacer `evaluate_DE` tras F2-T3: integra $G_c B$ sobre la unión de la nueva superficie candidata **dentro del material**, tomando la longitud en material de la misma lectura de camino que las tensiones (F2-T3, cortes con aristas), sin consultar el ODB con grieta ni usar la longitud dibujada en bruto; excluye `consolidated`, solapes, puentes entre puntas, retrocesos y extensiones auxiliares al vacío, y rechaza geometría con retrocesos o ambigua. 5. Dimensionar la hoja del boceto con la caja que envuelve todos los tramos. 6. Una grieta con sólo `consolidated` sirve de estado de referencia. 7. Nombres con prefijo propio e identificador por grieta. 8. Ampliar el selector básico de F2-T1 a dominio enriquecido configurable (apartado 9.2). 9. Dos pruebas mínimas en Abaqus antes de dar por buena una polilínea: mantener el **mismo camino físico** desplazando la malla (quiebro dentro de un elemento frente al mismo quiebro sobre una arista), y arranque en un contorno curvo comparando frente a una referencia que alcance sin ambigüedad el contorno discretizado, comprobando convergencia del corte y de $RE$. Si una variante falla, imponer una restricción geométrica verificable y volver a probar |
| **Entregable** | `FFM_Crack` ampliada y pruebas |
| **Aceptación** | Los ejemplos 1 y 2 no cambian. Una grieta de dos tramos colineales da el mismo resultado que una de un tramo comparando por separado longitud, $DE$, $RE$, $t_{SC}$ y $t_{EC}$. Con un tramo consolidado y uno candidato, `evaluate_DE` paga sólo el candidato sin consultar el ODB agrietado; con dos puntas interiores paga la suma sin el hueco intermedio. Un tramo nulo, tipo desconocido o retroceso se rechazan. Las dos pruebas mínimas pasan el contraste o aplican y verifican una restricción geométrica explícita (documentar una diferencia no aprueba; si persiste sin solución, se declara no soportado) |
| **Abaqus** | Sí |
| **Confirmación** | **Sí**: afecta a ambos ejemplos. Conviene acordar con Israel cómo se integra su rama |

Por qué las dos pruebas mínimas. En Abaqus, una grieta XFEM que puede propagarse corta elementos enteros, y cada elemento lleva una sola superficie de corte. La documentación no dice qué ocurre con un quiebro de la polilínea dentro de un elemento. Y en un contorno curvo mallado con elementos lineales, el punto exacto del contorno entre dos nodos queda desplazado una flecha en el punto medio de la cuerda respecto del borde discretizado (dentro del material en un taladro cóncavo o fuera en un borde exterior convexo): una grieta dibujada desde un punto interior podría dejar un ligamento sin cortar junto al borde, haciendo caer la energía liberada. En el ejemplo la grieta arranca en un nodo y el problema no aparece.

### F2-T3. Tensiones sobre caminos generales

| | |
|---|---|
| **Para qué** | Evaluar el criterio tensional en cualquier polilínea |
| **Pasos** | 1. Fijar en la lectura el paso, el frame y la variable; obtener explícitamente las componentes en la base cartesiana global, sin depender de transformaciones activas del visor ni orientaciones locales, guardando y restaurando el estado del visor en `try/finally` (o visor temporal). 2. Extraer las componentes globales `S11`, `S22` y `S12` tramo a tramo, con los dos extremos de cada tramo: en un quiebro hay dos normales, una por tramo, y el perfil lleva los dos valores. 3. Verificar en cada segmento las abscisas, los extremos, la cobertura interior del dominio discretizado y las discontinuidades entre `S11`, `S22` y `S12`. Si el camino sale del material por un borde exterior, devolver la longitud interior dentro del material y una bandera explícita de salida (usada por `evaluate_DE` y la Fase 3); dar error **sólo** si el camino queda vacío o si vuelve a entrar en el material tras cruzar un hueco interior, y nunca interpolar ni integrar a través de un hueco sin material. 4. Rotarlas con `numpy`. Con el tramo a un ángulo $\alpha$ del eje $x$, tangente $(\cos\alpha,\sin\alpha)$ y normal $(-\sin\alpha,\cos\alpha)$: $\sigma_{nn}=\sigma_{xx}\sin^2\alpha+\sigma_{yy}\cos^2\alpha-2\sigma_{xy}\sin\alpha\cos\alpha$ y $\sigma_{nt}=(\sigma_{yy}-\sigma_{xx})\sin\alpha\cos\alpha+\sigma_{xy}(\cos^2\alpha-\sin^2\alpha)$. 5. Devolver el perfil frente a la longitud de arco. 6. Unificar con el perfil de F1-T4 |
| **Entregable** | Función de perfil general y pruebas con campos analíticos |
| **Aceptación** | Coincide con la extracción actual en un tramo. En campo uniforme, la rotación coincide en tensión normal y signo del cortante en dos inclinaciones opuestas, y repetir una prueba de cortante con el visor inicialmente rotado da un perfil global idéntico. Un camino que sale por el contorno exterior devuelve su longitud interior y la bandera de salida; uno vacío o que cruza un agujero interior (extremos dentro y tramo por el hueco) da error sin interpolar en el vacío. Después de la lectura el visor queda exactamente como estaba |
| **Abaqus** | Sí, para la comparación |
| **Confirmación** | No si es función nueva |

### F2-T4. Familias de grietas y optimización del ángulo

| | |
|---|---|
| **Para qué** | Que el ángulo y el punto de inicio dejen de ser datos |
| **Pasos** | 1. `modCrackGeometry.py` con la interfaz común de las familias y dos de ellas: la recta desde un punto y la recta desde un contorno. 2. Gancho retrocompatible de `minimize_cc` (`family`/`stress_evaluator` + `param_types` en pruebas N2) y estrategia anidada `'nested'` con lo fijado en el apartado 9.3, clave de caché completa con todos los parámetros libres y tolerancias separadas `ANGLE_TOLERANCE` (propuesta 2°) y `POSITION_TOLERANCE` (en unidades de longitud del modelo, compatible con la resolución de aristas). 3. Mapa de $t_{SC}$ como filtro. 4. Nuevo ejemplo, la placa con taladro, con dos búsquedas separadas de dos parámetros cuya respuesta se conoce por simetría: ángulo y longitud con el inicio fijo en el ecuador, e inicio y longitud con la dirección fija. Buscar los tres a la vez no cabe en `'nested'`: queda como ampliación futura con `'bayesian_composite'` (F1-T9), conservando aquí estas dos búsquedas de dos parámetros con `'nested'` (`'crossing'` interior). 5. Ampliar `modVisualization`: tensión normal al tramo en lugar de `S22`, escala de la deformada como argumento y figura de la búsqueda con dos parámetros ([02](02-arquitectura-y-configuracion.md), «Visualización») |
| **Entregable** | Módulo, estrategia y ejemplo |
| **Aceptación** | Dos posiciones de inicio con igual dirección y longitud dan resultados distintos sin colisión de caché. En una función sintética N2 de dos parámetros con mínimo conocido fuera de los ejes, la búsqueda recupera el mínimo; en la placa con taladro, tras comprobar pares simétricos, el mínimo se contrasta además frente a un barrido 2D independiente (incluidos extremos y puntos fuera de los ejes) y cae en ángulo y posición dentro de `ANGLE_TOLERANCE` y `POSITION_TOLERANCE`. En placa completa se limita a medio contorno. Se anota cuántos ángulos se descartaron sin análisis |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F2-T5. Criterios tensionales intercambiables

| | |
|---|---|
| **Para qué** | Poder comparar variantes y abordar modo mixto |
| **Pasos** | 1. `modCriteria.py` con las variantes puntual, promediada y combinada (minimizando también en el interior de cada tramo en la combinada, separando cambios de signo de $\sigma_{nn}$). 2. Bandera `STRESS_CRITERION`. 3. Uso de `tauc`, comprobando antes de evaluar que es positiva cuando la variante la necesita: los ejemplos la dejan en cero y la variante combinada dividiría por ella. 4. Aviso y política explícita `reject_compressed=False` en `modCriteria` para caminos con tensión normal negativa cuando el modelo no tiene contacto (apartado 5). 5. Conectar `STRESS_CRITERION` con `StressProfile` para que `'crossing'` detecte la monotonicidad de la variante activa y conmute automáticamente a su modo no monótono determinista cuando proceda (reservando `'bayesian'` como respaldo si agota el presupuesto) |
| **Entregable** | Módulo y pruebas con perfiles sintéticos (N2 con `minimize_cc`) |
| **Aceptación** | La variante puntual reproduce los resultados actuales. En un perfil de ley de potencia con energía sintética se verifican por separado la razón tensional a longitud fija ($\lambda$) y las razones en el cruce optimizado ($\lambda^{2\lambda-1}$ y $\lambda^{-2}$). En el criterio combinado con cambio de signo de cortante, se localiza el mínimo interior del tramo; con tensión normal negativa sin contacto, `reject_compressed=False` avisa y devuelve el factor mientras `reject_compressed=True` lo rechaza. Con la variante promediada se prueban tanto un perfil creciente como un perfil que pasa de inadmisible a admisible tras un tramo inicial inadmisible: `'crossing'` conmuta a su modo no monótono determinista (o dispara el respaldo `'bayesian'` si agota el presupuesto) y encuentra el mínimo |
| **Abaqus** | No |
| **Confirmación** | No. El valor por defecto no cambia |

### F2-T6. Una grieta o dos

| | |
|---|---|
| **Para qué** | No imponer la simetría de la rotura |
| **Pasos** | 1. Modelo de placa completa. 2. Evaluar una grieta en un lado y dos simétricas, con la familia de par simétrico. 3. Comprobar cómo admite Abaqus dos grietas XFEM: probar con una sola característica y con conjuntos de elementos disjuntos dentro de la **misma** instancia (y dos características si hay varias instancias). Si ambos enfoques fallan para dos grietas simultáneas en un mismo modelo: bajo tracción simétrica se comparan la media placa (par simétrico) frente a la placa completa (una grieta) con la misma carga física y normalización, declarando no verificada la equivalencia en placa completa; sin simetría se usa malla conforme para dos grietas o se deja no resuelto (nunca sumar energías aisladas). 4. Registrar la topología en el resultado, con `CRACKS_PER_MODEL` |
| **Entregable** | Ejemplo y nota comparativa |
| **Aceptación** | Si el modelo completo admite dos grietas, reproduce el resultado de la media placa y se informa de cuál de las dos topologías da menor carga (para el taladro a tracción se espera el par simétrico por pocos puntos porcentuales; malla y optimización deben resolver esa diferencia, o se da como no concluyente). Si falla el par en placa completa bajo tracción simétrica, la comparación media placa frente a placa completa se hace a igual carga física y explicita que la equivalencia de las dos grietas en placa completa queda sin verificar |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F2-T7. Casos de validación (F2-T7-M y F2-T7-O)

| | |
|---|---|
| **Para qué** | Demostrar la generalización con referencias externas |
| **Pasos** | Dividida en **F2-T7-M** (casos 1 a 4 del apartado 11, hito H4) y **F2-T7-O** (casos 5 a 10, hito H5). Crear y archivar los archivos `.inp` de prueba (con su geometría, malla, cargas y condiciones de contorno) para cada caso nuevo del catálogo —incluidas las tres mallas de la entalla en V y el modelo multipaso/presión de `F2-T1`— con el fin de confirmar que los cambios de la generalización funcionan correctamente. Declarar antes de ejecutar cada caso la magnitud comparada, su referencia, la tolerancia propuesta y el criterio de malla. En los **casos 2 y 3** ejecutar el estudio de convergencia de tres mallas e índice GCI de [07](07-validacion-y-pruebas.md#72-convergencia-de-malla) sobre $t_c$, comprobando que la incertidumbre de búsqueda es pequeña frente a la diferencia entre mallas antes de calcular el GCI |
| **Entregable** | Un ejemplo por caso con sus archivos `.inp` de prueba, su referencia, estudio de tres mallas (casos 2 y 3) y veredicto |
| **Aceptación** | Cada caso emite un veredicto explícito (`cumple`, `no cumple` o `no concluyente`); ninguna explicación convierte un fallo en aceptación |
| **Abaqus** | Sí |
| **Confirmación** | No |

### F2-T8 a F2-T11. Ampliaciones

| Tarea | Contenido | Condición para abordarla |
|---|---|---|
| F2-T8 Mixticidad en la energía | Reparto en modos con `CRKDISP` y ley de tenacidad opcional | Que `CRKDISP` se pueda pedir en este modelo, que la suma de modos reproduzca $RE$ dentro del 2 %, verificar base local y salto en modo I puro, modo II puro y modo mixto, y declarar el dominio de la ley de tenacidad |
| F2-T9 Carga no proporcional | Polinomio en $t$ y revisión de la expresión de Betti con deformaciones propias | Deformación propia $\varepsilon^{th}$ conocida e idéntica en ambas geometrías; reconstrucción por trabajo cruzado o $RE(0), RE(1), RE(2)$ más cuarta comprobación, contrastando el potencial total $\Pi_1-\Pi_2$ (no sólo `ALLSE`). Que haya un caso de interés para el TFM |
| F2-T10 Interfase 2D | Malla conforme con nodos duplicados y liberación de la zona candidata | Acuerdo con Israel sobre el método y tracciones/energía de interfase de referencia |
| F2-T11 Viabilidad 3D | Un caso de grieta plana en un sólido 3D y lista de obstáculos | Sólo como estudio, sin generalizar el código; entrega un caso 3D con una magnitud contrastada o un límite de viabilidad demostrado |

### F2-T13. Menú / selector interactivo de modelo `.inp` (paso final tras la generalización)

| | |
|---|---|
| **Para qué** | Permitir seleccionar cualquier archivo `.inp` (con su geometría, malla, cargas y condiciones de contorno definidas) desde un desplegable en Abaqus/CAE sin editar código, ejecutando el **Ejemplo 2 por defecto** si el usuario acepta la opción predeterminada |
| **Pasos** | 1. Detectar `session.attachedToGui`. 2. En modo GUI, abrir un diálogo/desplegable nativo de Abaqus/CAE (`getInputs` o `abaqusGui` `AFXComboBox` / `AFXFileDialog`, sin dependencias externas y compatible con Python 2.7 y 3.10) que liste los `.inp` disponibles y `"Ejemplo 2 (por defecto)"`, además de `nameStep`, `sigmac`, `Gc1` y los parámetros de la grieta candidata. 3. En modo `noGUI` (`attachedToGui == False`), omitir el menú y ejecutar directamente la configuración por defecto (Ejemplo 2) para no bloquear ejecuciones por lotes ni pruebas. 4. Verificar la selección del Ejemplo 2 por defecto y de al menos un `.inp` nuevo creado en Fase 2 |
| **Entregable** | Lanzador/selector interactivo en `samples/` (compatible con *File → Run Script* o plug-in de Abaqus/CAE) y pruebas N1/N3 |
| **Aceptación** | En GUI selecciona y ejecuta correctamente `"Ejemplo 2 (por defecto)"` y un `.inp` distinto; en `noGUI` omite el diálogo sin error; regresión N3 del Ejemplo 2 superada |
| **Abaqus** | Sí (GUI y `noGUI`) |
| **Confirmación** | No (vive en la capa de aplicación `samples/`) |

### F2-T12. Documentación

Wiki de fundamentos y módulos en ambos idiomas, guías de los ejemplos nuevos y del selector interactivo (`F2-T13`), hoja de ruta de la wiki, `AGENTS.md` y grafo, documentando por separado los alcances logrados de nivel Mínimo y de nivel Objetivo.

## 11. Catálogo de validación

Los valores numéricos proceden de las tablas citadas, según los dosieres [R5](anexos/investigacion/R5-generalizacion-concentradores.md) y [R6](anexos/investigacion/R6-generalizacion-interfaces-3d.md), y de la revisión del 8 de diciembre ([Anexo C](anexos/C-revisiones-8-diciembre.md)). Los del caso 6 se han leído en la tesis. Los demás hay que cotejarlos con la fuente al preparar cada caso.

| # | Caso | Referencia y datos | Qué valida | Nivel |
|---|---|---|---|---|
| 1 | Placa con taladro, tensiones | Kirsch: $3\sigma_\infty$ en el borde y $\tfrac{39}{32}\sigma_\infty$ a un radio del borde (placa infinita: placa ancha con tracción uniforme). En la placa del ejemplo (semiancho $10R$, placa completa $20R$, $d/W=0.1$), la fórmula de Heywood da $K_{tg}=3.03$ referido a la tensión bruta (ecuaciones 4.9–4.10 de [Pilkey, 1997](10-referencias.md#pilkey1997), leídas por un asistente; el ajuste cúbico de Howland en [Pilkey y Pilkey, 2008](10-referencias.md#pilkey2008) queda por cotejar) | Extracción de tensiones | Mínimo |
| 2 | Placa con taladro, criterio completo | [Anexo A](anexos/A-benchmark-semianalitico.md) | Energía y cruce | Mínimo |
| 3 | Entalla en V, modo I | Leyes de escala del apartado 3.2 en entalla de 90°, $\lambda=0.5445$: pendientes de las dos ramas ($+0.4555$ y $-0.0445$ en el rango resuelto $h\ll l\ll D$), $l_c$ independiente del tamaño comprobada al menos en dos tamaños geométricamente semejantes, y medida independiente de $G(l_c)=(1/B)\,dRE/dl$ (estabilizando incremento y malla) comparando $t_c^2 G(l_c)/G_c$ con $1.089$ ($2\lambda$), no el cociente medio $RE/(Bl_c)$. Si se recupera la tabla de la fuente, datos de PMMA de Dunn y coautores en [Leguillon (2002)](10-referencias.md#leguillon2002) (leído por un asistente): $E=2.3$ GPa, $\nu=0.36$, $G_c=394$ J/m², $\sigma_c=124$ MPa (en el texto HAL figura la errata `12 MPa`, pero sus tablas corresponden a `124 MPa`); contrastar $l_c$ absoluta sólo con coeficientes de normalización coherentes | Singularidad débil y ley de escala | Mínimo |
| 4 | Recuperación del ángulo y del inicio en el taladro | Simetría, contrastada además frente a un barrido 2D independiente y una prueba sintética fuera de los ejes. Dos búsquedas de dos parámetros (F2-T4) | Optimización con varios parámetros | Mínimo |
| 5 | Grieta interior con dos puntas en tensión uniforme | Nace en un sólido intacto: $RE=\pi\sigma^2a^2/E'$ por unidad de espesor para una grieta de longitud $2a$, y el cruce está en $a=\tfrac{2}{\pi}\,l_{ch}$ | Dos puntas y energía disipada de la grieta entera | Objetivo |
| 6 | Placas de PMMA con taladro | Tesis de [Leite (2021)](10-referencias.md#leite2021tesis), tablas 4.21, 4.22 y 6.17: placas de 40 mm de ancho, unos 205 mm entre mordazas, a 5 mm/min. Los tamaños son **diámetros**. $\varnothing 0.5$ mm: media de 5 probetas 20 134 N, 57.8 MPa nominales, espesor medio 8.72 mm. $\varnothing 4.25$ mm: distinguir la media filtrada de la Tabla 4.22 (**48.39 MPa**, 4 probetas, excluyendo el valor atípico de 36.55 MPa; 16 179 N, espesor 8.38 mm) de la referencia de ajuste inverso de la Tabla 6.17 (**46.0 MPa**, las 5 probetas, mínimo 36.55 MPa). Propiedades de ensayos normalizados: $E=2.82$ GPa (luego 3 GPa), $\nu=0.34$, $\sigma_c=63.4$ MPa, $G_{Ic}=496$ J/m²; Figura 6.107: modelo lineal elástico en **tensión plana** con el par ajustado 150 MPa / 300 J/m² | Reproducir la predicción lineal de la tesis y el efecto de tamaño declarando tabla y figura. No es una validación independiente: ver la nota | Objetivo |
| 7 | Taladro elíptico | $K_t=1+2a/b$ en el extremo del semieje $a$ con tracción perpendicular a $a$ y control de ancho finito; solución de [Weißgraeber y coautores (2016)](10-referencias.md#weissgraeberfelger2016) (valores numéricos por cotejar) | Otra geometría no singular | Objetivo |
| 8 | Entalla en V, modo mixto | [Yosibash y coautores (2006)](10-referencias.md#yosibash2006) (Tabla 6, fila 2, leída por un asistente): probeta de PMMA con doble entalla de 40° de abertura, cargada a 30°; 2150 N y 65° experimentales; 2118 N y 65° predichos (bisectriz a 90°: 25° de desviación), $l_0=0.0205$ mm. Dimensiones y utillaje en [Seweryn y Łukaszewicz (2002)](10-referencias.md#seweryn2002) (por cotejar) | Doble minimización | Objetivo |
| 9 | Una grieta o dos en el taladro | [Sapora y coautores (2018)](10-referencias.md#sapora2018) (leído por un asistente): a tracción gana el par simétrico (~3 % puntual, ~5.3 % en $R/l_{ch}\approx0.16$ promediado; SIFs de Tada, ensayos en deformación plana). [Rosendahl y coautores (2017)](10-referencias.md#rosendahl2017): con flexión en el plano fijar la razón de cargas combinada e incluir la familia de grieta en el borde exterior si la referencia inicia allí; umbrales por cotejar | Topología | Objetivo |
| 10 | Flexión en tres puntos sin entalla | [Cornetti y coautores (2006)](10-referencias.md#cornetti2006) valida el criterio **promediado** (hormigón de Karihaloo, $l/b=4$, $d=10$ cm). Comparar puntual frente a promediado es un estudio comparativo interno ([Carpinteri y coautores, 2008](10-referencias.md#carpinteri2008); [Doitrand y coautores, 2024](10-referencias.md#doitrand2024)) | Criterio promediado frente a puntual | Objetivo |
| 11 | Hueco romboidal a compresión | [Doitrand, Estevez y Leguillon (2019)](10-referencias.md#doitrand2019rhombus) (inicio en modo I en los vértices traccionados; el contacto eventual se valida aparte con una prueba de apertura/cierre) | Tracción local | Ampliación |
| 12 | Despegue fibra–matriz | [Mantič (2009)](10-referencias.md#mantic2009), exigiendo tracciones y energía de interfase de referencia | Interfase y modo mixto | Ampliación |
| 13 | Laminado cruzado | [García y coautores (2019)](10-referencias.md#garcia2019), declarando apilamiento, orientaciones, capa candidata, propiedades transversales y estado residual | Capas y tensiones residuales | Ampliación |

**El caso 6 no es una validación independiente.** La propia tesis dice que, con las propiedades de los ensayos normalizados, las predicciones del criterio acoplado lineal no ajustan bien las cargas de rotura, aunque sí reproducen el efecto del tamaño del taladro. Lo atribuye a la no linealidad del PMMA, a su sensibilidad a la velocidad y al volumen de material tensionado. Con un ajuste inverso sobre esos mismos ensayos (Figura 6.107 en tensión plana lineal elástica) obtiene $\sigma_c=150$ MPa y $G_c=300$ J/m², y con ese par la correlación es satisfactoria. Lo que se puede pedir a FFMcracking es que reproduzca las predicciones lineales de la tesis declarando qué tabla (4.22 o 6.17) y qué par de propiedades se usan ([Leite, Mantič y París, 2021](10-referencias.md#leite2021)).

**El caso 5 ya no es una grieta previa.** Comprobar el límite de Griffith de una grieta que ya existe necesita el estado de referencia con grieta, que llega con la Fase 3. Ese caso, y el de circona de [Ambikakumari y coautores (2023)](10-referencias.md#ambikakumari2023), están en F3-T5.

**Datos que faltan.** Del caso 3, la tabla de cargas de la fuente. De los casos 7 y 9, los valores numéricos por cotejar en los artículos completos. Del caso 8, las dimensiones completas de la probeta en [Seweryn y Łukaszewicz (2002)](10-referencias.md#seweryn2002); su longitud de iniciación exige elementos de milésimas de milímetro en el vértice. Del caso 10, las dimensiones completas de la viga.

## 12. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| Integrar la rama de Israel rompe los ejemplos | Regresión | Constructor compatible y pruebas de los valores de referencia |
| $l_c$ muy pequeña en entallas | Malla enorme o resultado dependiente de la malla | Refinar localmente; comprobar con la fórmula cerrada |
| Abaqus no admite dos grietas XFEM como se espera | F2-T6 se complica | Conjuntos disjuntos en la misma instancia; si falla bajo tracción simétrica, comparar media placa (par) frente a placa completa (una grieta) declarando no verificada la equivalencia en placa completa, o usar malla conforme sin simetría |
| Una grieta que arranca en un contorno curvo deja un ligamento sin cortar | La energía liberada baja mucho, sin aviso | Prueba mínima de F2-T2. Si ocurre, prolongar el corte una fracción de elemento hacia el hueco sin que esa extensión auxiliar sume a la superficie nueva pagada dentro del material |
| Un quiebro de la polilínea dentro de un elemento no se representa | La grieta calculada no es la dibujada | Prueba mínima de F2-T2 (mismo camino físico moviendo la malla). Si persiste, imponer y verificar restricción geométrica (tramos no menores que un elemento o quiebros sobre aristas) o declarar no soportado |
| `CRKDISP` no se puede pedir en este modelo | Sin apertura ni deslizamiento de la grieta | F2-T8 es una ampliación con esa condición de entrada |
| Una grieta en zona comprimida, o con los dos estados de carga enfrentados, se cierra | Sin contacto en el modelo, la energía calculada no es física | Alerta de `modCriteria` (la compresión intacta es aviso, no prueba de cierre); sin comprobar apertura no se da por válida la energía |
| La optimización con varios parámetros es cara | Muchos análisis | Filtro de $t_{SC}$, anidada con arranque en caliente, presupuesto explícito |
| La partición en modos no cuadra con $RE$ | F2-T8 no es fiable | Tratarla como ampliación con criterio de entrada |
| Demasiado alcance | La fase no termina | Los tres niveles permiten cerrar con el Mínimo |

## 13. Preguntas para Israel

1. ¿Qué geometrías le interesan más para el TFM? Propuesta: entalla en V y optimización del ángulo.
2. ¿Cómo prefiere integrar su rama `5-calculate-advancing-cracks`? ¿La retoma él, o se rehace sobre `main` conservando su diseño?
3. ¿Hay datos del grupo, además de los de PMMA con taladro, que quiera usar como validación?
4. ¿La grieta de interfase debe hacerse con XFEM o acepta una malla conforme con nodos duplicados?
5. ¿Interesa la variante promediada del criterio tensional, o sólo la puntual?
6. ¿Modelos con simetría por defecto, y modelo completo sólo para comparar una grieta con dos?

## 14. Referencias de esta fase

Revisiones: [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016) · [Doitrand y coautores (2024)](10-referencias.md#doitrand2024) · [Doitrand, Martin y Leguillon (2020)](10-referencias.md#doitrand2020)

Concentradores no singulares: [Li y Zhang (2006)](10-referencias.md#li2006) · [Sapora y coautores (2018)](10-referencias.md#sapora2018) · [Sapora y Cornetti (2018)](10-referencias.md#sapora2018stability) · [Rosendahl y coautores (2017)](10-referencias.md#rosendahl2017) · [Weißgraeber y coautores (2016)](10-referencias.md#weissgraeberfelger2016) · [Leguillon y coautores (2007)](10-referencias.md#leguillon2007) · [Carpinteri y coautores (2012)](10-referencias.md#carpinteri2012) · [Leite, Mantič y París (2021)](10-referencias.md#leite2021) · [Leite (2021)](10-referencias.md#leite2021tesis) · [Doitrand, Estevez y Leguillon (2019)](10-referencias.md#doitrand2019rhombus) · [Pilkey (1997)](10-referencias.md#pilkey1997) · [Pilkey y Pilkey (2008)](10-referencias.md#pilkey2008) · [Newman (1971)](10-referencias.md#newman1971) · [Bowie (1956)](10-referencias.md#bowie1956)

Entallas en V y modo mixto: [Leguillon (2002)](10-referencias.md#leguillon2002) · [Leguillon y Yosibash (2003)](10-referencias.md#leguillon2003) · [Carpinteri y coautores (2008)](10-referencias.md#carpinteri2008) · [Yosibash, Priel y Leguillon (2006)](10-referencias.md#yosibash2006) · [Seweryn y Łukaszewicz (2002)](10-referencias.md#seweryn2002) · [Priel, Yosibash y Leguillon (2008)](10-referencias.md#priel2008) · [Cornetti, Sapora y Carpinteri (2013)](10-referencias.md#cornetti2013) · [García y Leguillon (2012)](10-referencias.md#garcia2012)

Criterios: [Cornetti y coautores (2006)](10-referencias.md#cornetti2006) · [Weißgraeber y Becker (2013)](10-referencias.md#weissgraeberbecker2013) · [Hutchinson y Suo (1992)](10-referencias.md#hutchinson1992) · [Benzeggagh y Kenane (1996)](10-referencias.md#benzeggagh1996) · [Talmon l'Armée y coautores (2017)](10-referencias.md#talmon2017)

Interfases, compuestos y 3D: [Mantič (2009)](10-referencias.md#mantic2009) · [Mantič y García (2012)](10-referencias.md#mantic2012) · [García, Mantič y Graciani (2015)](10-referencias.md#garcia2015debonds) · [Cornetti, Mantič y Carpinteri (2012)](10-referencias.md#cornetti2012) · [Muñoz-Reja y coautores (2020)](10-referencias.md#munozreja2020) · [García y coautores (2014)](10-referencias.md#garcia2014crossply) · [García y coautores (2016)](10-referencias.md#garcia2016) · [García, Mantič y Blázquez (2018)](10-referencias.md#garcia2018residual) · [García y coautores (2019)](10-referencias.md#garcia2019) · [Doitrand y Leguillon (2018)](10-referencias.md#doitrand2018) · [Leguillon (2014)](10-referencias.md#leguillon2014)

Dosieres: [R5](anexos/investigacion/R5-generalizacion-concentradores.md) · [R6](anexos/investigacion/R6-generalizacion-interfaces-3d.md) · [R4](anexos/investigacion/R4-abaqus-capacidades.md)
