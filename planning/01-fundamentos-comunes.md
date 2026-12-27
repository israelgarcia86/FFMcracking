# 01. Fundamentos comunes

[← Índice del plan](README.md) · Anterior: [00 Contexto y alcance](00-contexto-y-alcance.md) · Siguiente: [02 Arquitectura y configuración →](02-arquitectura-y-configuracion.md)

¿Qué carga hace que aparezca una grieta y qué longitud tiene al nacer? El Criterio Acoplado responde a ambas preguntas comparando el sólido intacto con el mismo sólido tras abrir una grieta candidata de longitud finita. Los apartados 1 a 3 desarrollan esa idea. Los apartados 4 a 8 reúnen las relaciones físicas que se usan en las fases del plan.

## 1. Notación

| Símbolo | Significado |
|---|---|
| $t$ | Factor que multiplica las cargas y los desplazamientos prescritos de referencia. El estado de referencia tiene $t=1$. |
| $l$ | Longitud del salto candidato. Se usa $a$ para una longitud de grieta que varía de forma continua. |
| $\sigma_{nn}(x)$ | Tensión normal al camino candidato, a distancia $x$ del origen, en el sólido intacto a $t=1$. |
| $\sigma_c$ | Resistencia a tracción del material. |
| $G_c$ | Tenacidad de fractura en modo I, expresada como energía por unidad de área fracturada. |
| $RE$ | Energía liberada (*Released Energy*) al pasar del estado de referencia al estado con la grieta candidata. |
| $DE$ | Energía disipada (*Dissipated Energy*) al crear el tramo nuevo de grieta. |
| $t_{SC}(l),\,t_{EC}(l),\,t_{CC}(l)$ | Factores mínimos exigidos por el criterio tensional, el energético y ambos a la vez, para una longitud dada. |
| $l_c,\,t_c$ | Longitud del salto inicial y factor de carga de iniciación. |

Se estudia un sólido elástico lineal e isótropo, con pequeñas deformaciones, carga cuasiestática proporcional y caras de grieta libres de tracción. La formulación base es bidimensional y en modo I (apertura). Las energías $U$, $W_{\text{ext}}$, $\Pi$, $RE$ y $DE$ se expresan **por unidad de espesor**. El espesor real del modelo se denota por $B$. En [García y Mantič (2025)](10-referencias.md#garcia2025), el factor de carga se escribe $k$ y la longitud del salto, $\Delta l$.

## 2. Por qué hace falta la Mecánica de la Fractura Finita

### 2.1 Energía almacenada, trabajo exterior y energía liberada

Al deformar el sólido se almacena energía elástica $U$. Como en un muelle lineal, la fuerza crece desde cero hasta su valor final y de ahí sale el factor $\tfrac12$ al integrar. Para comparar los estados intacto y agrietado a una misma carga también hay que contar el trabajo potencial $W_{\text{ext}}$ de las fuerzas prescritas. En el caso de tracciones de contorno fijas en cada comparación, es su producto con los desplazamientos de sus puntos de aplicación, sin factor $\tfrac12$. Bajo control puro de desplazamientos, el contorno prescrito no se mueve durante el salto y $W_{\text{ext}}=0$ si no hay fuerzas aplicadas.

$$\Pi = U-W_{\text{ext}}, \qquad RE(l)=\Pi_1(1)-\Pi_2(l;1).$$

> **Términos:** $\Pi$ energía potencial total por unidad de espesor; $U$ energía elástica de deformación almacenada; $W_{\text{ext}}$ trabajo potencial de las fuerzas prescritas; $RE(l)$ energía potencial liberada por un salto de longitud $l$; $\Pi_1(1)$ potencial del sólido intacto a $t=1$; $\Pi_2(l;1)$ potencial del sólido agrietado a ese mismo nivel de carga.
>
> **Nota:** el salto libera energía cuando baja $\Pi$. Con fuerzas prescritas puede bajar aunque aumente $U$, porque también aumenta el trabajo de esas fuerzas.

### 2.2 El problema de la iniciación

Un **criterio tensional local** detecta cuándo la tensión en un punto alcanza la resistencia. En una esquina singular predice el inicio para una carga arbitrariamente pequeña. En un taladro circular de una placa infinita, la concentración elástica es la misma para cualquier radio, así que el criterio por sí solo tampoco reproduce el efecto de tamaño.

La **Mecánica de la Fractura Elástica Lineal** compara, para una grieta existente de longitud $a$, la tasa diferencial $G(a)=-d\Pi/da$ con $G_c$. La tasa mide cuánta energía se libera por área adicional si la punta avanza una distancia infinitesimal. Al intentar partir de $a=0$ en un concentrador suave, o singular pero más débil que una grieta, $G(a)$ tiende a cero. Esa comparación no permite predecir el nacimiento de la grieta a carga finita. [Griffith (1921)](10-referencias.md#griffith1921) · [Irwin (1957)](10-referencias.md#irwin1957)

La **Mecánica de la Fractura Finita** propone un salto inicial de longitud $l>0$. Para decidir si puede ocurrir, el Criterio Acoplado comprueba la tensión antes de abrir la grieta y la disminución de energía potencial al abrirla. [Leguillon (2002)](10-referencias.md#leguillon2002)

## 3. El Criterio Acoplado

Con carga proporcional, la elasticidad lineal hace que las tensiones y los desplazamientos se multipliquen por $t$. Como la energía es un producto de fuerza por desplazamiento, la energía liberada se multiplica por $t^2$. Así, los dos umbrales de carga se pueden calcular a partir de los estados evaluados a $t=1$.

### 3.1 Criterio tensional

Antes del salto, cada punto del futuro plano de grieta debe alcanzar la resistencia a tracción. Manda el punto menos traccionado del segmento.

$$t\,\sigma_{nn}(x)\ge \sigma_c\quad\text{para todo }x\in[0,l],\qquad
t_{SC}(l)=
\begin{cases}
\sigma_c/\min_{x\in[0,l]}\sigma_{nn}(x), & \min_{x\in[0,l]}\sigma_{nn}(x)>0,\\
+\infty, & \min_{x\in[0,l]}\sigma_{nn}(x)\le0.
\end{cases}$$

> **Términos:** $t$ factor de carga; $l$ longitud candidata; $x$ distancia a lo largo del camino; $\sigma_{nn}(x)$ tensión normal en el sólido intacto a $t=1$; $\sigma_c$ resistencia a tracción; $t_{SC}(l)$ factor mínimo tensional; $+\infty$ indica que no existe un factor positivo finito que cumpla el criterio.
>
> **Nota:** al alargar la grieta por un camino fijo se añaden puntos a la comprobación. La menor tensión del tramo no puede subir y $t_{SC}$ no puede bajar.

La variante que usa la tensión media y las extensiones a modo mixto corresponden a la [Fase 2](04-fase2-generalizacion.md). [Cornetti y coautores (2006)](10-referencias.md#cornetti2006)

### 3.2 Criterio energético

Crear una grieta de longitud $l$ disipa $DE(l)=G_c\,l$ por unidad de espesor. La disminución de energía potencial elástica durante el salto debe cubrir al menos ese coste:

$$-\Delta\Pi(t) \ge \Delta\Gamma = DE(l) = G_c\,l.$$

En elasticidad lineal, si la carga nominal de referencia se multiplica por un factor $t$, tanto las fuerzas ($F(t)=t\,F(1)$) como los desplazamientos ($u(t)=t\,u(1)$) escalan linealmente con $t$. Como la energía es un trabajo (producto de fuerza por desplazamiento, $\frac{1}{2}F\cdot u$), la energía liberada escala cuadráticamente con $t$:

$$-\Delta\Pi(t) = t^2\big(-\Delta\Pi(1)\big) = t^2\,RE(l).$$

Sustituyendo en el balance energético y despejando el factor mínimo positivo $t_{EC}(l)$ se obtiene:

$$t^2\,RE(l)\ge DE(l),\qquad
t_{EC}(l)=
\begin{cases}
\sqrt{DE(l)/RE(l)}, & RE(l)>0,\\
+\infty, & RE(l)\le0.
\end{cases}$$

> **Términos:** $t$ factor de carga; $l$ longitud candidata; $RE(l)$ energía liberada (*Released Energy*) a $t=1$; $DE(l)$ energía disipada (*Dissipated Energy*) al crear la grieta, ambas por unidad de espesor; $t_{EC}(l)$ factor mínimo energético; $+\infty$ indica que el balance no se alcanza a carga finita.
>
> **Nota:** con igualdad, toda la energía liberada se emplea en crear la grieta. Si se libera más energía, el balance admite un excedente.

En un concentrador suave, $RE(l)$ es proporcional a $l^2$ para saltos cortos y $DE(l)$ es proporcional a $l$. Por eso $t_{EC}$ crece sin límite al reducir $l$ hacia cero. También diverge en una entalla con $RE(l)\propto l^{2\lambda}$ si el exponente de singularidad satisface $\lambda>1/2$. Con una grieta previa, el límite puede ser el umbral finito de Griffith.

### 3.3 Cumplimiento simultáneo e iniciación

Para una longitud dada, la carga debe alcanzar los dos umbrales. Al aumentar la carga desde cero, la primera grieta admisible es la que requiere el menor factor acoplado dentro de la familia estudiada.

$$t_{CC}(l)=\max\{t_{SC}(l),t_{EC}(l)\},\qquad
t_c=\min_{l\in\mathcal L} t_{CC}(l),\qquad t_{CC}(l_c)=t_c.$$

> **Términos:** $l$ longitud candidata; $\mathcal L$ conjunto de longitudes candidatas; $t_{SC}(l)$ y $t_{EC}(l)$ umbrales de cada criterio; $t_{CC}(l)$ umbral para cumplir ambos; $t_c$ factor de inicio cuando existe un mínimo finito alcanzado; $l_c$ longitud que alcanza ese mínimo.
>
> **Nota:** primero se toma el **máximo** entre los dos umbrales para cada longitud. Después se busca el **mínimo de $t_{CC}(l)$ respecto a $l$**. Si varias longitudes empatan, el criterio fija $t_c$ pero admite más de un $l_c$.
>
> Para distinguir la notación:
> - $t_{CC}(l)$ es el factor de carga necesario para una longitud candidata concreta $l$; cambia al cambiar la longitud.
> - $l_c$ es la longitud candidata donde se alcanza el menor factor.
> - $t_c$ es ese menor factor, un único valor.

La misma regla se aplica si también varían el punto de inicio o la dirección. El [apartado 6](#6-dónde-se-alcanza-el-mínimo-de-la-carga-acoplada) describe cuándo el mínimo está en un cruce. Los métodos para encontrarlo se desarrollan en la [Fase 1](03-fase1-optimizacion.md).

## 4. La energía liberada y la reciprocidad de Betti

**Balance para una geometría 2D general.** Sea $\Omega$ el dominio plano del sólido, $\Gamma$ su contorno exterior, incluidos los bordes de los agujeros, y $\Gamma_{\text{nueva}}$ el conjunto de tramos de grieta que se añaden dentro del material. El estado $(1)$ es el de referencia y puede tener grietas previas. El estado $(2)$ incluye también $\Gamma_{\text{nueva}}$. La energía total liberada es $RE_{\text{total}}=\Pi_{1,\text{total}}-\Pi_{2,\text{total}}$. La forma del dominio y la trayectoria de la grieta entran a través de los campos de los dos estados y de los dominios de integración. El mismo balance sirve para una grieta de borde, una grieta interior o un avance en varias puntas.

La expresión siguiente supone elasticidad lineal, pequeñas deformaciones y caras de grieta libres de tracción. Las cargas prescritas son independientes de la deformación y se mantienen, al igual que los desplazamientos prescritos, al pasar del estado $(1)$ al $(2)$.

$$
\begin{aligned}
RE_{\text{total}}(\Gamma_{\text{nueva}},t)={}&
\frac12\int_\Gamma B\,
\left(\mathbf T^{(1)}\cdot\mathbf u^{(2)}-\mathbf T^{(2)}\cdot\mathbf u^{(1)}\right)\,ds\\
&+\frac12\int_\Omega B\,\mathbf b\cdot
\left(\mathbf u^{(2)}-\mathbf u^{(1)}\right)\,dA\\
&-\frac12\int_\Omega B\,
\left(\boldsymbol\sigma^{(1)}-\boldsymbol\sigma^{(2)}\right):\boldsymbol\varepsilon^0\,dA .
\end{aligned}
$$

$RE_{\text{total}}$ es la energía total liberada (*Released Energy*). Todos los campos de los estados $(1)$ y $(2)$ se evalúan al mismo factor de carga $t$. El espesor local es $B$, $ds$ es un elemento de longitud sobre el contorno y $dA$ es un elemento de área en el plano. Así, $B\,ds$ representa un área lateral y $B\,dA$ un volumen del modelo.

**Qué aporta cada término**

1. **Trabajo de las fuerzas en el contorno $\Gamma$.** $\mathbf T^{(k)}$ es la tracción exterior (fuerza por unidad de superficie lateral) en el estado $k$. Incluye las reacciones en las componentes con desplazamiento impuesto. $\mathbf u^{(k)}$ es el desplazamiento. Cada producto combina la tracción de un estado con el desplazamiento del otro en el mismo punto. En la placa con taladro, el desplazamiento vertical $u_y$ del borde cargado es el mismo antes y después del salto. Su contribución dentro del paréntesis queda como $u_y(T_y^{(1)}-T_y^{(2)})$. En una componente con tracción impuesta, la tracción es común y se multiplica por la diferencia de desplazamientos. Si hay fuerzas puntuales totales $\mathbf F_j$, se añade el trabajo discreto $\tfrac12\sum_j(\mathbf F_j^{(1)}\cdot\mathbf u_j^{(2)}-\mathbf F_j^{(2)}\cdot\mathbf u_j^{(1)})$.
2. **Trabajo de las fuerzas dentro del sólido $\Omega$.** $\mathbf b$ es la fuerza por unidad de volumen, como la debida al peso propio. Es la misma en ambos estados y se multiplica por el cambio de desplazamiento $\mathbf u^{(2)}-\mathbf u^{(1)}$. Este término se anula cuando $\mathbf b=\mathbf 0$.
3. **Aporte de las deformaciones propias.** $\boldsymbol\sigma^{(1)}-\boldsymbol\sigma^{(2)}$ es el cambio de tensión escrito en el orden referencia menos estado con la grieta añadida. $\boldsymbol\varepsilon^0$ es una deformación propia conocida e idéntica en los dos estados, como la dilatación que tendría el material por temperatura si pudiera deformarse libremente. El término combina la diferencia de tensiones con esa deformación en cada punto del sólido. Se anula cuando $\boldsymbol\varepsilon^0=\mathbf 0$.

**Qué significan $\cdot$ y $:$**

El punto $\cdot$ es el producto escalar de dos vectores. En el plano, $\mathbf T\cdot\mathbf u=T_xu_x+T_yu_y$. Los dos puntos $:$ indican la doble contracción de dos tensores. Se multiplican sus componentes correspondientes y se suman sobre los dos índices. Si $\Delta\boldsymbol\sigma=\boldsymbol\sigma^{(1)}-\boldsymbol\sigma^{(2)}$, la contribución en el plano es

$$
\Delta\boldsymbol\sigma:\boldsymbol\varepsilon^0\big|_{\text{componentes en el plano}}
=\Delta\sigma_{xx}\varepsilon^0_{xx}
+\Delta\sigma_{yy}\varepsilon^0_{yy}
+2\Delta\sigma_{xy}\varepsilon^0_{xy}.
$$

El factor $2$ del cortante suma las entradas $xy$ e $yx$, que son iguales por simetría. Se usa la componente tensorial $\varepsilon^0_{xy}$. En deformación plana también se incluye $\Delta\sigma_{zz}\varepsilon^0_{zz}$ cuando existe una deformación propia fuera del plano.

El factor $\tfrac12$ de las tres integrales sale de la energía elástica lineal, que es cuadrática en la deformación elástica $\boldsymbol\varepsilon-\boldsymbol\varepsilon^0$. Al escribir $\Pi=U-W_{\text{ext}}$ y aplicar el equilibrio en ambos estados se obtiene el balance en términos de fuerzas y desplazamientos. [Reddy, *An Introduction to Continuum Mechanics*, capítulo 7, principio de energía potencial total](https://courses.washington.edu/mengr503/Chapter_7.pdf#page=52).

En el criterio energético se compara este valor con $DE_{\text{total}}=\int_{\Gamma_{\text{nueva}}}G_c(s)B(s)\,ds$. La integral recorre la longitud de arco de todos los tramos nuevos dentro del sólido y cuenta cada tramo una vez.

**Reducción a la suma nodal.** Con $\mathbf b=\mathbf 0$ y $\boldsymbol\varepsilon^0=\mathbf 0$ sólo queda el trabajo de contorno. Al discretizarlo, se cruzan los desplazamientos con las fuerzas nodales totales de los dos estados. Si $B$ es constante, se puede dividir por $B$ para obtener la expresión por unidad de espesor que se usa en los apartados anteriores.

$$RE(l)=\frac{1}{2B}\sum_i
\left(\mathbf u_i^{(2)}\cdot\mathbf F_i^{(1)}-\mathbf u_i^{(1)}\cdot\mathbf F_i^{(2)}\right).$$

> **Términos:** $RE(l)$ energía liberada por unidad de espesor al añadir una longitud $l$; $B$ espesor constante; $i$ nodo de contorno; $\mathbf u_i$ desplazamiento nodal; $\mathbf F_i$ fuerza exterior nodal, incluida la reacción de la ligadura; $(1)$ estado de referencia y $(2)$ estado con la grieta candidata, ambos a $t=1$.
>
> **Nota:** la suma da el trabajo total del modelo antes de dividir por $B$. Si se trabaja con energías totales, también se usa $DE_{\text{total}}=G_c\,l\,B$ y el cociente energético permanece igual.

**Expresión en el código actual.** La función [evaluate_RE](../src/FFMcracking.py#L288-L291) desarrolla el producto escalar en las componentes $x$ e $y$ de cada nodo. La variable que devuelve, llamada `RE` en Python, es el trabajo total del modelo.

$$RE_{\text{total}}(l)=\frac12\sum_{i\in\mathcal N_{\text{CC}}}
\left(
u_{x,i}^{(2)}F_{x,i}^{(1)}+u_{y,i}^{(2)}F_{y,i}^{(1)}
-u_{x,i}^{(1)}F_{x,i}^{(2)}-u_{y,i}^{(1)}F_{y,i}^{(2)}
\right).$$

$\mathcal N_{\text{CC}}$ reúne los nodos con cargas o condiciones de contorno. Cada producto usa la fuerza de un estado y el desplazamiento del mismo nodo en el otro. El extractor lee los desplazamientos de `U`, toma las reacciones de `RF` en los nodos con desplazamiento impuesto y resta las contribuciones de `NFORC1` y `NFORC2` en los nodos que identifica como cargados.

**Generalización a modelos 2D con carga proporcional.** Se conserva la suma de cuatro productos. La [Fase 0, apartado 5.4](02b-fase0-correcciones.md#54-diseño) propone emparejar los nodos físicos por instancia y etiqueta y revisar cómo se obtienen las fuerzas exteriores. En [Fase 2, apartado 6.1](04-fase2-generalizacion.md#61-espesor-simetría-y-signo), el espesor entra en $DE_{\text{total}}=\int_{\Gamma_{\text{nueva}}}G_c(s)B(s)\,ds$ para que el coste de crear la grieta y el trabajo nodal se expresen ambos como energías totales.

Si más adelante se admiten momentos o giros impuestos en puntos de referencia, su aporte al trabajo total sería $\tfrac12\sum_j(\theta_j^{(2)}M_j^{(1)}-\theta_j^{(1)}M_j^{(2)})$, donde $\theta_j$ es el giro y $M_j$ el momento exterior del punto $j$. El soporte de esos puntos queda pendiente de comprobar según la Fase 0.

**Ampliación con deformaciones propias, como la térmica.** Para una deformación propia conocida $\boldsymbol\varepsilon^{th}$ e idéntica en ambos estados, la propuesta F2-T9 añade un término de volumen al trabajo de contorno. La [Fase 2, apartado 6.3](04-fase2-generalizacion.md#63-carga-no-proporcional) expresa el balance por unidad de espesor.

$$RE(l,t)=
\frac12\int_\Gamma
\left(\mathbf T^{(1)}\cdot\mathbf u^{(2)}-\mathbf T^{(2)}\cdot\mathbf u^{(1)}\right)d\Gamma
-\frac12\int_\Omega
\left(\boldsymbol\sigma^{(1)}-\boldsymbol\sigma^{(2)}\right):\boldsymbol\varepsilon^{th}\,d\Omega.$$

$\mathbf T$ es la tracción exterior, $\Gamma$ es el contorno exterior y $\Omega$ es el dominio del sólido. Los campos se evalúan al mismo factor de carga $t$ en ambos estados. El primer término es la forma continua del trabajo nodal. El segundo combina la diferencia de tensiones con la deformación propia dentro del sólido y se anula si $\boldsymbol\varepsilon^{th}=0$. El alcance de F2-T1 y F2-T9 presupone la ausencia de fuerzas de volumen, como las debidas al peso propio.

Con desplazamientos impuestos y sin fuerzas aplicadas, $RE=U_1-U_2$: la grieta reduce las reacciones y la energía almacenada. Con fuerzas prescritas y apoyos fijos, $RE=U_2-U_1$: aumenta $U$, pero el trabajo potencial de las fuerzas aumenta el doble. Otra expresión equivalente integra sobre la grieta la mitad del producto entre las tracciones antes del salto y el salto de desplazamientos entre caras después de abrirla.

## 5. Tasa incremental y tasa diferencial

$G_{inc}(l)=RE(l)/l$ es la energía liberada por unidad de área a lo largo del salto finito. $G(l)=dRE/dl$ da la tasa de liberación de energía para un avance infinitesimal de la punta desde $l$. Estas expresiones usan $RE$ por unidad de espesor, una sola punta y un camino fijo, a carga de referencia.

La Fase 1 desarrolla la relación entre ambas tasas y cómo determina la pendiente del umbral energético. [Fase 1, §5.1](03-fase1-optimizacion.md#51-qué-ofrece-la-física).

## 6. Dónde se alcanza el mínimo de la carga acoplada

El mínimo de $t_{CC}(l)$ puede estar en un cruce de $t_{SC}$ y $t_{EC}$, en un mínimo de la rama que domina o en un extremo del intervalo admisible. La Fase 1 compara estos casos y explica cuándo basta con localizar el cruce. [Fase 1, §3](03-fase1-optimizacion.md#3-la-estructura-que-se-puede-explotar).

## 7. De la iniciación al crecimiento

Al inicio, el criterio energético compara la energía del salto finito con su coste. Tras el salto, la posibilidad de avanzar por la misma trayectoria se estudia comparando la tasa diferencial $t_c^2G(l_c)$ con $G_c$. La Fase 3 desarrolla el diagnóstico de estabilidad y muestra cómo puede cambiar si varias longitudes empatan en $t_c$. [Fase 3, §4.1](05-fase3-crecimiento-de-grieta.md#41-qué-pasa-justo-después-del-salto).

## 8. Longitud característica y número de fragilidad

La longitud característica $l_{ch}$ es una **escala de longitud del material**. Combina el módulo elástico efectivo $E'$, la tenacidad de fractura $G_c$ y la resistencia a tracción $\sigma_c$. El número de fragilidad $\gamma$ expresa cómo se compara esa escala con una dimensión geométrica $L$, como el radio de un taladro.

$$l_{ch}=\frac{E'G_c}{\sigma_c^2},\qquad \gamma=\sqrt{\frac{l_{ch}}{L}}.$$

**Sentido físico de $\gamma$.** Pensemos en dos placas anchas del mismo material con taladros circulares de distinto radio, sometidas a la misma tensión lejos del taladro. La tensión máxima en el borde puede ser prácticamente la misma. Lo que cambia es la distancia sobre la que se mantiene alta.

- **$\gamma$ pequeño ($L\gg l_{ch}$).** El taladro es grande respecto a la escala del material. La tensión disminuye lentamente con la distancia al borde, de modo que sigue siendo alta a lo largo del tramo donde puede nacer la grieta. En este régimen, la carga de iniciación se acerca a la predicha por la tensión máxima en el borde.
- **$\gamma$ grande ($L\ll l_{ch}$).** El taladro es pequeño respecto a la escala del material. La tensión cae rápidamente al alejarse del borde. A la carga que predice el criterio de tensión local, el pico está tan localizado que el salto finito libera poca energía para cubrir el coste de crear grieta. Hace falta una carga mayor para cumplir ambas condiciones.

Así, un mismo pico de tensión puede dar cargas de iniciación distintas. $\gamma$ indica si la región de tensión elevada es amplia o estrecha respecto a la escala del material. Cuando $\gamma=1$, ambas escalas coinciden. [Fase 2, §3.1](04-fase2-generalizacion.md#31-concentradores-no-singulares).

**De dónde sale.** El cociente $\sigma_c^2/E'$ tiene unidades de energía por volumen y marca la escala de energía elástica cuando la tensión alcanza la resistencia. Al dividir $G_c$, que es energía por área de grieta, por esa escala, se obtiene una longitud. $l_{ch}$ expresa así la distancia característica a la que se comparan la energía elástica disponible y el coste de crear grieta. El valor concreto de la longitud del salto $l_c$ depende además de la geometría y de la carga.

Por ejemplo, en una placa ideal con tensión uniforme, el criterio tensional se alcanza cuando la tensión es $\sigma_c$. Para una grieta interior de longitud $2a$, la energía liberada (*Released Energy*) es $RE=\pi\sigma_c^2a^2/E'$ por unidad de espesor y la energía disipada (*Dissipated Energy*) es $DE=2aG_c$. Al igualarlas, se obtiene $a=(2/\pi)l_{ch}$. El coeficiente $2/\pi$ corresponde a esa geometría. [Fase 2, caso de validación 5](04-fase2-generalizacion.md#11-catálogo-de-validación).

**Papel en el criterio acoplado.** En el cálculo de FFMcracking, $l_{ch}$ y $\gamma$ son referencias e indicadores de escala. El código calcula $t_{SC}$ con la resistencia y el perfil de tensiones, y $t_{EC}$ con la energía liberada y la disipada. La rigidez del material ya interviene en la simulación elástica. El máximo de los dos factores da $t_{CC}(l)$ y su mínimo sobre las candidatas da la carga crítica $t_c$ y la longitud del salto $l_c$. Las fórmulas analíticas de casos concretos, como la placa ideal anterior, pueden expresar su resultado directamente en función de $l_{ch}$. [Cálculo de los factores](../src/FFMcracking.py#L488-L501).

**Para qué se usa en el plan**

- **Iniciación, Fase 2.** Usamos $\gamma$ para interpretar el efecto del tamaño en la iniciación. En la placa de referencia, $l_{ch}\approx 5.71\,\mathrm{mm}$ y el radio es $1\,\mathrm{mm}$, lo que da $\gamma\approx 2.39$. [Fase 2, §3.1](04-fase2-generalizacion.md#31-concentradores-no-singulares).
- **Crecimiento, Fase 3.** Cerca de una punta existente en modo I, $l_{ch}/(2\pi)$ da una escala con la que comparar el incremento mínimo ensayado. Sirve para comprobar si la malla permite estudiar incrementos lo bastante cortos como para aproximar el límite de Griffith. [Fase 3, §4.2](05-fase3-crecimiento-de-grieta.md#42-el-criterio-acoplado-sobre-una-grieta-existente).
- **Trayectoria con *phase field*, Fase 4.** $l_{ch}$ se usa como referencia para calibrar la longitud interna $\ell$ de AT1 y AT2 frente a la resistencia a tracción del caso uniaxial de referencia. [Fase 4, §4.6](06-fase4-phase-field.md#46-la-longitud-ell-fija-la-resistencia).

## 9. Dónde continuar

| Tema | Documento |
|---|---|
| Flujo del código, Abaqus, XFEM y configuración | [Arquitectura y configuración](02-arquitectura-y-configuracion.md) · [Módulo central en la wiki](../wiki/es/03-modulos/01-modulo-ffmcracking.md) · [XFEM y energía](../wiki/es/03-modulos/03-metodo-xfem-y-energia.md) |
| Optimizador actual y métodos de búsqueda | [Fase 1](03-fase1-optimizacion.md) |
| Tensión media, modo mixto, interfaces y cargas generales | [Fase 2](04-fase2-generalizacion.md) |
| Propagación y estabilidad tras el salto | [Fase 3](05-fase3-crecimiento-de-grieta.md) |
| Comparación con el modelo semianalítico y resultados de referencia | [Anexo A](anexos/A-benchmark-semianalitico.md) · [Validación](07-validacion-y-pruebas.md) |
| Formulación y revisión del Criterio Acoplado | [Leguillon (2002)](10-referencias.md#leguillon2002) · [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016) · [Doitrand y coautores (2024)](10-referencias.md#doitrand2024) |
