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

Crear una grieta de longitud $l$ disipa $DE(l)=G_c\,l$ por unidad de espesor. La disminución de energía potencial durante el salto debe cubrir al menos ese coste.

$$t^2\,RE(l)\ge DE(l),\qquad
t_{EC}(l)=
\begin{cases}
\sqrt{DE(l)/RE(l)}, & RE(l)>0,\\
+\infty, & RE(l)\le0.
\end{cases}$$

> **Términos:** $t$ factor de carga; $l$ longitud candidata; $RE(l)$ energía liberada a $t=1$; $DE(l)$ energía disipada en crear la grieta, ambas por unidad de espesor; $t_{EC}(l)$ factor mínimo energético; $+\infty$ indica que el balance no se alcanza a carga finita.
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

La misma regla se aplica si también varían el punto de inicio o la dirección. El [apartado 6](#6-dónde-se-alcanza-el-mínimo-de-la-carga-acoplada) describe cuándo el mínimo está en un cruce. Los métodos para encontrarlo se desarrollan en la [Fase 1](03-fase1-optimizacion.md).

## 4. La energía liberada y la reciprocidad de Betti

El apartado 2 define $RE$ mediante una diferencia de potencial. En elasticidad lineal, sin fuerzas de volumen y con las mismas condiciones de contorno prescritas en los dos estados, el trabajo recíproco permite calcular esa diferencia mediante fuerzas y desplazamientos del contorno.

$$RE(l)=\frac{1}{2B}\sum_i
\left(\mathbf u_i^{(2)}\cdot\mathbf F_i^{(1)}-\mathbf u_i^{(1)}\cdot\mathbf F_i^{(2)}\right).$$

> **Términos:** $RE(l)$ energía liberada por unidad de espesor para la grieta de longitud $l$; $B$ espesor; $i$ nodo de contorno; $\mathbf u_i$ desplazamiento nodal; $\mathbf F_i$ fuerza exterior nodal, incluida la reacción de la ligadura; $(1)$ estado intacto y $(2)$ estado agrietado, ambos a $t=1$.
>
> **Nota:** la suma da el trabajo total del modelo antes de dividir por $B$. Si se trabaja con energías totales, también se usa $DE_{\text{total}}=G_c\,l\,B$ y el cociente energético permanece igual.

Con desplazamientos impuestos y sin fuerzas aplicadas, $RE=U_1-U_2$: la grieta reduce las reacciones y la energía almacenada. Con fuerzas prescritas y apoyos fijos, $RE=U_2-U_1$: aumenta $U$, pero el trabajo potencial de las fuerzas aumenta el doble. Otra expresión equivalente integra sobre la grieta la mitad del producto entre las tracciones antes del salto y el salto de desplazamientos entre caras después de abrirla. La [Fase 0](02b-fase0-correcciones.md) trata la evaluación nodal y la [Fase 2](04-fase2-generalizacion.md) extiende el balance a cargas de volumen y deformaciones impuestas.

## 5. Tasa incremental y tasa diferencial

$G_{inc}(l)$ mide la energía liberada por unidad de área al **completar el salto finito**. $G(l)$ mide la energía por unidad de área para **prolongar la punta** desde la longitud $l$. Para una sola punta que avanza por un camino fijo, a carga de referencia y donde las funciones son derivables:

$$G(l)=\frac{dRE}{dl},\qquad
G_{inc}(l)=\frac{RE(l)}{l}=\frac{1}{l}\int_0^l G(a)\,da,\qquad
\frac{d\ln t_{EC}}{dl}=\frac{1}{2l}\left(1-\frac{G(l)}{G_{inc}(l)}\right).$$

> **Términos:** $l$ longitud de grieta; $a$ longitud variable dentro de la integral; $RE(l)$ energía liberada por unidad de espesor; $G(l)$ tasa diferencial en la punta; $G_{inc}(l)$ tasa incremental; $t_{EC}(l)$ umbral energético; $d\ln t_{EC}/dl=t'_{EC}/t_{EC}$ pendiente relativa del umbral.
>
> **Nota:** la tasa incremental es la media de la diferencial a lo largo del salto. A partir de $t_{EC}^2=G_c/G_{inc}$, la regla del cociente aplicada a $RE/l$ da la última relación, válida si $G_{inc}>0$. El umbral energético baja cuando $G(l)>G_{inc}(l)$.

## 6. Dónde se alcanza el mínimo de la carga acoplada

Se busca el mínimo de $t_{CC}(l)$ respecto a la longitud. El cruce de $t_{SC}$ y $t_{EC}$ es una posibilidad.

| Caso | Dónde puede estar el menor $t_{CC}$ |
|---|---|
| **A. Cruce** | Si $t_{EC}$ decrece desde el inicio del intervalo hasta el cruce y $t_{SC}$ no decrece en el intervalo, el cruce es un mínimo global allí. Si la rama tensional es plana puede haber empate. |
| **B. Mínimo de la rama energética** | Si un mínimo local de $t_{EC}$ queda por encima de $t_{SC}$, también es un mínimo local de $t_{CC}$. Si es interior y derivable, $G(l)=G_{inc}(l)$. |
| **C. Varios candidatos** | Si hay varios mínimos locales, se comparan los valores de $t_{CC}$, incluidos los extremos del intervalo admisible. |

![Escenarios del mínimo de la carga acoplada](figuras/escenarios-minimo.png)

En el caso A con pendientes de signo opuesto, la rama energética baja hasta el cruce y la tensional sube a partir de él. El máximo de las dos tiene un mínimo con un quiebro. La [Fase 1](03-fase1-optimizacion.md) desarrolla la búsqueda y las condiciones para usar el cruce.

## 7. De la iniciación al crecimiento

Una vez formado el salto, la tasa diferencial a la carga de iniciación es $t_c^2\,G(l_c)$. Si supera $G_c$, hay energía disponible para que la punta avance en esa dirección. El diagnóstico de equilibrio, estabilidad y parada pertenece a la [Fase 3](05-fase3-crecimiento-de-grieta.md#41-qué-pasa-justo-después-del-salto).

Si el criterio energético se cumple con igualdad en $l_c$, se tiene $t_c^2\,G_{inc}(l_c)=G_c$. El apartado 5 da entonces, para una rama energética derivable:

$$\frac{t_c^2\,G(l_c)}{G_c}=\frac{G(l_c)}{G_{inc}(l_c)}
=1-2l_c\,\frac{t'_{EC}(l_c)}{t_{EC}(l_c)}.$$

> **Términos:** $t_c$ factor de inicio; $l_c$ longitud inicial; $G(l_c)$ y $G_{inc}(l_c)$ tasas diferencial e incremental a $t=1$; $G_c$ tenacidad; $t_{EC}(l_c)$ umbral energético y $t'_{EC}(l_c)$ su pendiente.
>
> **Nota:** si el criterio energético se cumple con igualdad y su rama tiene pendiente negativa, la tasa disponible en la punta supera la tenacidad justo tras el salto. En un mínimo interior y suave de la rama energética, la pendiente es cero y la punta queda crítica.

Con el criterio puntual, si $l_c$ es la primera longitud admisible de una familia continua, las longitudes inmediatamente menores ya cumplen la condición tensional a $t_c$. Fallan por energía, así que el balance energético alcanza cero en $l_c$ con pendiente no negativa. Si la grieta puede prolongarse por la misma trayectoria y la energía es derivable, esto implica $t_c^2G(l_c)\ge G_c$.

Elegir otra longitud de una meseta puede dar un resultado distinto. Por ejemplo, con $G_c=1$, $t_{SC}=1$ y $RE(l)=4l^2/(1+l^2)$, las longitudes entre aproximadamente $0.27$ y $3.73$ son admisibles con $t_c=1$. Para $l=2$, se libera $RE=3.2$ frente a un coste $DE=2$, pero la prolongación tiene $G(2)=0.64$, inferior a $G_c$.

## 8. Longitud característica y número de fragilidad

La resistencia, la tenacidad y la rigidez definen una escala de longitud del material. Compararla con el tamaño del concentrador permite interpretar el efecto de tamaño.

$$l_{ch}=\frac{E'G_c}{\sigma_c^2},\qquad \gamma=\sqrt{\frac{l_{ch}}{L}}.$$

> **Términos:** $l_{ch}$ longitud característica del material; $E'$ módulo efectivo ($E$ en tensión plana, $E/(1-\nu^2)$ en deformación plana); $E$ módulo de Young; $\nu$ coeficiente de Poisson; $G_c$ tenacidad; $\sigma_c$ resistencia a tracción; $L$ dimensión geométrica característica; $\gamma$ número adimensional de fragilidad.
>
> **Nota:** para un mismo material, reducir $L$ aumenta $\gamma$. En familias comparables de concentradores suaves, un concentrador grande frente a $l_{ch}$ tiende al límite tensional local, mientras que para un concentrador pequeño el coste energético del salto tiene más peso.

Para la placa con taladro del repositorio, $l_{ch}\approx 5.71\,\text{mm}$ y, tomando su radio $L=1\,\text{mm}$, $\gamma\approx 2.39$. El [Anexo A](anexos/A-benchmark-semianalitico.md) desarrolla ese ejemplo. [García (2014), §3.5](10-referencias.md#garcia2014tesis)

## 9. Dónde continuar

| Tema | Documento |
|---|---|
| Flujo del código, Abaqus, XFEM y configuración | [Arquitectura y configuración](02-arquitectura-y-configuracion.md) · [Módulo central en la wiki](../wiki/es/03-modulos/01-modulo-ffmcracking.md) · [XFEM y energía](../wiki/es/03-modulos/03-metodo-xfem-y-energia.md) |
| Optimizador actual y métodos de búsqueda | [Fase 1](03-fase1-optimizacion.md) |
| Tensión media, modo mixto, interfaces y cargas generales | [Fase 2](04-fase2-generalizacion.md) |
| Propagación y estabilidad tras el salto | [Fase 3](05-fase3-crecimiento-de-grieta.md) |
| Comparación con el modelo semianalítico y resultados de referencia | [Anexo A](anexos/A-benchmark-semianalitico.md) · [Validación](07-validacion-y-pruebas.md) |
| Formulación y revisión del Criterio Acoplado | [Leguillon (2002)](10-referencias.md#leguillon2002) · [Weißgraeber, Leguillon y Becker (2016)](10-referencias.md#weissgraeber2016) · [Doitrand y coautores (2024)](10-referencias.md#doitrand2024) |
