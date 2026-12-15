> **Dosier de investigación R2 — Optimización: estructura matemática del criterio acoplado, gradiente físicamente accesible y algoritmos 1D.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe: optimización del criterio acoplado

No se ha ejecutado Abaqus ni las pruebas del repositorio.

## 1. Resumen ejecutivo

Para una grieta recta con raíz y dirección fijadas, recomiendo sustituir la minimización directa de $t_{\mathrm{CC}}=\max(t_{\mathrm{SC}},t_{\mathrm{EC}})$ por una **estrategia híbrida sin derivadas**: barrido inicial, resolución salvaguardada del cruce cuando exista y búsqueda de mínimos interiores de la rama energética. Debe conservarse la optimización bayesiana como alternativa configurable.

La propiedad decisiva es que $t_{\mathrm{SC}}(l)$ no decrece si el mínimo tensional se calcula sobre intervalos anidados. Si, además, $G_{\mathrm{inc}}(l)=\mathrm{RE}(l)/l$ crece, $t_{\mathrm{EC}}$ decrece y el óptimo está en el cruce. Pero la literatura documenta geometrías donde $G_{\mathrm{inc}}$ tiene máximos interiores: allí el mínimo puede estar exclusivamente en la rama energética. Un cruce no es una garantía global sin comprobar esa estructura [3,4,16].

El gradiente físico de la energía está disponible en principio: $d\mathrm{RE}/dl=G(l)$, obtenible mediante integral $J$, extensión virtual, VCCT o factores de intensidad. **No obstante, no está demostrado que Abaqus proporcione ese gradiente de forma compatible con la discretización XFEM concreta del proyecto**. La documentación consultada distingue grietas estacionarias y propagantes; exige que estas últimas avancen un elemento completo cada vez, pero esto no prueba por sí solo que toda grieta inicial prescrita quede cuantizada [41].

Para el ejemplo facilitado, $\ell_{\rm mat}=E G_c/\sigma_c^2\approx5{,}71$ mm y $l_c/R\approx2{,}03$. La aproximación asintótica de grieta pequeña respecto al radio del taladro no queda, por tanto, justificada automáticamente. El modelo semianalítico indicado por el usuario es una referencia de validación especialmente útil; su error declarado no se ha comprobado en este estudio.

---

## A. Cómo obtiene la literatura el mínimo

### A.1. Formulación de referencia

Se considera una grieta de una punta, por unidad de espesor, con cargas y desplazamientos impuestos proporcionales a $t\geq0$. Sean $\sigma^1_{nn}(x)$ y $\mathrm{RE}(l)$ la tensión sin grieta y la energía liberada a carga unitaria. Definimos

$$
m(l)=\min_{0\leq x\leq l}\sigma^1_{nn}(x),\qquad
S(l)=\frac{\sigma_c}{m(l)},\qquad
T(l)=\sqrt{\frac{G_c\,l}{\mathrm{RE}(l)}}.
$$

Entonces

$$
t_c=\min_{l\in[l_{\min},l_{\max}]}\max\{S(l),T(l)\}.
$$

Si $m(l)\leq0$, el criterio tensional de apertura no es alcanzable mediante una carga positiva proporcional y se toma $S(l)=+\infty$.

Para varias puntas debe emplearse **el área total de superficie nueva**. Por ejemplo, para dos grietas simultáneas de longitud $l$, el coste es $2G_c l$ por unidad de espesor y la energía debe incluir su interacción.

### A.2. Leguillon: desarrollos asintóticos emparejados

Leguillon [1] resuelve un problema exterior sin grieta, que determina un factor de intensidad generalizado, y un problema interior normalizado, que determina el campo local y la energía de la grieta naciente. Con una entalla singular y la normalización

$$
\sigma_{nn}(r;t)=t\,k_1\,c_\sigma r^{\lambda-1},
\qquad
\mathrm{RE}(l)=A k_1^2 l^{2\lambda},
$$

donde $1/2<\lambda<1$ y $A,c_\sigma,k_1>0$, se obtiene

$$
S(l)=\frac{\sigma_c}{k_1c_\sigma}l^{1-\lambda},
\qquad
T(l)=\frac{1}{k_1}\sqrt{\frac{G_c}{A}}\,l^{1/2-\lambda}.
$$

La primera rama crece y la segunda decrece. Su igualdad da, con esta normalización,

$$
\boxed{l_c=\frac{G_c c_\sigma^2}{A\sigma_c^2}},\qquad
\boxed{t_c=\frac{1}{k_1}
\left(\frac{G_c}{A}\right)^{1-\lambda}
\left(\frac{\sigma_c}{c_\sigma}\right)^{2\lambda-1}}.
$$

Las expresiones son una derivación de la presente normalización; el valor numérico de $A$ depende de cómo se definan el modo propio y el factor generalizado. Para geometría fija pueden reutilizarse las soluciones interiores. Si no existen soluciones analíticas, hacen falta un cálculo exterior y uno o varios problemas interiores auxiliares por modo; **no hay un número universal de análisis**. La hipótesis esencial es que la grieta de iniciación sea pequeña frente a las dimensiones geométricas relevantes [1,5].

### A.3. Modelos semianalíticos

Cornetti y colaboradores [2], Sapora y colaboradores [6], Weißgraeber y colaboradores [7], Camanho y colaboradores [8] y Martin, Leguillon y Carrère [9] combinan campos de tensión, soluciones o aproximaciones de factores de intensidad y el balance energético. Para elasticidad isotrópica plana,

$$
G(a)=\frac{K_I(a)^2+K_{II}(a)^2}{E'},
\quad E'=
\begin{cases}
E,&\text{tensión plana},\\
E/(1-\nu^2),&\text{deformación plana}.
\end{cases}
$$

La integración de $G(a)$ da la energía incremental; después se resuelven las condiciones acopladas o se minimiza su máximo. Si tensiones y $K$ son analíticos, esta etapa cuesta **cero análisis FE**; si se calibran con FE, el coste depende de dicha calibración [4,7,9]. Deben usarse $K(a)$ correspondientes al **control de carga o desplazamiento efectivo**, pues la fuerza de reacción puede variar con $a$.

**Diferencia importante:** Cornetti et al. [2] emplean una variante con tensión *media* sobre el incremento. No es idéntica al requisito puntual de Leguillon ni al mínimo acumulado aquí considerado; puede admitir tramos con tensión local inferior a $\sigma_c$ [4].

Sapora et al. [6] comparan grietas simétricas y asimétricas desde un taladro. La elección de una o dos grietas simultáneas es parte del modelo físico, no un factor multiplicativo aplicable sin incluir su interacción.

### A.4. Cálculo FE completo y BEM

Doitrand, Martin y Leguillon [5] comparan en Abaqus el método asintótico con el cálculo FE completo para varias longitudes. El primero es más barato, pero pierde validez cuando la grieta deja de ser pequeña respecto de la geometría. Hell et al., Stein et al. y Carrère et al. estudian implementaciones y comparaciones para uniones adhesivas [13–15].

Una posibilidad para un camino conocido es duplicar y ligar nodos en una sola malla, liberándolos sucesivamente. **Una sola malla o un solo job no significa un solo equilibrio FE:** para $N$ longitudes se necesitan, en general, $N$ estados agrietados, además del estado íntegro, aunque puedan reutilizarse datos. La liberación nodal también aparece en trabajos posteriores del CC dinámico [55]; allí la energía cinética hace que las liberaciones simultánea y progresiva no sean automáticamente equivalentes.

**Límite de verificación:** la fuente accesible de [5] confirma el cálculo para varias longitudes, pero no he podido comprobar en su texto completo que su implementación específica utilice exactamente el procedimiento de liberación sucesiva descrito arriba. Tampoco he encontrado en ella una regla universal verificable de elementos por longitud de grieta.

En Sevilla, Mantič [10], Mantič y García [11] y Muñoz-Reja, Távara, Mantič y Cornetti [12] desarrollan formulaciones para iniciación o crecimiento interfacial; [12] implementa el criterio con elementos de contorno. Cada configuración candidata requiere resolver el problema de contorno correspondiente, salvo reutilizaciones específicas. La mezcla de modos, el contacto y la dependencia de la tenacidad con el modo complican la reducción escalar. García, Paggi y Mantič comparan además FFM y zona cohesiva [56]; la tesis de García está disponible en el repositorio de la Universidad de Sevilla [50].

### A.5. Tres dimensiones y optimización publicada

Doitrand y Leguillon [17] parametrizan frentes candidatos mediante isocontornos de tensión interfacial: el campo sin grieta se obtiene una vez, pero **la evaluación energética de las superficies candidatas sigue requiriendo cálculos agrietados**. Girard et al. [18] estudian otras familias de formas y encuentran casos en los que las formas basadas en energía son más favorables que las basadas en isocontornos; usan una malla para cada frente considerado. La reducción a un parámetro restringe, por tanto, el espacio de formas.

La literatura sí formula el CC como optimización [4]. Li y Leguillon [20] usan una búsqueda iterativa de localizaciones y caminos; Le Pavic et al. [19] emplean *kriging* para interpolar la respuesta entre geometrías, no como prueba de optimización bayesiana de $l$. Martin y Carrère [54] proponen una aproximación de resistencia a entalla calibrada con tres cálculos FE; no demuestra que $l_c$ exacta se obtenga siempre con tres.

He buscado explícitamente Newton, simplex, algoritmos genéticos, aprendizaje automático y optimización bayesiana aplicados al mínimo del CC. **No he verificado un trabajo que use específicamente esos métodos para minimizar la longitud en la formulación aquí tratada.** La búsqueda no es exhaustiva y no demuestra su inexistencia.

---

## B. Propiedades matemáticas explotables

### B.1. Energía incremental y derivada

Para potenciales equilibrados bajo el mismo control externo,

$$
\mathrm{RE}(l)=\Pi(0)-\Pi(l),\qquad
G(l)=-\frac{d\Pi}{dl}.
$$

Si $\Pi$ es absolutamente continua en la familia de grietas,

$$
\boxed{\mathrm{RE}(l)=\int_0^lG(a)\,da},\qquad
\boxed{\mathrm{RE}'(l)=G(l)}.
$$

Esto expresa el teorema fundamental del cálculo aplicado a la definición de $G$; las condiciones de control importan [22]. Sea

$$
q(l)=G_{\mathrm{inc}}(l)=\frac{\mathrm{RE}(l)}l.
$$

Entonces

$$
q'(l)=\frac{G(l)-q(l)}l,\qquad
\boxed{T'(l)=\frac{T(l)}2
\left(\frac1l-\frac{G(l)}{\mathrm{RE}(l)}\right)}.
$$

Por tanto, una estación interior de $T$ satisface $G(l)=G_{\mathrm{inc}}(l)$. Es un mínimo de $T$ si corresponde a un máximo de $q$.

Para dos puntas que avanzan juntas, $d\mathrm{RE}_{\rm total}/dl$ es la suma de las tasas de ambas puntas. En 3D, la energía se integra sobre la nueva área y sobre el frente; no basta sustituir sin más el área por una longitud.

### B.2. Monotonía y localización

Si $l_2>l_1$, el intervalo tensional de $l_1$ está contenido en el de $l_2$; así $m(l_2)\leq m(l_1)$ y **$S(l)$ no decrece**. Esto vale aunque la tensión local a lo largo del camino sea no monótona.

Además, $q$ crece donde $G(l)>q(l)$. Una condición suficiente es que $G(a)$ sea creciente, pues su valor en el extremo supera su media anterior. Si $S$ no decrece, $T$ no crece y ambas ramas se cruzan dentro del dominio, el máximo alcanza su mínimo en el cruce, posiblemente con una meseta.

No es una propiedad universal. Se han estudiado máximos interiores de $G_{\mathrm{inc}}$, por ejemplo en configuraciones denominadas de geometría negativa y en uniones o laminados [4,16]. Si en un máximo de $q$ se cumple $T>S$, el mínimo puede estar allí y no en un cruce. La proximidad a una interfase, a un borde o una carga de flexión **puede** producir ese comportamiento; no lo garantiza en toda geometría.

Ejemplo matemático: en $0<l<1{,}5$, sean $\mathrm{RE}=l^2e^{-l}$, $G_c=1$ y $S=1$. Entonces $q=le^{-l}$ tiene su máximo en $l=1$, donde $T=\sqrt e>S$; la energía gobierna el mínimo.

Pueden existir varios mínimos locales. Al variar un parámetro, dos mínimos pueden intercambiar su orden y hacer saltar $l_c$, aunque la carga mínima siga siendo continua. Estos son resultados matemáticos generales; la revisión [4] muestra configuraciones no monótonas.

**Poda exacta útil.** Si para alguna longitud $l_0$ se conoce que $S(l_0)\geq T(l_0)$, entonces, para todo $l\geq l_0$,

$$
\max\{S(l),T(l)\}\geq S(l)\geq S(l_0)
=\max\{S(l_0),T(l_0)\}.
$$

Por tanto, ninguna longitud posterior puede mejorar estrictamente ese candidato. La prueba exige la monotonía de $S$, no la de $T$.

### B.3. Longitudes pequeñas y estabilidad

En un concentrador regular con tensión local finita y no nula, $\mathrm{RE}\propto l^2$, $q\propto l$ y $T\propto l^{-1/2}$. En la entalla singular anterior, $\mathrm{RE}\propto l^{2\lambda}$ y $q\propto l^{2\lambda-1}$ [1,3]. Para $\lambda=1$, el término tensional principal es constante: el cruce puede iniciar una meseta, por lo que términos de orden superior pueden determinar la longitud.

Es conveniente muestrear longitudes positivas en escala logarítmica y comparar $q$ en vez de valores energéticos muy grandes. Para localizar un cruce puede usarse

$$
F(l)=S(l)^2q(l)-G_c,
$$

que tiene el mismo signo que $S-T$ cuando ambas ramas son positivas. Esto evita la divergencia explícita de $T$ cerca de cero, pero **no elimina el error FE de $\mathrm{RE}$**.

A carga crítica, la comparación correcta es $t_c^2G_1(l_c)$ frente a $G_c$:

- Si es mayor, existe impulso energético para una extensión adicional inmediata; podría posteriormente detenerse.
- Si es menor, la grieta finita puede iniciarse por el balance medio y quedar detenida frente al criterio diferencial.
- Si es igual, la estabilidad requiere examinar la pendiente de $G$ y la resistencia posterior.

En la solución asintótica anterior, con energía activa, $t_c^2G_1(l_c)=2\lambda G_c>G_c$. En un máximo interior suave de $q$, se tiene $G=q$ y, para un máximo estricto, $G'<0$; con tenacidad constante esto favorece estabilidad local tras el salto [1,4].

Las tensiones residuales independientes de $t$ requieren otra formulación: en general $\mathrm{RE}(t,l)$ contiene términos constante, lineal y cuadrático en $t$. No puede aplicarse sin modificación $T=\sqrt{G_c/q}$.

---

## C. Gradientes físicamente accesibles

### C.1. Gradiente de longitud

En una solución elástica con grieta dada, $G$ puede estimarse, sin resolver otra longitud agrietada, mediante:

- **Extensión virtual y derivada de rigidez:** Parks, Hellen y deLorenzi [23–25].
- **Integral $J$**, también en forma de dominio, y formulaciones de variación de forma $G_\theta$ [22,26–28].
- **VCCT modificado:** utiliza fuerzas y aperturas de una misma solución, pero aproxima la liberación sobre un incremento de tamaño finito y requiere compatibilidad de malla o una variante adaptada [29,30].
- **Integral de interacción**, que permite extraer $K_I,K_{II}$ [31], o extrapolación de apertura cerca de la punta.

Con $G$ fiable,

$$
(S-T)'=S'-\frac{T}{2}\left(\frac1l-\frac{G}{\mathrm{RE}}\right),
$$

lo que permite un Newton salvaguardado.

**Disponibilidad práctica:** la documentación consultada de Abaqus 2026 reserva el enriquecimiento asintótico a grietas estacionarias y documenta integrales de contorno para ellas; para propagación XFEM describe nodos fantasma y avance por elementos [41]. Esto **no verifica** que una integral $J$ utilizable y coherente con la energía discreta esté disponible en el ODB de la formulación actual, ni que todas las versiones antiguas se comporten igual. Una $J$ continua aproximada tampoco tiene por qué coincidir con la derivada de la función discreta $\mathrm{RE}_h(l)$.

### C.2. Integral de cierre y reciprocidad

Para elasticidad lineal, caras nuevas libres de tracción y condiciones exteriores compatibles, una forma equivalente de la energía liberada es

$$
\boxed{\mathrm{RE}(l)=\frac12
\int_{\Gamma_l}\boldsymbol{\tau}^{\,0}\cdot
[\![\mathbf u^{\,l}]\!]\,d\Gamma},
$$

con orientación de tracción y salto elegida para que el trabajo sea positivo. $\boldsymbol{\tau}^{\,0}$ procede del estado íntegro y el salto del estado agrietado. La identidad se obtiene aplicando reciprocidad de Betti a ambos estados; las integrales de cierre y VCCT son formulaciones relacionadas [29,30].

Esta expresión **puede** evitar la resta de trabajos exteriores grandes y próximos. No garantiza mayor precisión: exige tensiones y aperturas fiables, integración adecuada de elementos cortados y tratamiento correcto de contacto, cargas sobre caras o deformaciones iniciales. La documentación actual enumera `CRKDISP`, `PHILSM`, `PSILSM` y `STATUSXFEM` entre las salidas XFEM, con restricciones de formulación [41].

### C.3. Ángulo, raíz y derivada tensional

Las derivadas de forma pueden formularse con el tensor de Eshelby y fuerzas configuracionales [32–34,52,53]. Para un problema de fuerzas prescritas, si $K(p)u=f(p)$ y el estado íntegro no depende de $p$, la estacionariedad del potencial da

$$
\frac{\partial\mathrm{RE}}{\partial p}
=-\frac12u^TK_{,p}u+u^Tf_{,p}.
$$

Con desplazamientos impuestos deben incluirse los términos correspondientes de la reducción de condiciones de contorno. Aunque un adjunto puede evitar una resolución por parámetro, obtener $K_{,p}$ de cortes XFEM y sus cambios topológicos en Abaqus no es inmediato.

La integral vectorial $(J_1,J_2)$ describe fuerzas configuracionales locales, pero requiere cuidado con contribuciones de caras, heterogeneidad y contornos. Para un **quiebro infinitesimal de la punta**, Amestoy y Leblond [35] dan desarrollos de los factores de intensidad; con una convención habitual,

$$
k_I=K_I-\tfrac32K_{II}\theta+O(\theta^2),\qquad
k_{II}=K_{II}+\tfrac12K_I\theta+O(\theta^2),
$$

de donde $dG_{\rm quiebro}/d\theta|_0=-2K_IK_{II}/E'$. Esto **no es** la derivada de rotar toda una grieta finita alrededor de su raíz. Para el TFM, las diferencias finitas controladas o métodos sin derivadas son una primera opción más realista para ángulo y posición; la derivada de forma puede investigarse posteriormente.

Para $S=\sigma_c/m$,

$$
\frac{\partial S}{\partial p}
=-\frac{\sigma_c}{m^2}\frac{\partial m}{\partial p}.
$$

Si el mínimo activo es único, la derivada de $m$ se obtiene del campo íntegro interpolado en ese punto. Respecto a $l$, es cero mientras el mínimo anterior siga activo y coincide con la derivada espacial de la tensión cuando el nuevo extremo es el mínimo activo. En empates aparece no suavidad. Para ángulo deben derivarse tanto la posición de muestreo como la normal utilizada en $\sigma_{nn}$.

---

## D. Fuentes de ruido y consecuencias

1. **Cancelación energética.** Para grietas cortas, la energía liberada es pequeña respecto de las energías o trabajos exteriores. Betti evita algunas restas globales, pero también puede restar productos próximos. La precisión de reacciones, equilibrio y acumulación afecta al resultado. La integral local anterior es una alternativa a comparar, no una cura garantizada.

2. **Malla y punta XFEM.** XFEM evita remallar, no elimina la necesidad de refinar la punta [36–38,41]. La documentación afirma avance de una grieta propagante a través de un elemento completo. **No he verificado que las grietas iniciales prescritas del proyecto queden siempre redondeadas al borde**, ni que $\mathrm{RE}(l)$ sea exactamente escalonada: debe comprobarse en una fase posterior. Si $\mathrm{RE}$ fuese constante entre dos cambios efectivos, $T(l)=\sqrt{G_cl/\mathrm{RE}}$ aún variaría con el $l$ solicitado. Hay que usar una longitud efectiva coherente en energía, superficie y tensión.

3. **Muestreo tensional.** Un mínimo calculado con puntos finitos puede omitir un valle. Más sutilmente, si para cada $l$ se redistribuye un número fijo de muestras, los conjuntos no son anidados y la $S$ calculada puede disminuir artificialmente. Conviene muestrear una vez el camino y construir mínimos prefijos, interpolando el extremo.

4. **Tensiones extrapoladas.** La extrapolación y el promediado nodal cerca del taladro pueden alterar el mínimo; el error puede tener ambos signos. Deben estudiarse separadamente la convergencia del campo tensional y la energética.

Con error absoluto de evaluación acotado aproximadamente por $\varepsilon$, y una función suave con $|f''|\leq M_2$,

$$
|\text{error diferencia progresiva}|
\lesssim \frac{M_2d}{2}+\frac{2\varepsilon}{d},
\qquad d_{\rm opt}\sim 2\sqrt{\varepsilon/M_2}.
$$

Para diferencias centradas con $|f'''|\leq M_3$,

$$
|\text{error}|\lesssim \frac{M_3d^2}{6}+\frac{\varepsilon}{d},
\qquad d_{\rm opt}\sim(3\varepsilon/M_3)^{1/3}.
$$

Son balances de truncamiento y ruido, no reglas válidas en una función escalonada. Moré y Wild [39,40] estudian la estimación de ruido y derivadas de simulaciones. Repetir exactamente un cálculo determinista no mide por sí solo el sesgo de malla.

---

## E. Propuesta de algoritmo 1D

### E.1. Cruce y mínimos interiores

Para un cruce continuo y con signos fiables, bisección, Illinois, Dekker, Brent, Ridders, Chandrupatla o ITP conservan un intervalo de búsqueda [43–48]. La bisección requiere

$$
N=\left\lceil\log_2\frac{b-a}{\varepsilon_l}\right\rceil
$$

evaluaciones nuevas para reducir la **anchura** por debajo de $\varepsilon_l$, con extremos ya evaluados. ITP con $n_0=0$ conserva el límite de bisección; con $n_0>0$ permite ese número adicional de iteraciones [48]. Si hay ruido suficiente para hacer incierto un signo, la garantía deja de ser aplicable. Un cambio de signo discontinuo puede encerrar un salto sin ninguna raíz.

Cuando $T$ tenga un mínimo interior, puede minimizarse con sección áurea o Brent escalar [42,45]. La interpolación parabólica de Brent aprovecha curvatura suave; en la cúspide del máximo de dos ramas esa hipótesis falla. Si existe un cruce, buscarlo en $S-T$ evita interpolar directamente la cúspide, aunque $S$ también puede tener quiebros.

Con $G$ fiable, Newton puede proponer $l-h/h'$ y aceptar el paso solo dentro del intervalo; en otro caso se usa bisección. Los pares $(\mathrm{RE},G)$ permiten también interpolación cúbica de Hermite, siempre comprobando positividad y evitando sobreoscilaciones.

### E.2. Estrategia unificada

```text
elegir dominio físico [lmin, lmax], con lmin > 0
construir el mínimo tensional prefijo para la raíz y dirección fijadas
evaluar puntos iniciales distintos, preferiblemente en escala logarítmica

si S(lmin) >= T(lmin), con incertidumbre aceptable:
    devolver lmin

recortar la búsqueda después del primer punto observado con S >= T
    # ningún punto posterior puede mejorar estrictamente ese candidato

para cada cambio de signo S-T observado antes del recorte:
    si hay continuidad y signos fiables:
        refinar con ITP, Brent o bisección
    si se detecta un salto o incertidumbre:
        conservar y comparar los lados, sin declarar una raíz

para cada valle observado de T donde T >= S:
    refinar el intervalo con Brent escalar o sección áurea

comparar extremos, cruces, valles y todos los puntos ya evaluados
devolver el mejor punto evaluado, intervalo, incertidumbre y estado
```

El barrido detecta **indicios**, no certifica que no existan valles estrechos entre muestras. La garantía global requiere hipótesis adicionales, cotas verificadas o enumeración exhaustiva de longitudes discretas. Si el signo queda dentro de su incertidumbre, no debe descartarse una mitad del intervalo como si fuera seguro.

La caché solo debe reutilizar una solución cuando se haya establecido que la geometría mecánica efectiva es idéntica; compartir elemento o conjunto activo no siempre basta.

### E.3. Parada y coste

Usar conjuntamente:

- anchura en $l$ relacionada con la resolución efectiva de malla y con la incertidumbre estimada;
- cambio relativo de carga y escala de ruido;
- presupuesto máximo de análisis;
- ausencia de candidatos físicamente distintos.

Debe devolverse el **mejor punto realmente evaluado**, su carga, el intervalo y un estado como `cruce`, `mínimo energético`, `borde`, `signo incierto` o `presupuesto agotado`.

Ejemplo ilustrativo: si seis evaluaciones iniciales encuentran un intervalo de ancho $\leq1$ mm y se pide una anchura de $0{,}05$ mm, cinco bisecciones adicionales bastan: **11 evaluaciones agrietadas**, frente a las 15 nominales descritas para la alternativa actual. Es una comparación condicional, no una predicción de ahorro; el barrido puede necesitar más puntos y la bayesiana puede repetirlos. La resolución de rejilla de $0{,}05$ mm no demuestra que ese sea el tamaño efectivo de malla.

Para validación posterior se recomiendan: el caso semianalítico facilitado, un caso con mínimo energético interior, refinamientos de malla y comparación de análisis únicos y tiempo frente a la opción bayesiana. No se han ejecutado esas comprobaciones.

---

## 3. Comparación de algoritmos 1D

Evaluaciones orientativas **nuevas** para un intervalo de 1 mm y anchura objetivo 0,05 mm; extremos ya conocidos. Las cifras no garantizadas dependen de la curva.

| Método | Derivadas | Orden o contracción | Evaluaciones | Ruido / cúspide | Implementación |
|---|---|---|---:|---|---|
| Bisección | No | Lineal; mitad | 5 | Signos fiables / buena en cruce | Baja |
| Illinois | No | Superlineal, aproximadamente 1,44 bajo hipótesis | Variable | Interpolación sensible / buena en cruce | Baja |
| Dekker | No | Superlineal local; puede ser lento antes | Variable | Signos fiables / buena en cruce | Media |
| Brent, raíz | No | Superlineal local; intercala bisección | Variable | Signos fiables / buena en cruce | Alta |
| Ridders | No | Cuadrático local; dos evaluaciones por iteración | $2k$ | Signos fiables / buena en cruce | Media |
| Chandrupatla | No | Híbrido; sin orden fijo en todos los pasos | Variable | Signos fiables / buena en cruce | Media |
| ITP, $n_0=0$ | No | Hasta orden secante local; cota de bisección | $\leq5$ | Signos fiables / buena en cruce | Alta |
| Sección áurea | No | Contracción de intervalo $\approx0{,}618$ | Aproximadamente 8 | Moderada / admite cúspide | Baja |
| Brent, mínimo | No | Superlineal bajo suavidad; respaldo áureo | Variable | La parábola se degrada en cúspide | Alta |
| Newton salvaguardado | Sí | Cuadrático local si $h'$ es fiable | Variable | Sensible al gradiente / cruza ramas | Media-alta |

Todos pueden implementarse con biblioteca estándar y NumPy; la disponibilidad fiable de $G$ es el coste adicional del último.

## 4. Afirmaciones clave

| Afirmación | Referencia o fundamento | Confianza |
|---|---|---|
| $S(l)$ no decrece para intervalos anidados | Demostración, sección B | Alta |
| El cruce es óptimo si $S$ sube y $T$ baja | Demostración, sección B; [1,4] | Alta |
| El mínimo puede estar dentro de la rama energética | [4,16] | Alta |
| Una malla con $N$ estados de grieta no equivale a un solo equilibrio | Contabilidad de estados FE | Alta |
| La propagación XFEM documentada avanza elementos completos | [41], versión 2026 | Alta |
| Toda grieta inicial prescrita del proyecto queda cuantizada | No comprobado para esta configuración | Baja |
| $J$ está disponible y es consistente con $\mathrm{RE}_h'$ en el modelo actual | No comprobado | Baja |
| Un barrido finito garantiza el mínimo global | Falso sin hipótesis o cotas adicionales | Alta |
| Un método híbrido gastará menos de 15 análisis en el caso real | Inferencia pendiente de validación | Baja |

## 5. Bibliografía

**Estado:** los metadatos de las referencias siguientes se han contrastado con Crossref, editoriales, repositorios de autores o repositorios institucionales. La tesis y la documentación de software no son artículos revisados por pares.

1. Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids*, 21, 61–72. [DOI](https://doi.org/10.1016/S0997-7538%2801%2901184-6).
2. Cornetti, P., Pugno, N., Carpinteri, A. y Taylor, D. (2006). “Finite fracture mechanics: A coupled stress and energy failure criterion”. *Engineering Fracture Mechanics*, 73, 2021–2033. [DOI](https://doi.org/10.1016/j.engfracmech.2006.03.010).
3. Weißgraeber, P., Leguillon, D. y Becker, W. (2016). “A review of Finite Fracture Mechanics: crack initiation at singular and non-singular stress raisers”. *Archive of Applied Mechanics*, 86, 375–401. [DOI](https://doi.org/10.1007/s00419-015-1091-7).
4. Doitrand, A., Duminy, T., Girard, H. y Chen, X. (2024). “A review of the coupled criterion”. *Journal of Theoretical, Computational and Applied Mechanics*, artículo 11072. [DOI](https://doi.org/10.46298/jtcam.11072).
5. Doitrand, A., Martin, E. y Leguillon, D. (2020). “Numerical implementation of the coupled criterion: Matched asymptotic and full finite element approaches”. *Finite Elements in Analysis and Design*, 168, 103344. [DOI](https://doi.org/10.1016/j.finel.2019.103344).
6. Sapora, A., Torabi, A. R., Etesam, S. y Cornetti, P. (2018). “Finite Fracture Mechanics crack initiation from a circular hole”. *Fatigue & Fracture of Engineering Materials & Structures*, 41, 1627–1636. [DOI](https://doi.org/10.1111/ffe.12801).
7. Weißgraeber, P., Felger, J., Geipel, D. y Becker, W. (2016). “Cracks at elliptical holes: Stress intensity factor and Finite Fracture Mechanics solution”. *European Journal of Mechanics A/Solids*, 55, 192–198. [DOI](https://doi.org/10.1016/j.euromechsol.2015.09.002).
8. Camanho, P. P., Erçin, G. H., Catalanotti, G., Mahdi, S. y Linde, P. (2012). “A finite fracture mechanics model for the prediction of the open-hole strength of composite laminates”. *Composites Part A*, 43, 1219–1225. [DOI](https://doi.org/10.1016/j.compositesa.2012.03.004).
9. Martin, E., Leguillon, D. y Carrère, N. (2012). “A coupled strength and toughness criterion for the prediction of the open hole tensile strength of a composite plate”. *International Journal of Solids and Structures*, 49, 3915–3922. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.08.020).
10. Mantič, V. (2009). “Interface crack onset at a circular cylindrical inclusion under a remote transverse tension”. *International Journal of Solids and Structures*, 46, 1287–1304. [DOI](https://doi.org/10.1016/j.ijsolstr.2008.10.036).
11. Mantič, V. y García, I. G. (2012). “Crack onset and growth at the fibre–matrix interface under a remote biaxial transverse load”. *International Journal of Solids and Structures*, 49, 2273–2290. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.023).
12. Muñoz-Reja, M., Távara, L., Mantič, V. y Cornetti, P. (2020). “A numerical implementation of the Coupled Criterion of Finite Fracture Mechanics for elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 108, 102607. [DOI](https://doi.org/10.1016/j.tafmec.2020.102607).
13. Hell, S., Weißgraeber, P., Felger, J. y Becker, W. (2014). “A coupled stress and energy criterion for the assessment of crack initiation in single lap joints: A numerical approach”. *Engineering Fracture Mechanics*, 117, 112–126. [DOI](https://doi.org/10.1016/j.engfracmech.2014.01.012).
14. Stein, N., Weißgraeber, P. y Becker, W. (2015). “A model for brittle failure in adhesive lap joints of arbitrary joint configuration”. *Composite Structures*, 133, 707–718. [DOI](https://doi.org/10.1016/j.compstruct.2015.07.100).
15. Carrère, N., Martin, E. y Leguillon, D. (2015). “Comparison between models based on a coupled criterion for the prediction of the failure of adhesively bonded joints”. *Engineering Fracture Mechanics*, 138, 185–201. [DOI](https://doi.org/10.1016/j.engfracmech.2015.03.004).
16. Weißgraeber, P., Hell, S. y Becker, W. (2016). “Crack nucleation in negative geometries”. *Engineering Fracture Mechanics*, 168, 93–104. [DOI](https://doi.org/10.1016/j.engfracmech.2016.02.045).
17. Doitrand, A. y Leguillon, D. (2018). “3D application of the coupled criterion to crack initiation prediction in epoxy/aluminum specimens under four point bending”. *International Journal of Solids and Structures*, 143, 175–182. [DOI](https://doi.org/10.1016/j.ijsolstr.2018.03.005).
18. Girard, H., Doitrand, A., Tosti Umemura, M., Koohbor, B., Rinaldi, R. G., Godin, N. y Bikard, J. (2025). “Towards the determination of optimal 3D initiation crack shapes”. *Comptes Rendus Mécanique*, 353, 901–922. [DOI](https://doi.org/10.5802/crmeca.309).
19. Le Pavic, J., Stamoulis, G., Bonnemains, T., da Silva, D. y Thévenet, D. (2019). “Fast failure prediction of adhesively bonded structures using a coupled stress-energetic failure criterion”. *Fatigue & Fracture of Engineering Materials & Structures*, 42, 627–639. [DOI](https://doi.org/10.1111/ffe.12938).
20. Li, J. y Leguillon, D. (2018). “Finite element implementation of the coupled criterion for numerical simulations of crack initiation and propagation in brittle materials”. *Theoretical and Applied Fracture Mechanics*, 93, 105–115. [DOI](https://doi.org/10.1016/j.tafmec.2017.07.010).
21. García, I. G. y Leguillon, D. (2012). “Mixed-mode crack initiation at a v-notch in presence of an adhesive joint”. *International Journal of Solids and Structures*, 49, 2138–2149. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.018).
22. Rice, J. R. (1968). “A Path Independent Integral and the Approximate Analysis of Strain Concentration by Notches and Cracks”. *Journal of Applied Mechanics*, 35, 379–386. [DOI](https://doi.org/10.1115/1.3601206).
23. Parks, D. M. (1974). “A stiffness derivative finite element technique for determination of crack tip stress intensity factors”. *International Journal of Fracture*, 10, 487–502. [DOI](https://doi.org/10.1007/BF00155252).
24. Hellen, T. K. (1975). “On the method of virtual crack extensions”. *International Journal for Numerical Methods in Engineering*, 9, 187–207. [DOI](https://doi.org/10.1002/nme.1620090114).
25. deLorenzi, H. G. (1982). “On the energy release rate and the J-integral for 3-D crack configurations”. *International Journal of Fracture*, 19, 183–193. [DOI](https://doi.org/10.1007/BF00017129).
26. Li, F. Z., Shih, C. F. y Needleman, A. (1985). “A comparison of methods for calculating energy release rates”. *Engineering Fracture Mechanics*, 21, 405–421. [DOI](https://doi.org/10.1016/0013-7944%2885%2990029-3).
27. Shih, C. F., Moran, B. y Nakamura, T. (1986). “Energy release rate along a three-dimensional crack front in a thermally stressed body”. *International Journal of Fracture*, 30, 79–102. [DOI](https://doi.org/10.1007/BF00034019).
28. Destuynder, P., Djaoua, M. y Nédélec, J. C. (1981). “Sur une interprétation mathématique de l’intégrale de Rice en théorie de la rupture fragile”. *Mathematical Methods in the Applied Sciences*, 3, 70–87. [DOI](https://doi.org/10.1002/mma.1670030106).
29. Rybicki, E. F. y Kanninen, M. F. (1977). “A finite element calculation of stress intensity factors by a modified crack closure integral”. *Engineering Fracture Mechanics*, 9, 931–938. [DOI](https://doi.org/10.1016/0013-7944%2877%2990013-3).
30. Krueger, R. (2004). “Virtual crack closure technique: History, approach, and applications”. *Applied Mechanics Reviews*, 57, 109–143. [DOI](https://doi.org/10.1115/1.1595677).
31. Yau, J. F., Wang, S. S. y Corten, H. T. (1980). “A Mixed-Mode Crack Analysis of Isotropic Solids Using Conservation Laws of Elasticity”. *Journal of Applied Mechanics*, 47, 335–341. [DOI](https://doi.org/10.1115/1.3153665).
32. Eshelby, J. D. (1951). “The force on an elastic singularity”. *Philosophical Transactions of the Royal Society A*, 244, 87–112. [DOI](https://doi.org/10.1098/rsta.1951.0016).
33. Eshelby, J. D. (1975). “The elastic energy-momentum tensor”. *Journal of Elasticity*, 5, 321–335. [DOI](https://doi.org/10.1007/BF00126994).
34. Gross, D., Mueller, R. y Kolling, S. (2002). “Configurational forces – morphology evolution and finite elements”. *Mechanics Research Communications*, 29, 529–536. [DOI](https://doi.org/10.1016/S0093-6413%2802%2900296-3).
35. Amestoy, M. y Leblond, J. B. (1992). “Crack paths in plane situations—II. Detailed form of the expansion of the stress intensity factors”. *International Journal of Solids and Structures*, 29, 465–501. [DOI](https://doi.org/10.1016/0020-7683%2892%2990210-K).
36. Moës, N., Dolbow, J. y Belytschko, T. (1999). “A finite element method for crack growth without remeshing”. *International Journal for Numerical Methods in Engineering*, 46, 131–150. [DOI](https://doi.org/10.1002/%28SICI%291097-0207%2819990910%2946%3A1%3C131%3A%3AAID-NME726%3E3.0.CO%3B2-J).
37. Laborde, P., Pommier, J., Renard, Y. y Salaün, M. (2005). “High-order extended finite element method for cracked domains”. *International Journal for Numerical Methods in Engineering*, 64, 354–381. [DOI](https://doi.org/10.1002/nme.1370).
38. Fries, T.-P. y Belytschko, T. (2010). “The extended/generalized finite element method: An overview of the method and its applications”. *International Journal for Numerical Methods in Engineering*, 84, 253–304. [DOI](https://doi.org/10.1002/nme.2914).
39. Moré, J. J. y Wild, S. M. (2011). “Estimating Computational Noise”. *SIAM Journal on Scientific Computing*, 33, 1292–1314. [DOI](https://doi.org/10.1137/100786125).
40. Moré, J. J. y Wild, S. M. (2012). “Estimating Derivatives of Noisy Simulations”. *ACM Transactions on Mathematical Software*, 38, artículo 19, 1–21. [DOI](https://doi.org/10.1145/2168773.2168777).
41. Dassault Systèmes (2026). *Extended finite element method (XFEM)* y *Modeling Discontinuities as an Enriched Feature Using XFEM*. [Teoría](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-xfem.htm); [guía de análisis](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm).
42. Kiefer, J. (1953). “Sequential minimax search for a maximum”. *Proceedings of the American Mathematical Society*, 4, 502–506. [DOI](https://doi.org/10.1090/S0002-9939-1953-0055639-3).
43. Dowell, M. y Jarratt, P. (1971). “A modified regula falsi method for computing the root of an equation”. *BIT*, 11, 168–174. [DOI](https://doi.org/10.1007/BF01934364).
44. Dekker, T. J. (1969). “Finding a zero by means of successive linear interpolation”. En *Constructive Aspects of the Fundamental Theorem of Algebra*, Wiley-Interscience, 37–48. [Bibliografía del autor](https://staff.fnwi.uva.nl/t.j.dekker/publications.html).
45. Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall, 195 pp. [Página del autor](https://maths-people.anu.edu.au/~brent/pub/pub011.html).
46. Ridders, C. (1979). “A new algorithm for computing a single root of a real continuous function”. *IEEE Transactions on Circuits and Systems*, 26, 979–980. [DOI](https://doi.org/10.1109/TCS.1979.1084580).
47. Chandrupatla, T. R. (1997). “A new hybrid quadratic/bisection algorithm for finding the zero of a nonlinear function without using derivatives”. *Advances in Engineering Software*, 28, 145–149. [DOI](https://doi.org/10.1016/S0965-9978%2896%2900051-8).
48. Oliveira, I. F. D. y Takahashi, R. H. C. (2021; publicación en línea 2020). “An Enhancement of the Bisection Method Average Performance Preserving Minmax Optimality”. *ACM Transactions on Mathematical Software*, 47, 1–24. [DOI](https://doi.org/10.1145/3423597).
49. Felger, J., Stein, N. y Becker, W. (2017). “Asymptotic finite fracture mechanics solution for crack onset at elliptical holes in composite plates of finite-width”. *Engineering Fracture Mechanics*, 182, 621–634. [DOI](https://doi.org/10.1016/j.engfracmech.2017.05.048).
50. García García, I. (2014). *Crack initiation in composites at micro and meso scales: Development and applications of finite fracture mechanics*. Tesis doctoral, Universidad de Sevilla. [Repositorio institucional](https://hdl.handle.net/11441/56580).
51. Molnár, G., Doitrand, A., Estevez, R. y Gravouil, A. (2025). “A review of characteristic lengths in the coupled criterion framework and advanced fracture models”. *Comptes Rendus Mécanique*, 353, 91–111. [DOI](https://doi.org/10.5802/crmeca.280).
52. Kienzler, R. y Herrmann, G. (2000). *Mechanics in Material Space*. Springer. [DOI](https://doi.org/10.1007/978-3-642-57010-0).
53. Steinmann, P. (2000). “Application of material forces to hyperelastostatic fracture mechanics. I. Continuum mechanical setting”. *International Journal of Solids and Structures*, 37, 7371–7391. [DOI](https://doi.org/10.1016/S0020-7683%2800%2900203-1).
54. Martin, E. y Carrère, N. (2023). “A fast procedure to predict the notch strength with the coupled criterion”. *Engineering Fracture Mechanics*, 284, 109257. [DOI](https://doi.org/10.1016/j.engfracmech.2023.109257).
55. Chen, X., Doitrand, A., Godin, N. y Fusco, C. (2024). “On the importance of the cracking process description for dynamic crack initiation simulation”. *Engineering Fracture Mechanics*, 310, 110473. [DOI](https://doi.org/10.1016/j.engfracmech.2024.110473).
56. García, I. G., Paggi, M. y Mantič, V. (2014). “Fiber-size effects on the onset of fiber–matrix debonding under transverse tension: A comparison between cohesive zone and finite fracture mechanics models”. *Engineering Fracture Mechanics*, 115, 96–110. [DOI](https://doi.org/10.1016/j.engfracmech.2013.10.014).
