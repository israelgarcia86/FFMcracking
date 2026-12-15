> **Dosier de investigación R7 — Crecimiento de la grieta tras la iniciación: teoría, opciones de implementación y casos de validación.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe: crecimiento de grietas después de la iniciación FFM

No se ejecutaron Abaqus ni pruebas.

## Resumen ejecutivo

**Recomendación para el TFM:** desarrollar en FFMcracking un esquema propio de propagación cuasiestática que combine:

1. **FFM y criterio acoplado** para detectar posibles incrementos finitos.
2. **LEFM y Griffith** para el límite de avance infinitesimal de una grieta existente.
3. **XFEM de Abaqus** para resolver cada estado fisurado sin remallado.
4. **XFEM-VCCT o XFEM cohesivo de Abaqus** como comparación independiente, no como implementación equivalente del criterio acoplado.

La primera versión debería restringirse a una grieta recta y una dirección prescrita. Una segunda fase puede añadir la selección del ángulo y estudiar reglas alternativas de selección durante los saltos inestables.

La estimación facilitada para la placa con taladro, $G(l_c,t_c)/G_c\simeq1,45$, **no ha sido comprobada independientemente**. Si es correcta y se mantiene la apertura de la grieta, el estado recién fisurado supera el umbral local de Griffith. Bajo desplazamiento impuesto procede estudiar una extensión rápida; un posterior cruce descendente $G=G_c$ sería una **parada cuasiestática candidata**, no necesariamente la parada física: la inercia puede causar sobrepaso.

Una limitación condiciona el plan: la documentación de Abaqus 2026 restringe las integrales de contorno XFEM a elementos 3D tetraédricos y hexaédricos, no a los elementos XFEM 2D del proyecto. Por tanto, **no debe suponerse que Abaqus proporcionará directamente $J$, $K_I$, $K_{II}$ o $T$ para este modelo 2D**. Se propone obtener $G$ mediante diferencias de energía y contrastarlo con soluciones analíticas y, si se dispone de ellas, modelos convencionales con malla adaptada.

La rama histórica de propagación contiene una estructura útil de grieta actual e incremento candidato, pero su inspección estática muestra que **no constituye todavía una implementación completa de propagación**.

---

## 1. Teoría del crecimiento tras un salto finito

### 1.1. Iniciación FFM y estado posterior

El criterio acoplado —CC— exige simultáneamente una condición de tensión y otra de energía para formar una grieta de longitud finita. Permite predecir la carga y la longitud del primer salto, pero **ese resultado no determina por sí solo toda la evolución posterior** [1–3].

Sea $\Gamma$ la grieta existente y $\delta\Gamma$ un incremento candidato recto de longitud $\Delta a$ y dirección $\theta$. Para una carga o desplazamiento proporcional de factor $t$, definimos:

\[
R_1(\Gamma,\Delta a,\theta)
=\Pi_1(\Gamma)-\Pi_1(\Gamma\cup\delta\Gamma),
\]

donde $\Pi$ es el potencial apropiado para las condiciones de contorno y el subíndice 1 indica el estado de referencia unitario. Si la energía se expresa para un espesor $b$,

\[
\overline G_1(\Delta a,\theta)
=\frac{R_1}{b\,\Delta a}.
\]

Si ya se trabaja por unidad de espesor, se toma $b=1$. Bajo elasticidad lineal y carga proporcional sin campos residuales independientes de $t$:

\[
R_t=t^2R_1,\qquad
\overline G_t=t^2\overline G_1.
\]

La condición energética y su factor de carga son:

\[
\overline G_t\ge G_c,
\qquad
t_E=\sqrt{\frac{G_c}{\overline G_1}}
=\sqrt{\frac{G_c b\Delta a}{R_1}},
\]

si $R_1>0$. Para el criterio de tensión utilizado en este proyecto:

\[
S_{\min}(\Delta a,\theta)
=\min_{0<s\le\Delta a}
\boldsymbol n^\mathsf T
\boldsymbol\sigma^{\Gamma}_{1}(s,\theta)
\boldsymbol n,
\qquad
t_S=\frac{\sigma_c}{S_{\min}},
\]

si $S_{\min}>0$; de otro modo, el candidato no satisface esta condición tensional para ningún $t>0$. La tensión se evalúa en el **estado con la grieta actual**, antes de insertar el incremento candidato. El primer umbral para ese candidato es:

\[
t_{CC}(\Delta a,\theta)=\max(t_S,t_E).
\]

Para una familia prescrita de candidatos, el primer disparo se obtiene minimizando $t_{CC}$. Esta es una extensión propuesta de la lógica del CC de iniciación; el tratamiento del episodio que sigue a un disparo inestable requiere además una regla de evolución.

La energía media de un incremento no es, en general, la energía diferencial de la punta. Para una trayectoria prescrita y estados suficientemente regulares:

\[
\overline G_t(\Delta a,\theta)
=\frac{1}{\Delta a}
\int_0^{\Delta a}G_t(\Gamma_s,\theta)\,ds,
\qquad
G_t(\Gamma,\theta)
=\lim_{\Delta a\to0}\overline G_t(\Delta a,\theta).
\]

La primera mide la liberación **entre dos estados fisurados**; la segunda describe una extensión virtual infinitesimal. La distinción es central en el estudio del taladro de Sapora y Cornetti [3].

### 1.2. ¿Se para o sigue creciendo?

Para una grieta abierta en un material lineal, homogéneo e isótropo [16,17]:

\[
G=\frac{K_I^2+K_{II}^2}{E'},
\qquad
E'=
\begin{cases}
E & \text{tensión plana},\\
E/(1-\nu^2) & \text{deformación plana}.
\end{cases}
\]

Para una dirección de avance dada:

- Si $G<G_c$, no se satisface el criterio **infinitesimal** de Griffith. Puede ser necesario aumentar la carga para que continúe el avance local. Esto no descarta, por sí solo, que exista otro incremento **finito** admisible por el CC.
- Si $G=G_c$, existe equilibrio local de Griffith; su estabilidad depende de la variación de $G$ con la longitud y del control aplicado.
- Si $G>G_c$, el estado es localmente sobrecrítico para esa dirección. Una evolución estática continua con la grieta detenida no satisface el equilibrio de Griffith.

En modo mixto, si se permite cambiar la dirección, debe comprobarse la tasa de liberación de los quiebros admisibles; $G$ para continuar recto no sustituye automáticamente a $\max_\theta G_\theta$.

Para un parámetro de control externo $q$ fijado, y una resistencia constante $G_c$, un equilibrio $G=G_c$ es localmente estable cuando:

\[
\left.\frac{\partial G}{\partial a}\right|_q<0.
\]

Con curva de resistencia $G_R(a)$, la condición correspondiente es $\partial G/\partial a<dG_R/da$. La estabilidad puede cambiar entre control en fuerza, control en desplazamiento y máquina de rigidez finita [16–18].

**Ejemplo aportado.** Si $G_c=0,4\ \mathrm{N/mm}$ y la estimación del usuario $G/G_c\simeq1,45$ es correcta, entonces $G\simeq0,58\ \mathrm{N/mm}$. Para esa misma geometría fisurada y carga proporcional, el factor que daría $G=G_c$ sería aproximadamente:

\[
t_G=\frac{3,74}{\sqrt{1,45}}\simeq3,11.
\]

Esto **no significa que deba reducirse artificialmente** el desplazamiento del ensayo desde $3,74$ hasta $3,11$: es una comparación entre estados de equilibrio. A desplazamiento impuesto, la reacción puede disminuir durante el salto.

Si, manteniendo el control, $G(a)$ vuelve a cortar $G_c$ desde arriba con pendiente negativa, ese punto es un **candidato de parada cuasiestática**. El salto real puede transformar energía en cinética y otras disipaciones y sobrepasar ese punto; para predecir la parada física se necesita un modelo dinámico o un balance de salto adecuadamente formulado [14,34,42]. García y colaboradores predicen iniciación, crecimiento inestable y parada próxima a una interfaz en laminados cruzados [6]; Leguillon y colaboradores estudian iniciación y evolución en cerámicas laminadas [7].

### 1.3. CC aplicado a una grieta existente

Para una grieta abierta con campo singular de tracción, la tensión normal sobre ciertas prolongaciones admisibles se comporta como $1/\sqrt{s}$. Por tanto, bajo las hipótesis LEFM y para esas direcciones:

\[
t_S\longrightarrow0,\qquad
\overline G\longrightarrow G
\quad\text{cuando}\quad\Delta a\longrightarrow0.
\]

Así, en ese límite el CC recupera la condición energética de Griffith. **No es una afirmación universal:** puede fallar para direcciones con tensión normal no tractiva, cierre, contacto o modelos numéricos que no representen bien la singularidad.

Si $\overline G$ decrece al aumentar el incremento en la familia relevante, el mínimo puede estar en el límite $\Delta a\to0$; no debe interpretarse un $\Delta a_{\min}$ numérico como un salto físico. Si $\overline G$ aumenta, puede favorecerse un incremento finito, pero el aumento de $\overline G$ **no garantiza por sí solo** que exista un mínimo interior finito: también importan la condición de tensión y los candidatos disponibles [3,11].

Mantič [8] propuso una formulación basada en el **principio de mínima energía total sujeto a una condición de tensión**, PMTE-SC. Los trabajos sobre interfaces elásticas y LEBIM [9–11] muestran la importancia de distinguir esta selección de la minimización habitual de la envolvente $\max(t_S,t_E)$.

Para el TFM puede estudiarse, **como propuesta**, la selección a carga fija de un candidato tensionalmente admisible que minimice:

\[
\Delta\mathcal E
=G_c b\Delta a-t^2R_1.
\]

Debe incluirse la opción de no extender y mantenerse la irreversibilidad $\Gamma_n\subseteq\Gamma_{n+1}$. Esta regla:

- no es automáticamente equivalente a minimizar $t_{CC}$;
- no equivale a una minimización global sin restricción de tensión;
- no determina por sí sola el movimiento dinámico durante el salto.

La fractura variacional de Francfort y Marigo [13] aporta el marco de energía e irreversibilidad; Negri y Ortner [14] y Larsen [15] muestran que las nociones de evolución cuasiestática, estabilidad local y global pueden producir selecciones distintas. Doitrand, Martin y Leguillon [43] describen procedimientos numéricos para implementar el CC de iniciación; no se atribuye a ese artículo el algoritmo de propagación propuesto aquí.

---

## 2. Dirección de crecimiento

Para un material homogéneo isótropo y una punta abierta pueden considerarse los criterios siguientes.

| Criterio | Regla | Magnitudes necesarias |
|---|---|---|
| Máxima tensión circunferencial, **MTS** [19] | Maximizar la tensión de apertura próxima a la punta. | $K_I,K_{II}$ o campo tensional local fiable. |
| Máxima liberación de energía, **MERR** [20,21,26] | Maximizar $G_\theta$ para un quiebro virtual. | $K_I,K_{II}$ y factores del quiebro, o energías para varios ángulos. |
| Simetría local [22] | Buscar $K_{II}^{\mathrm{quiebro}}=0$. | $K_I,K_{II}$ y relaciones para la grieta desviada. |
| Mínima densidad de energía [23] | Minimizar el factor angular de densidad de energía de deformación. | $K_I,K_{II}$ y propiedades elásticas. |

Con la convención usual y $K_I>0$, una expresión de MTS es:

\[
\theta_{\mathrm{MTS}}
=2\arctan\!\left[
\frac{K_I-\sqrt{K_I^2+8K_{II}^2}}{4K_{II}}
\right].
\]

Se toma el límite $\theta=0$ cuando $K_{II}\to0$; en modo II puro resulta aproximadamente $|\theta|=70,5^\circ$. Debe usarse la rama física y verificarse que la solución corresponde a apertura. Para evitar cancelación numérica cerca de $K_{II}=0$ puede racionalizarse la fracción.

Para MERR pueden evaluarse factores en una extensión virtual:

\[
G_\theta=\frac{
(K_I^{\mathrm{quiebro}})^2+
(K_{II}^{\mathrm{quiebro}})^2}{E'}.
\]

Las expansiones de Amestoy y Leblond [25] permiten relacionar los factores del quiebro con los de la grieta original. Para incrementos finitos influyen también términos adicionales, entre ellos la **$T$-stress**. Cotterell y Rice [24] relacionaron el signo de $T$ con la estabilidad direccional de pequeñas perturbaciones en su problema de referencia: $T<0$ estabiliza y $T>0$ desestabiliza; no debe extrapolarse esta regla a cualquier geometría.

Los criterios pueden dar ángulos próximos, pero **no son idénticos en general**. La [documentación teórica de Abaqus](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-crackpropdir.htm) indica que MERR y $K_{II}=0$ son casi coincidentes en su comparación y que MTS predice ángulos menores.

Para el TFM:

- **Versión inicial:** imponer la dirección recta.
- **Ampliación FFM:** explorar conjuntamente $(\Delta a,\theta)$ y minimizar $t_{CC}$.
- **Ampliación LEFM:** escoger MTS si se dispone de $K_I,K_{II}$ fiables, o maximizar numéricamente $G_\theta$ mediante energías.

Un único valor escalar $J$ no separa por sí solo $K_I$ y $K_{II}$ ni determina la dirección. Un criterio de dirección LEFM tampoco es necesariamente equivalente a minimizar el CC sobre ángulo y longitud finitos.

---

## 3. Algoritmos numéricos cuasiestáticos

Un esquema clásico tipo FRANC2D [27,28] realiza:

1. Resolver el estado elástico con la grieta actual.
2. Evaluar la fuerza impulsora en la punta.
3. Determinar la dirección.
4. Avanzar una longitud numérica.
5. Actualizar la representación geométrica y repetir.

Con carga proporcional, si $g_1(a)$ es la tasa diferencial para el estado unitario y la dirección elegida:

\[
t_G(a)=\sqrt{\frac{G_c}{g_1(a)}}.
\]

Parametrizar por $a$ permite representar ramas de equilibrio, reacción y desplazamiento, incluidos posibles tramos con *snap-back*. Sin embargo, una rama matemática no siempre puede seguirse bajo un control físico monótono; puede ser sustituida por un salto.

La longitud numérica debe ser suficientemente pequeña para resolver cambios de trayectoria, pero no tan pequeña que la diferencia entre energías quede dominada por el error FE. Se necesitan estudios independientes de tamaño de malla, longitud de paso y discretización angular.

XFEM representa discontinuidades sin exigir que la malla coincida con la grieta [29–31]. En formulaciones generales puede combinar funciones de discontinuidad y enriquecimiento singular de punta; los *level sets* describen la superficie y la punta [30]. Esto evita remallar, **no elimina la necesidad de refinar ni garantiza precisión local**.

---

## 4. Opción A: recursos existentes de Abaqus

### 4.1. Capacidades relevantes

Según la documentación oficial de [XFEM](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm), Abaqus/Standard ofrece:

- **XFEM con segmentos cohesivos:** iniciación y propagación mediante criterios de daño y ley tracción–separación.
- **XFEM-LEFM con VCCT modificado:** propagación en volumen por una trayectoria dependiente de la solución, gobernada por energía de fractura.
- **Integrales de contorno:** $J$, factores de intensidad, dirección y $T$, con restricciones de elemento y formulación.
- **Fatiga:** criterios de crecimiento específicos, como leyes tipo Paris; no sustituyen una ley de fractura frágil monotónica.

No deben confundirse dos variantes de VCCT. La [VCCT tradicional de superficies inicialmente unidas](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-crackpropagation.htm) exige una trayectoria de contacto predefinida; la [VCCT modificada asociada a XFEM](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-enrichment-xfem-based-lefm.htm) permite una trayectoria en el volumen.

En grietas propagantes XFEM, Abaqus emplea discontinuidades con nodos fantasma, sin enriquecimiento singular de punta, y la extensión atraviesa un elemento completo cada vez. La documentación de 2026 lista el tipo de grieta **estacionaria** con enriquecimiento de punta para elementos 3D; no debe suponerse que basta con cambiar a ese tipo para obtenerlo en el modelo 2D.

**Limitación decisiva:** las [integrales de contorno XFEM](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-contintegral.htm) se documentan para tetraedros y ladrillos 3D con material elástico isótropo. Las integrales convencionales sí admiten cuadriláteros 2D con una malla adaptada a la grieta. Esta constatación corresponde a la documentación consultada de 2026; debe comprobarse la versión concreta instalada.

### 4.2. Continuar desde el resultado FFM

Una configuración de comparación razonable sería:

1. Crear la grieta inicial con la geometría $l_c$ y la misma malla, material y condiciones de contorno.
2. Aplicar el desplazamiento correspondiente a $t_c$, manteniendo desactivado el crecimiento.
3. Activar el crecimiento en un paso posterior y registrar reacción, trayectoria y energías.
4. Verificar que la grieta inicial sea realmente libre de tracciones y que su posición respecto a los elementos esté bien representada.

La activación por pasos está documentada mediante [`*ENRICHMENT ACTIVATION`](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-enrichmentactivation.htm). La compatibilidad concreta de la secuencia, la geometría quebrada y las opciones de la versión disponible deben comprobarse: no se ha ejecutado esta prueba.

Si la VCCT de Abaqus obtuviera inicialmente un cociente como $G/G_c\simeq1,45$, el estado ya estaría por encima de la tolerancia ordinaria por defecto documentada para ese criterio. Los recortes de incremento pueden no resolver el problema si el estado inicial sigue sobrecrítico. Abaqus contempla una **tolerancia de crecimiento inestable** para permitir la rotura de varios elementos; requiere un estudio de sensibilidad y no convierte el cálculo en una predicción dinámica exacta.

### 4.3. ¿Equivale el modelo cohesivo al CC?

**No en general.** Aunque se utilicen los mismos $\sigma_c$ y $G_c$, el modelo cohesivo necesita una ley de tracción–separación, su rigidez, forma y tratamiento del modo mixto. En modo I:

\[
G_c=\int_0^{\delta_f}T_n(\delta)\,d\delta,
\]

pero distintas leyes con igual área y resistencia máxima pueden dar respuestas diferentes.

La comparación es científicamente útil: Henninger y colaboradores encontraron coincidencia para el caso particular que estudiaron [36], mientras que García, Paggi y Mantič [32], Cornetti y colaboradores [33], Martin y colaboradores [35] y Doitrand y colaboradores [34] muestran que las comparaciones dependen del problema y de la ley. Doitrand et al. [34,42] consideran también la longitud de parada después de la iniciación.

**Ganancia:** Abaqus aporta una evolución cohesiva o LEFM integrada. **Pérdida:** se cambia la regla constitutiva y no se obtiene automáticamente la evolución del CC. Además, una grieta FFM insertada ya abierta no transfiere automáticamente una zona cohesiva parcialmente dañada ni su historia.

---

## 5. Opción B: programarlo sobre FFMcracking

### 5.1. Punto de partida real

La rama histórica `5-calculate-advancing-cracks`, examinada en el commit `7873d61822e2338b6e303776a53adcbdfb04aafd`, distingue geometría actual y añadida y dispone de una operación de consolidación: [`israelgarcia86/FFMcracking:src/FFMcracking.py:29-55`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L29-L55). La geometría se dibuja como segmentos en un único *wire*: [`:242-273`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L242-L273).

La [issue 5](https://github.com/israelgarcia86/FFMcracking/issues/5) continúa abierta y describe el objetivo como trabajo pendiente. La inspección estática de esa revisión revela, entre otras cuestiones:

- Los valores por defecto del constructor parecen referirse a nombres de parámetros no definidos en ese contexto; además emplea listas mutables por defecto: [`:44-47`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L44-L47).
- Algunas funciones siguen usando `tips_coordinates`: [`:324-332`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L324-L332), [`:367-374`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L367-L374).
- La referencia de energía se construye como modelo **sin grieta**, no como modelo con la grieta actual: [`:441-463`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L441-L463).
- La condición de tensión comprueba el máximo antes de dividir por el mínimo, y la energética usa un valor absoluto que puede ocultar un signo erróneo de energía: [`:232-238`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L232-L238), [`:530-535`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L530-L535).

Son observaciones estáticas de ese commit, no resultados de ejecución ni una evaluación de otras ramas.

### 5.2. Desarrollo propuesto

**Paso 1. Inicializar.** Importar la grieta de iniciación $\Gamma_0$, su punta, orientación y $t_c$. Resolver el estado elástico unitario **con $\Gamma_0$ ya insertada**.

**Paso 2. Comprobar estabilidad.** Estimar $G_\theta$ para una o varias extensiones virtuales pequeñas. Comparar $t_c^2G_{\theta,1}$ con $G_c$ y estudiar la pendiente respecto de $a$. La estimación debe repetirse con varios incrementos y mallas.

**Paso 3. Generar candidatos.** Para cada punta activa, construir segmentos $(\Delta a_i,\theta_j)$ que no salgan indebidamente del dominio, no crucen la grieta existente y puedan representarse en Abaqus. La primera versión debe usar una sola punta y $\theta=0$.

**Paso 4. Calcular el CC incremental.**

- Extraer $\sigma_{nn}$ sobre cada camino desde el ODB del estado actual.
- Resolver el estado con $\Gamma\cup\delta\Gamma$ a carga unitaria.
- Calcular $R_1$ por Betti u otra diferencia de potencial correctamente formulada.
- Evaluar $t_S$, $t_E$ y $t_{CC}$; descartar candidatos con tensión mínima no positiva o energía no fiable.

La expresión de reciprocidad existente es un punto de partida [`israelgarcia86/FFMcracking:src/FFMcracking.py:319-322`](https://github.com/israelgarcia86/FFMcracking/blob/7873d61822e2338b6e303776a53adcbdfb04aafd/src/FFMcracking.py#L319-L322). Hay que verificar signos y trabajo de fuerzas, reacciones y desplazamientos para las condiciones reales. En control puro de desplazamiento sin otras fuerzas externas, el potencial es la energía elástica; en control de fuerza incluye el trabajo de las cargas. **No usar el valor absoluto para convertir una liberación negativa en positiva.**

**Paso 5. Seleccionar el evento.** Comparar el mínimo de los candidatos finitos con el límite LEFM. Si el siguiente umbral está por encima del control actual, aumentar el control hasta el primer evento. Si está por debajo, **mantener el control actual** y resolver la evolución ya disparada: no disminuir $t$ para forzar $G=G_c$.

Para un episodio inestable, comparar explícitamente al menos dos reglas:

1. continuación local LEFM con pasos numéricos y control mantenido;
2. selección energética tipo PMTE-SC entre candidatos tensionalmente admisibles.

Son hipótesis de evolución diferentes. La primera parada descendente es una predicción cuasiestática de referencia, no una garantía de parada dinámica.

**Paso 6. Consolidar.** Añadir el segmento seleccionado a $\Gamma$, invalidar cachés dependientes de la geometría y repetir. El nombre o clave del ODB debe identificar la grieta actual: reutilizar el antiguo estado «sin grieta» daría una energía incremental incorrecta.

**Paso 7. Registrar.** Guardar en las salidas del programa: geometría y punta, ángulo, incremento, factor de control, reacción, $\overline G$, estimación de $G$, energía liberada, energía de fractura, estado de estabilidad, errores FE y motivo de parada. Distinguir los incrementos numéricos pequeños de los saltos finitos predichos.

### 5.3. Estimación de $G$ y coste

Una estimación directa para la dirección $\theta$ es:

\[
G_{\theta,1}\approx
\frac{\Pi_1(\Gamma)-\Pi_1(\Gamma\cup\delta\Gamma)}
{b\,\Delta a}.
\]

Conviene calcularla para varios $\Delta a/h$ y extrapolar sólo donde exista convergencia. Si el error absoluto de potencial es $\varepsilon$, la división por $\Delta a$ puede amplificar el ruido como $O(\varepsilon/\Delta a)$; llevar $\Delta a$ a cero con malla fija no es necesariamente mejor.

Opciones de contraste:

- VCCT, si la configuración y versión permiten una evaluación comparable.
- Apertura o desplazamientos cerca de la punta y ajuste de $K_I,K_{II}$, con cautela por la ausencia de enriquecimiento singular en XFEM propagante 2D.
- Un modelo FEM convencional con punta y malla adaptadas para obtener integrales de contorno.
- Soluciones analíticas de los casos de validación.

El coste es aproximadamente una resolución del estado actual más **una por candidato**. Por ejemplo, 7 ángulos y 10 longitudes suponen hasta 70 resoluciones por estado, antes de refinamientos. Se pueden reutilizar soluciones y paralelizar si las licencias lo permiten. No se han medido tiempos.

Debe detenerse o marcarse el cálculo ante: fallo FE, energía no convergida o de signo incompatible, intersección con frontera, ligamento agotado, cierre no modelado, candidatos geométricamente inválidos o falta de convergencia al refinar.

---

## 6. Opción C: recursos Python y otros códigos

Las fechas indican el **último commit observado**, no una garantía de mantenimiento futuro.

| Recurso | Estado y adecuación |
|---|---|
| [FEniCSx/DOLFINx](https://github.com/FEniCS/dolfinx) | LGPL-3.0; commit `e7d9bd368bd5`, 2026-12-04. Entorno FE general potente, pero separado de Abaqus y con dependencias nativas. No es un propagador CC listo para integrar. |
| [newfrac/fenicsx-fracture](https://github.com/newfrac/fenicsx-fracture) | MIT; `8dafaf1176e8`, 2026-10-05. Incluye un ejemplo real de **CC de nucleación**, no un propagador CC general: `newfrac/fenicsx-fracture:notebooks/coupled-criterion/cc_solver.py:6-20`. Su entorno requiere DOLFINx, SciPy, Gmsh y otras dependencias: `newfrac/fenicsx-fracture:fenicsx-fracture.yml:10-24`. Útil como referencia externa. |
| [scikit-fem](https://github.com/kinnala/scikit-fem) | BSD-3; `6222f3e28b51`, 2026-12-01. Ensamblador FE general; la revisión actual exige Python 3.11+ y SciPy: `kinnala/scikit-fem:pyproject.toml:5-24`. No implementa por sí solo el CC. |
| [CrackPy, DLR](https://github.com/dlr-wf/crackpy) | MIT; `f5178fd4248a`, 2026-09-25, asociado a la versión 1.4.0. Postprocesa grietas y campos, incluidos datos DIC; no es un solver CC. La versión observada exige Python 3.12+ y dependencias como SciPy y PyTorch: `dlr-wf/crackpy:pyproject.toml:15-35`. Sólo sería viable como postproceso externo. |
| [fracture-lab](https://github.com/aiden-azarnoush/fracture-lab) | MIT; `88a0bb35c7be`, 2026-09-19. Prototipo educativo XFEM escalar de **modo III**, no modos I/II ni CC: `aiden-azarnoush/fracture-lab:python/xfem.py:1-7`, `:292-341`. No es una solución reutilizable directamente para este TFM. |
| [Gmsh](https://gmsh.info/) | GPL; versión estable observada 4.15.2, 2026-03-24. Generador de mallas y geometría, no solver ni ley de propagación. Útil para una referencia independiente con remallado, fuera de la premisa principal. |

Los códigos comerciales también sirven de comparación, pero no son alternativas abiertas:

- [FRANC3D](https://fracanalysis.com/software.html): versión observada 9.2.2; API Python, interfaz Abaqus y remallado automático. Orientado a 3D y requiere licencia.
- [Zencrack](https://zentech.co.uk/software/zencrack/f-e-interfaces/abaqus): interfaz mediante archivos Abaqus y actualización de malla para crecimiento; requiere licencia.
- [Morfeo/Crack](https://www.siemens.com/en-us/products/siemens-industry-software-morfeo-by-cenaero/): XFEM comercial centrado, entre otras aplicaciones, en propagación 3D por fatiga.

PyMAPDL corresponde a otro solver y no resuelve la integración con Abaqus. Los paquetes de fatiga no sustituyen una ley de avance monotónico frágil. **Conclusión:** bajo la restricción de biblioteca estándar y NumPy en Abaqus Python 2.7/3.10, la opción más coherente es programar el bucle propio y usar las demás herramientas externamente.

---

## 7. Casos de validación

| Caso | Qué comprobar | Referencia |
|---|---|---|
| **Grieta central en placa infinita** | Energía, $K_I$, escalado con carga y longitud; para grieta total $2a$, $K_I=\sigma\sqrt{\pi a}$ y $G=\pi\sigma^2a/E'$. Si crecen ambas puntas, contabilizar ambas superficies nuevas. | Griffith [16]; Tada, Paris e Irwin [40]. |
| **Grieta de borde** | Efectos de dimensión finita, extracción de energía y convergencia; usar exactamente la geometría y corrección de referencia. | Manual [40]. |
| **Grieta radial desde taladro** | Continuidad entre iniciación y crecimiento, $G(a)$, posible inestabilidad y parada. Reproducir número de grietas, tamaño de placa y biaxialidad de la solución elegida. | Bowie [38], Newman [39], Sapora y Cornetti [3]. |
| **DCB** | Crecimiento estable bajo desplazamiento y diferencia con control en fuerza; comparar compliance, reacción y $G$. | Kanninen [41]. |
| **Grieta inclinada en placa** | Modo mixto, signo de $K_{II}$ y ángulo de quiebro MTS; comparar sólo bajo las hipótesis de la fórmula. | Erdogan y Sih [19], Amestoy y Leblond [25], manual [40]. |
| **Viga entallada con carga excéntrica o placa con agujeros** | Trayectoria curva, sensibilidad a la malla, ángulo y paso. | FRANC2D y esquema de Bittencourt et al. [27]. **El plano y conjunto experimental concreto deben recuperarse antes de fijar el benchmark; no se han verificado aquí.** |
| **Probeta compacta** | $K$ o compliance, reacción–desplazamiento y cercanía al ligamento remanente; mantener condiciones de validez LEFM. | Manual [40]. |

Para un DCB ideal con dos brazos de espesor $h$, anchura $b$, módulo de flexión $E_b$, fuerza $P$ en cada brazo y apertura relativa $\delta$:

\[
C(a)=\frac{\delta}{P}=\frac{8a^3}{E_b b h^3},
\qquad
G_P=\frac{P^2}{2b}\frac{dC}{da}.
\]

A desplazamiento fijo:

\[
G_\delta=\frac{\delta^2}{2bC^2}\frac{dC}{da}
=\frac{3E_bh^3\delta^2}{16a^4}.
\]

Así, el modelo ideal predice $G$ decreciente con $a$ a apertura fija y creciente con $a$ a fuerza fija. Deben considerarse correcciones de empotramiento, cortante y dimensiones finitas [41].

En todos los casos, comparar **varias mallas, longitudes virtuales y orientaciones**, e informar tanto el error de $G$ como la trayectoria y la reacción. El resultado semianalítico $1,45$ del ejemplo del usuario debe tratarse como referencia **pendiente de reproducción**, no como validación ya conseguida.

---

## Comparación de opciones

| Opción | Base | Esfuerzo | Coste | Coherencia FFM | Riesgo principal |
|---|---|---:|---:|---|---|
| **A: XFEM cohesivo Abaqus** | Daño y tracción–separación | Medio | Medio | Comparación, no equivalencia | Ley adicional y convergencia del salto. |
| **A: XFEM-VCCT Abaqus** | LEFM y energía crítica | Medio | Medio | Aproximación postiniciación LEFM | Estado inicial sobrecrítico y discretización. |
| **B: desarrollo propio** | CC incremental más límite LEFM | Alto | Alto: varios FE por paso | Alta, si se define la regla de evolución | Energía diferencial ruidosa y selección del salto. |
| **C: FEniCSx/scikit-fem** | FE general y código propio | Muy alto | Variable | Sólo tras implementar el modelo | Reescritura y dependencias externas. |
| **C: comerciales** | LEFM y herramientas específicas | Medio/alto | Licencia y cálculo | No se ha verificado CC nativo | Integración y restricciones 2D/sin remallado. |

**Alcance recomendado:** primero B para grieta recta y validaciones analíticas; después comparar con A. La búsqueda angular y PMTE-SC son extensiones valiosas, pero no deben impedir completar y validar el caso recto.

---

## Pseudocódigo propuesto

```text
Γ ← grieta de iniciación FFM
t ← tc
resolver estado unitario con Γ

mientras exista ligamento y el estado sea válido:
    estimar Gθ,1 mediante varias extensiones virtuales y comprobar convergencia
    construir candidatos finitos (Δa, θ)

    para cada candidato:
        calcular tensión mínima en el estado Γ
        resolver estado unitario con Γ + candidato
        calcular R1 y Ḡ1
        si tensión y energía son fiables:
            calcular tCC = max(tS, tE)
        si no:
            marcar candidato inadmisible o no convergido

    comparar el primer umbral finito con el límite LEFM admisible

    si el primer umbral es mayor que t:
        aumentar t hasta ese umbral

    si gobierna un avance infinitesimal estable:
        avanzar un paso NUMÉRICO pequeño sobre la rama G = Gc
        comprobar que el control físico pueda seguir esa rama
    si existe un salto finito o el estado está sobrecrítico:
        mantener t
        seleccionar una regla de evolución documentada:
            continuación local LEFM, o
            mínimo de energía entre candidatos admisibles
        no confundir ambas reglas con una predicción dinámica

    consolidar Γ y actualizar el estado de referencia
    registrar carga, reacción, trayectoria, energías y tolerancias
    detener si hay frontera, fallo FE, cierre o falta de convergencia
```

---

## Afirmaciones clave y confianza

| Afirmación | Confianza | Alcance |
|---|---|---|
| El CC compara tensión y energía para una extensión finita. | Alta | [1,2,42]. |
| Para una extensión abierta infinitesimal admisible, el CC puede recuperar Griffith. | Alta | Con singularidad y condiciones indicadas. |
| $G/G_c\simeq1,45$ en el ejemplo concreto. | **No verificada** | Estimación facilitada por el usuario. |
| Un cruce descendente $G=G_c$ garantiza la parada física. | Baja; **no afirmado** | Es candidato cuasiestático; puede haber inercia. |
| Abaqus XFEM 2D proporciona integral de contorno $J/K/T$. | No respaldado para la versión 2026 consultada | Comprobar versión concreta. |
| Mismos $\sigma_c,G_c$ hacen equivalentes CZM y CC. | Baja; **falso en general** | Depende de la ley y del problema [32–36]. |
| La rama histórica ya implementa toda la propagación CC. | Baja; **no respaldado** | Inspección estática del commit indicado; no se ejecutó. |
| La regla PMTE-SC propuesta reproduce necesariamente la parada dinámica. | Baja; **no afirmado** | Es una hipótesis de selección cuasiestática. |

---

## Bibliografía

**Estado:** `[V]` indica metadatos comprobados en Crossref, editorial, HAL o archivo institucional primario. No significa que se haya reproducido numéricamente el resultado.

1. `[V]` Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids*, 21, 61–72. <https://doi.org/10.1016/S0997-7538(01)01184-6>.
2. `[V]` Weißgraeber, P., Leguillon, D., Becker, W. (2016). “A review of Finite Fracture Mechanics: crack initiation at singular and non-singular stress raisers”. *Archive of Applied Mechanics*, 86, 375–401. <https://doi.org/10.1007/s00419-015-1091-7>.
3. `[V]` Sapora, A., Cornetti, P. (2018). “Crack onset and propagation stability from a circular hole under biaxial loading”. *International Journal of Fracture*, 214, 97–104. <https://doi.org/10.1007/s10704-018-0315-6>.
4. `[V]` Mantič, V. (2009). “Interface crack onset at a circular cylindrical inclusion under a remote transverse tension. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 46, 1287–1304. <https://doi.org/10.1016/j.ijsolstr.2008.10.036>.
5. `[V]` Mantič, V., García, I. G. (2012). “Crack onset and growth at the fibre–matrix interface under a remote biaxial transverse load. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 49, 2273–2290. <https://doi.org/10.1016/j.ijsolstr.2012.04.023>.
6. `[V]` García, I. G., Mantič, V., Blázquez, A., París, F. (2014). “Transverse crack onset and growth in cross-ply [0/90]s laminates under tension. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 51, 3844–3856. <https://doi.org/10.1016/j.ijsolstr.2014.06.015>.
7. `[V]` Leguillon, D., Martin, E., Ševeček, O., Bermejo, R. (2015). “Application of the coupled stress-energy criterion to predict the fracture behaviour of layered ceramics designed with internal compressive stresses”. *European Journal of Mechanics A/Solids*, 54, 94–104. <https://doi.org/10.1016/j.euromechsol.2015.06.008>.
8. `[V: ponencia, no artículo de revista]` Mantič, V. (2014). “Prediction of initiation and growth of cracks in composites. Coupled stress and energy criterion of the finite fracture mechanics”. ECCM16, Sevilla. <https://hal.science/hal-04770340>.
9. `[V]` Muñoz-Reja, M., Távara, L., Mantič, V., Cornetti, P. (2016). “Crack onset and propagation at fibre–matrix elastic interfaces under biaxial loading using finite fracture mechanics”. *Composites Part A*, 82, 267–278. <https://doi.org/10.1016/j.compositesa.2015.09.023>.
10. `[V]` Mantič, V., Távara, L., Blázquez, A., Graciani, E., París, F. (2015). “A linear elastic-brittle interface model: application for the onset and propagation of a fibre-matrix interface crack under biaxial transverse loads”. *International Journal of Fracture*, 195, 15–38. <https://doi.org/10.1007/s10704-015-0043-0>.
11. `[V]` Muñoz-Reja, M., Mantič, V., Távara, L. (2022). “Comparative analytical study of the coupled criterion and the principle of minimum total energy with stress condition applied to linear elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 119, 103274. <https://doi.org/10.1016/j.tafmec.2022.103274>.
12. `[V]` Weißgraeber, P., Hell, S., Becker, W. (2016). “Crack nucleation in negative geometries”. *Engineering Fracture Mechanics*, 168, 93–104. <https://doi.org/10.1016/j.engfracmech.2016.02.045>.
13. `[V]` Francfort, G. A., Marigo, J.-J. (1998). “Revisiting brittle fracture as an energy minimization problem”. *Journal of the Mechanics and Physics of Solids*, 46, 1319–1342. <https://doi.org/10.1016/S0022-5096(98)00034-9>.
14. `[V]` Negri, M., Ortner, C. (2008). “Quasi-static crack propagation by Griffith’s criterion”. *Mathematical Models and Methods in Applied Sciences*, 18, 1895–1925. <https://doi.org/10.1142/S0218202508003236>.
15. `[V]` Larsen, C. J. (2010). “Epsilon-stable quasi-static brittle fracture evolution”. *Communications on Pure and Applied Mathematics*, 63, 630–654. <https://doi.org/10.1002/cpa.20300>.
16. `[V]` Griffith, A. A. (1921). “The phenomena of rupture and flow in solids”. *Philosophical Transactions of the Royal Society A*, 221, 163–198. <https://doi.org/10.1098/rsta.1921.0006>.
17. `[V]` Irwin, G. R. (1957). “Analysis of stresses and strains near the end of a crack traversing a plate”. *Journal of Applied Mechanics*, 24, 361–364. <https://doi.org/10.1115/1.4011547>.
18. `[NO VERIFICADA EN FUENTE PRIMARIA]` Bažant, Z. P., Cedolin, L. (2010). *Stability of Structures: Elastic, Inelastic, Fracture and Damage Theories*. World Scientific. Metadatos de edición contrastados en [catálogo de Stanford](https://searchworks.stanford.edu/view/9272456).
19. `[V]` Erdogan, F., Sih, G. C. (1963). “On the crack extension in plates under plane loading and transverse shear”. *Journal of Basic Engineering*, 85, 519–525. <https://doi.org/10.1115/1.3656897>. Las páginas 525–527 corresponden a discusión asociada.
20. `[V: paginación exacta no confirmada]` Hussain, M. A., Pu, S. L., Underwood, J. (1974). “Strain energy release rate for a crack under combined mode I and mode II”. *ASTM STP 560*, capítulo de 27 páginas según catálogo. <https://doi.org/10.1520/STP33130S>.
21. `[V]` Nuismer, R. J. (1975). “An energy release rate criterion for mixed mode fracture”. *International Journal of Fracture*, 11, 245–250. <https://doi.org/10.1007/BF00038891>.
22. `[V]` Gol’dstein, R. V., Salganik, R. L. (1974). “Brittle fracture of solids with arbitrary cracks”. *International Journal of Fracture*, 10, 507–523. <https://doi.org/10.1007/BF00155254>.
23. `[V]` Sih, G. C. (1974). “Strain-energy-density factor applied to mixed mode crack problems”. *International Journal of Fracture*, 10, 305–321. <https://doi.org/10.1007/BF00035493>.
24. `[V]` Cotterell, B., Rice, J. R. (1980). “Slightly curved or kinked cracks”. *International Journal of Fracture*, 16, 155–169. <https://doi.org/10.1007/BF00012619>.
25. `[V]` Amestoy, M., Leblond, J. B. (1992). “Crack paths in plane situations—II. Detailed form of the expansion of the stress intensity factors”. *International Journal of Solids and Structures*, 29, 465–501. <https://doi.org/10.1016/0020-7683%2892%2990210-K>.
26. `[V]` Wu, C.-H. (1978). “Fracture under combined loads by maximum-energy-release-rate criterion”. *Journal of Applied Mechanics*, 45, 553–558. <https://doi.org/10.1115/1.3424360>.
27. `[V]` Bittencourt, T. N., Wawrzynek, P. A., Ingraffea, A. R., Sousa, J. L. (1996). “Quasi-automatic simulation of crack propagation for 2D LEFM problems”. *Engineering Fracture Mechanics*, 55, 321–334. <https://doi.org/10.1016/0013-7944(95)00247-2>.
28. `[V]` Bouchard, P.-O., Bay, F., Chastel, Y. (2003). “Numerical modelling of crack propagation: Automatic remeshing and comparison of different criteria”. *Computer Methods in Applied Mechanics and Engineering*, 192, 3887–3908. <https://doi.org/10.1016/S0045-7825(03)00391-8>.
29. `[V]` Moës, N., Dolbow, J., Belytschko, T. (1999). “A finite element method for crack growth without remeshing”. *International Journal for Numerical Methods in Engineering*, 46, 131–150. <https://doi.org/10.1002/%28SICI%291097-0207%2819990910%2946%3A1%3C131%3A%3AAID-NME726%3E3.0.CO%3B2-J>.
30. `[V]` Stolarska, M., Chopp, D. L., Moës, N., Belytschko, T. (2001). “Modelling crack growth by level sets in the extended finite element method”. *International Journal for Numerical Methods in Engineering*, 51, 943–960. <https://doi.org/10.1002/nme.201>.
31. `[V]` Sukumar, N., Prévost, J.-H. (2003). “Modeling quasi-static crack growth with the extended finite element method. Part I: Computer implementation”. *International Journal of Solids and Structures*, 40, 7513–7537. <https://doi.org/10.1016/j.ijsolstr.2003.08.002>.
32. `[V]` García, I. G., Paggi, M., Mantič, V. (2014). “Fiber-size effects on the onset of fiber–matrix debonding under transverse tension: A comparison between cohesive zone and finite fracture mechanics models”. *Engineering Fracture Mechanics*, 115, 96–110. <https://doi.org/10.1016/j.engfracmech.2013.10.014>.
33. `[V]` Cornetti, P., Sapora, A., Carpinteri, A. (2016). “Short cracks and V-notches: Finite Fracture Mechanics vs. Cohesive Crack Model”. *Engineering Fracture Mechanics*, 168, 2–12. <https://doi.org/10.1016/j.engfracmech.2015.12.016>.
34. `[V]` Doitrand, A., Estevez, R., Leguillon, D. (2019). “Comparison between cohesive zone and coupled criterion modeling of crack initiation in rhombus hole specimens under quasi-static compression”. *Theoretical and Applied Fracture Mechanics*, 99, 51–59. <https://doi.org/10.1016/j.tafmec.2018.11.007>.
35. `[V]` Martin, E., Vandellos, T., Leguillon, D., Carrère, N. (2016). “Initiation of edge debonding: coupled criterion versus cohesive zone model”. *International Journal of Fracture*, 199, 157–168. <https://doi.org/10.1007/s10704-016-0101-2>.
36. `[V]` Henninger, C., Leguillon, D., Martin, E. (2007). “Crack initiation at a V-notch—comparison between a brittle fracture criterion and the Dugdale cohesive model”. *Comptes Rendus Mécanique*, 335, 388–393. <https://doi.org/10.1016/j.crme.2007.05.018>.
37. `[V]` Molnár, G., Doitrand, A., Estevez, R., Gravouil, A. (2020). “Toughness or strength? Regularization in phase-field fracture explained by the coupled criterion”. *Theoretical and Applied Fracture Mechanics*, 109, 102736. <https://doi.org/10.1016/j.tafmec.2020.102736>.
38. `[V]` Bowie, O. L. (1956). “Analysis of an infinite plate containing radial cracks originating at the boundary of an internal circular hole”. *Journal of Mathematics and Physics*, 35, 60–71. <https://doi.org/10.1002/sapm195635160>.
39. `[V: informe técnico]` Newman, J. C., Jr. (1971). *An improved method of collocation for the stress analysis of cracked plates with various shaped boundaries*. NASA TN D-6376. <https://ntrs.nasa.gov/citations/19710022830>.
40. `[V]` Tada, H., Paris, P. C., Irwin, G. R. (2000). *The Stress Analysis of Cracks Handbook*, 3.ª ed., ASME Press. <https://doi.org/10.1115/1.801535>.
41. `[V]` Kanninen, M. F. (1973). “An augmented double cantilever beam model for studying crack propagation and arrest”. *International Journal of Fracture*, 9, 83–92. <https://doi.org/10.1007/BF00035958>.
42. `[V]` Doitrand, A., Duminy, T., Girard, H., Chen, X. (2024). “A review of the coupled criterion”. *Journal of Theoretical, Computational and Applied Mechanics*, artículo electrónico. <https://doi.org/10.46298/jtcam.11072>.
43. `[V]` Doitrand, A., Martin, E., Leguillon, D. (2020). “Numerical implementation of the coupled criterion: Matched asymptotic and full finite element approaches”. *Finite Elements in Analysis and Design*, 168, 103344. <https://doi.org/10.1016/j.finel.2019.103344>.

**Nota de transparencia sobre el repositorio:** la consulta del grafo actualizó automáticamente el sello de caché `graphify-out/cache/last_query_stamp`, que después se restauró desde Git. No se había comprobado su estado previo exacto; por tanto, no puede descartarse que la restauración sobrescribiera un cambio anterior en ese sello.
