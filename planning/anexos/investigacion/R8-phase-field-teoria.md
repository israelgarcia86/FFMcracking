> **Dosier de investigación R8 — Phase field de fractura frágil: fundamentos y relación con la Mecánica de la Fractura Finita.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe: phase field y Mecánica de la Fractura Finita

## Resumen ejecutivo

El *phase field* de fractura representa una grieta mediante una banda continua de daño, cuya localización y evolución se obtienen a partir de un problema energético. A diferencia de la implementación actual descrita de FFMcracking, no necesita fijar previamente una trayectoria: puede producir caminos curvos, bifurcaciones y coalescencia. Esto lo convierte en un candidato para **proponer geometrías** que después se evalúen mediante el Criterio Acoplado (CC).

Existe un antecedente directo: Jiménez-Alfaro, Reinoso, Leguillon y Maurini [32, p. 560] sugieren utilizar primero phase field cuando el camino requerido por el CC no esté claro. Es una **propuesta de trabajo futuro**, no la demostración de un procedimiento completo de extracción y evaluación de trayectorias. Un antecedente relacionado anterior combina daño regularizado, seguimiento de grieta y CC [56].

La longitud de regularización $\ell$ no es, en los modelos AT1 y AT2 convencionales, un mero parámetro de malla: determina la resistencia homogénea junto con $E$ y $G_c$. Para el ejemplo facilitado, la calibración uniaxial ideal da $\ell_{\rm AT1}=2{,}143$ mm y $\ell_{\rm AT2}=0{,}603$ mm, frente a un radio de taladro de $1$ mm. Ninguna de las dos escalas es claramente pequeña respecto del concentrador; por tanto, la forma del daño y la carga merecen un estudio de sensibilidad.

La literatura muestra tanto concordancias como limitaciones. Molnár et al. [25] encuentran correspondencia entre phase field y CC en varios problemas, pero también cambios importantes del ángulo de inicio al variar conjuntamente resistencia y escala interna. Doitrand et al. [26] obtienen trayectorias finales similares para dos variantes calibradas, aunque con bandas de daño distintas. **La robustez de una trayectoria frente a $\ell$ es una hipótesis contrastable, no una garantía general.**

Finalmente, la convergencia $\Gamma$ de energías regularizadas hacia Griffith no demuestra por sí sola que la nucleación, la trayectoria evolutiva o la solución numérica sean únicas o físicamente correctas. La elección de descomposición tracción-compresión, la irreversibilidad, la malla y la definición de “inicio” importan tanto como el modelo empleado.

> **Alcance.** Se presenta el informe directamente. No se modificaron archivos del repositorio ni se ejecutaron Abaqus o tests. La longitud de salto de $2{,}03$ mm es un dato proporcionado para el proyecto, no un resultado recalculado aquí.

---

# 1. Fundamentos variacionales

## 1.1. De Griffith a un problema de minimización

Sea $\Omega$ el sólido y $\Gamma$ una superficie de grieta. En elasticidad frágil, una formulación esquemática de Griffith es

$$
\Pi(u,\Gamma)
=
\int_{\Omega\setminus\Gamma}
\psi_0\!\left(\varepsilon(u)\right)\,{\rm d}\Omega
+G_c\,\mathcal H^{n-1}(\Gamma)
-W_{\rm ext}(u).
$$

El primer término es energía elástica; el segundo, coste de crear superficie de fractura; y el tercero representa el trabajo externo. Para espesor unitario en 2D, $\mathcal H^1(\Gamma)$ es la longitud de grieta. Francfort y Marigo [1] formulan la evolución como una sucesión de problemas energéticos con irreversibilidad: la grieta existente no puede desaparecer.

La ventaja conceptual es que **la geometría de $\Gamma$ es una incógnita**. La dificultad es que el dominio admisible incluye discontinuidades y cambios de topología. Ambrosio y Tortorelli [2] desarrollaron una aproximación elíptica de funcionales con discontinuidades, después aplicada a fractura por Bourdin, Francfort y Marigo [3,4].

La convergencia $\Gamma$, bajo hipótesis apropiadas, conecta las energías regularizadas con la energía de fractura nítida. Es un resultado sobre funcionales y sus minimizadores en condiciones concretas: **no garantiza** por sí mismo unicidad de la evolución, selección de ramas metaestables, convergencia de un algoritmo escalonado ni una superficie de resistencia multiaxial realista.

## 1.2. Energía regularizada

Tomamos $d=0$ para material intacto y $d=1$ para material completamente dañado. Una familia habitual es

$$
\boxed{
\Pi_\ell(u,d)=
\int_\Omega
\left[g(d)\psi_0^+(\varepsilon(u))+\psi_0^-(\varepsilon(u))\right]
{\rm d}\Omega
+\frac{G_c}{c_w}
\int_\Omega
\left[\frac{w(d)}{\ell}+\ell|\nabla d|^2\right]{\rm d}\Omega
-W_{\rm ext}(u)
}
$$

con

$$
c_w=4\int_0^1\sqrt{w(s)}\,{\rm d}s.
$$

La función $w$ gobierna la densidad de fractura y $g$ degrada la energía elástica. Se usa frecuentemente $g(d)=(1-d)^2$; para evitar una rigidez exactamente nula puede emplearse $g(d)=(1-\kappa)(1-d)^2+\kappa$, con $\kappa\ll1$. Las fórmulas críticas siguientes suponen $\kappa=0$.

Esta formulación puede interpretarse como **daño de gradiente**: el coste de $|\nabla d|^2$ penaliza la localización infinitamente estrecha y crea una escala interna [5,6]. La conexión no significa que todo modelo de daño no local sea equivalente a AT1 o AT2.

## 1.3. AT1 y AT2

Para una grieta recta, completamente desarrollada y aislada, en ausencia de carga, los perfiles ideales transversales son:

| Modelo | $w(d)$ | $c_w$ | Perfil ideal $d(x)$ | Anchura |
|---|---:|---:|---|---|
| AT1 | $d$ | $8/3$ | $\left(1-\dfrac{|x|}{2\ell}\right)_+^2$ | Soporte finito $4\ell$ |
| AT2 | $d^2$ | $2$ | $e^{-|x|/\ell}$ | Soporte infinito; anchura a semialtura $2\ell\ln2$ |

Los perfiles y constantes dependen de la convención adoptada [5,17,26]. No deben confundirse con el campo real anterior al pico en un taladro curvo. En AT2, por ejemplo, la anchura de la zona con $d\ge0{,}05$ sería $2\ell\ln20$ para ese perfil ideal.

## 1.4. Irreversibilidad y ecuaciones

En pasos de carga se impone

$$
0\le d_n\le d_{n+1}\le1.
$$

Para equilibrio mecánico y sin entrar en las condiciones de contorno,

$$
\nabla\!\cdot\boldsymbol\sigma+\boldsymbol b=0,
\qquad
\boldsymbol\sigma=
g(d)\frac{\partial\psi_0^+}{\partial\boldsymbol\varepsilon}
+\frac{\partial\psi_0^-}{\partial\boldsymbol\varepsilon}.
$$

La derivada de la energía respecto al daño, en el interior, es

$$
Y=g'(d)\psi_0^+
+\frac{G_c}{c_w}
\left[\frac{w'(d)}{\ell}-2\ell\Delta d\right].
$$

Con la convención de signos anterior, y lejos de la cota superior $d=1$, las condiciones de Kuhn–Tucker son

$$
Y\ge0,\qquad \dot d\ge0,\qquad Y\dot d=0.
$$

Las cotas y la irreversibilidad requieren una desigualdad variacional o multiplicadores adicionales. Las soluciones pueden depender de si se busca un mínimo global, uno local o una rama seleccionada mediante minimización alternada [4–6].

---

# 2. Formulaciones de ingeniería

## 2.1. Tracción y compresión

Degradar indiscriminadamente toda la energía elástica puede favorecer daño bajo compresión. Para evitarlo se divide $\psi_0=\psi_0^++\psi_0^-$ y se degrada preferentemente la parte activa.

En la separación volumétrico-desviadora de Amor, Marigo y Maurini [7], escrita en 3D antes de la reducción a 2D,

$$
\psi_0^+
=\frac K2\langle{\rm tr}\varepsilon\rangle_+^2
+\mu\,\varepsilon_{\rm dev}:\varepsilon_{\rm dev},
\qquad
\psi_0^-=\frac K2\langle{\rm tr}\varepsilon\rangle_-^2.
$$

La parte desviadora sigue contribuyendo a $\psi^+$: por ello, esta elección puede activar daño incluso en ciertos estados predominantemente compresivos. Miehe et al. [8,9] proponen una separación espectral basada en deformaciones principales; las formulaciones de material sin tracción representan otra familia [11,51].

Estas elecciones cambian la **superficie de resistencia implícita**, no solo la convergencia numérica. Pueden alterar qué zona inicia y en qué dirección se localiza el daño. De Lorenzis y Maurini [12] y Vicentini et al. [13] estudian precisamente la nucleación multiaxial; estos últimos encuentran limitaciones en separaciones habituales y proponen una variante más flexible. Ajustar la tracción uniaxial no garantiza, por tanto, una predicción correcta bajo cortante o compresión.

## 2.2. Irreversibilidad y solución

Miehe et al. [9] introducen el campo de historia

$$
H(\boldsymbol x,t)=\max_{\tau\le t}\psi_0^+(\boldsymbol x,\tau)
$$

para impedir la recuperación del campo impulsor. Es una simplificación útil, pero no debe identificarse automáticamente con la desigualdad variacional original para todas las funciones $w$, $g$ y trayectorias de carga. Barki et al. [63] comparan explícitamente ambas formulaciones.

En la **minimización alternada** se resuelve sucesivamente desplazamiento con daño fijo y daño con desplazamiento fijo. Es modular, pero puede seguir mínimos locales y ser sensible al incremento de carga. La solución **monolítica** trata ambos campos conjuntamente; métodos cuasi-Newton como BFGS mejoran la robustez en problemas estudiados, sin eliminar la no convexidad [14,15]. La extensión dinámica requiere inercia y tratamiento temporal apropiado [10,41].

## 2.3. Resolución espacial

La banda de daño debe resolverse con varios elementos. Un punto de partida frecuente es $h\lesssim\ell/5$, seguido de un estudio de convergencia de carga, energía y trayectoria. No es un umbral universal.

Para una discretización y estimación concretas, Tanné et al. [17, p. 82] expresan la tenacidad efectiva numérica como

$$
G_{c,h}\simeq G_c\left(1+\frac{h}{c_w\ell}\right).
$$

Con $h=\ell/5$, esta estimación da aproximadamente $+7{,}5\,\%$ para AT1 y $+10\,\%$ para AT2. **No es una corrección exacta universal**: dependen el tipo de elemento, cuadratura, orientación, geometría y representación de la grieta. Refinar $h$ con $\ell$ fija estudia el error numérico; variar $\ell$ en AT1/AT2 modifica además la resistencia implícita. Mandal et al. [43] muestran sensibilidad tanto a la escala como al sesgo de malla.

---

# 3. Nucleación y significado de $\ell$

## 3.1. Resistencia homogénea uniaxial

Para una barra 1D homogénea, con $g=(1-d)^2$, sin rigidez residual y con las convenciones anteriores, las expresiones son [5,17,53]:

$$
\boxed{\sigma_{\rm AT1}
=\sqrt{\frac{3EG_c}{8\ell}}}
\qquad\text{y}\qquad
\boxed{\sigma_{\rm AT2}^{\rm pico}
=\frac9{16}\sqrt{\frac{EG_c}{3\ell}}
=\sqrt{\frac{27EG_c}{256\ell}}}.
$$

En AT1 existe un umbral elástico sin daño. Se obtiene de $Y(0)=0$: $\psi_0=3G_c/(16\ell)$ y, en 1D, $\psi_0=\sigma^2/(2E)$.

En AT2, en cambio, el daño homogéneo es no nulo para cualquier carga positiva:

$$
d=\frac{E\varepsilon^2}{E\varepsilon^2+G_c/\ell}.
$$

El valor citado de $\sigma_{\rm AT2}$ es el **máximo de la curva homogénea**, alcanzado en $d=1/4$; no es un umbral de primer daño. Tampoco equivale necesariamente a la primera inestabilidad de una estructura heterogénea.

Si se define la longitud de Irwin

$$
L_{\rm ch}=\frac{EG_c}{\sigma_c^2},
$$

la calibración ideal es

$$
\ell_{\rm AT1}=\frac38L_{\rm ch},
\qquad
\ell_{\rm AT2}=\frac{27}{256}L_{\rm ch}.
$$

Estas relaciones no sustituyen una calibración multiaxial: Poisson, tensión o deformación plana, separación energética y definición del inicio pueden cambiar la respuesta. Cavuoto et al. [53, ecuación 17] subrayan estas limitaciones.

## 3.2. Cálculo para el taladro de referencia

Con $E=70\,000$ MPa, $G_c=0{,}4$ N/mm y $\sigma_c=70$ MPa,

$$
L_{\rm ch}=\frac{70\,000(0{,}4)}{70^2}=5{,}714\ {\rm mm}.
$$

| Magnitud | AT1 | AT2 |
|---|---:|---:|
| $\ell$ calibrada en 1D | $2{,}143$ mm | $0{,}603$ mm |
| $\ell/R$, con $R=1$ mm | $2{,}143$ | $0{,}603$ |
| $\ell/l_c$, con $l_c=2{,}03$ mm | $1{,}056$ | $0{,}297$ |
| Anchura ideal indicada | $4\ell=8{,}57$ mm | $d\ge0{,}05$: $3{,}61$ mm |

Estas anchuras son órdenes de magnitud para perfiles ideales de grieta desarrollada, **no predicciones del daño real alrededor del taladro**. La advertencia relevante es que $\ell/R$ no es pequeña en ninguno de los dos casos. Tampoco hay razón para identificar $l_c$ del CC con $\ell$ o con la anchura de la banda.

## 3.3. Qué puede y qué no puede afirmarse sobre nucleación

Tanné et al. [17] encuentran que modelos variacionales de daño de gradiente reproducen transiciones entre comportamiento dominado por resistencia y por tenacidad para determinadas entallas en U y V, y los contrastan con experimentos. Nguyen et al. [16] también estudian calibración y validación experimental.

La crítica de Kumar et al. [18,19] y Lopez-Pamies et al. [20] es más general: en los modelos clásicos, la forma de la superficie multiaxial de resistencia queda restringida por la energía elástica, la degradación y su descomposición; no puede elegirse libremente como propiedad material independiente. Es compatible afirmar que un modelo ajuste satisfactoriamente **casos concretos** y que no represente **cualquier** superficie de resistencia.

Un ejemplo ilustra que la selección evolutiva importa. Para una barra ideal de longitud $L$, bajo desplazamiento impuesto, comparar el estado intacto con un competidor completamente partido da aproximadamente

$$
\sigma_{\rm Griffith,global}=\sqrt{\frac{2EG_c}{L}},
$$

que depende del tamaño de la barra. Una solución local, una rama metaestable o un modelo con resistencia explícita pueden iniciar de otro modo. La convergencia de energías no elimina esta cuestión de selección.

Existen formulaciones phase-field ampliadas que incorporan información de resistencia adicional [18,19,65]. El trabajo de Kumar y Lopez-Pamies [64] trata elastómeros autocicatrizantes y grandes deformaciones: es pertinente para el debate general, pero no debe trasladarse sin modificaciones al sólido elástico lineal del TFM. No se ha identificado una réplica formal directa al artículo [20]; [12,13,25,26] constituyen discusión y desarrollos relacionados, no una refutación formal.

## 3.4. PF-CZM y resistencia separada de la regularización

Los modelos cohesivos de phase field modifican la degradación para conservar resistencia y ley de ablandamiento al cambiar la escala de regularización [21–23,54,60]. Una realización ilustrativa es

$$
w(d)=2d-d^2,\quad c_w=\pi,\quad
g(d)=\frac{(1-d)^2}{(1-d)^2+A(2d-d^2)},
\qquad
A=\frac{2EG_c}{\pi\ell\sigma_t^2}.
$$

Aquí $g'(0)=-2A$ y $w'(0)=2$; sustituyendo en $Y(0)=0$ se obtiene $\sigma_t$. Esta derivación corresponde a la variante y condiciones 1D indicadas, no a todas las formulaciones PF-CZM. La ley cohesiva buscada y la irreversibilidad imponen restricciones adicionales sobre funciones y parámetros [54].

A diferencia del límite Griffith de los AT clásicos, una regularización cohesiva adecuada puede tender a una ley de tracción-separación con resistencia finita. “Insensible a la longitud” significa insensibilidad demostrada bajo determinadas hipótesis y rangos, no invariancia universal de cualquier cálculo [22,23,43,60].

---

# 4. Relación entre phase field y Criterio Acoplado

## 4.1. El CC para una familia candidata

Para una trayectoria candidata $\Gamma$ y una carga proporcional $t$, la formulación descrita para el proyecto busca simultáneamente:

1. que la tensión normal del **sólido sin grieta** alcance $\sigma_c$ a lo largo de la trayectoria;
2. que la liberación energética al insertar la grieta compense $G_c$ por la superficie creada.

Si los campos elásticos se han calculado para $t=1$ y la tensión normal es positiva en todo el camino,

$$
t_{\rm SC}(\Gamma)
=\frac{\sigma_c}{\displaystyle\min_{\boldsymbol x\in\Gamma}
\sigma_n^{(1)}(\boldsymbol x)}.
$$

Con $\Delta\Pi^{(1)}=\Pi_0^{(1)}-\Pi_\Gamma^{(1)}>0$, definida de forma coherente con el control de carga y el espesor,

$$
t_{\rm EC}(\Gamma)
=\sqrt{\frac{G_c\,\Delta A_\Gamma}{\Delta\Pi^{(1)}}},
\qquad
t_c=\min_{\Gamma\in\mathcal F}
\max\{t_{\rm SC}(\Gamma),t_{\rm EC}(\Gamma)\}.
$$

La formulación de Leguillon [24] utiliza una **grieta finita nítida**; $\mathcal F$ es la familia de geometrías consideradas. En el caso descrito de FFMcracking, esa familia se restringe actualmente a segmentos rectos con longitud variable.

## 4.2. Analogía, no identidad

Ambos enfoques combinan resistencia y tenacidad mediante una escala característica. Sin embargo:

- En el CC se postula un salto finito y se comprueban dos condiciones para cada candidata.
- En phase field se evoluciona un campo de daño; la banda puede localizarse, bifurcarse o interactuar con otras bandas.
- En el CC convencional, la tensión se evalúa en el estado sin grieta; en phase field el daño puede modificar progresivamente rigidez, tensiones y energía antes del pico.
- La regularización altera los campos próximos a una singularidad. Por ello, comparar solo fuerzas globales no demuestra que coincidan las liberaciones energéticas locales [25].

Molnár et al. [25] encuentran buena correspondencia en carga, topología y arresto para sus casos y observan cumplimiento de los dos criterios en su análisis. Esto **no prueba una equivalencia matemática universal**. El estudio de Doitrand y Molnár [29] es diferente: introduce una zona de proceso inicial regularizada en una construcción CC para una entalla en V; con ella disminuye la liberación incremental y aumenta el factor generalizado crítico respecto al caso sin zona.

## 4.3. Consecuencia para una propuesta PF→CC

Si phase field proporciona una subfamilia $\mathcal F_{\rm PF}$, el CC puede evaluar cada forma y longitud, pero el resultado sigue condicionado por dicha familia. Matemáticamente, si $\mathcal F_{\rm PF}\subseteq\mathcal F$,

$$
\min_{\Gamma\in\mathcal F_{\rm PF}}t_c(\Gamma)
\ge
\min_{\Gamma\in\mathcal F}t_c(\Gamma).
$$

Es una cota respecto al **mínimo matemático de la familia completa**, no una cota garantizada del experimento. Si se incluyen además los segmentos rectos anteriores y se conserva la misma evaluación, ampliar la familia no puede aumentar el mínimo CC calculado.

La hipótesis central es que la trayectoria de daño propuesta sea suficientemente representativa del salto nítido. Deben distinguirse el estado previo al pico, el primer estado posterior a una inestabilidad y la trayectoria propagada: extraer una grieta ya larga puede incorporar información posterior al inicio que el CC pretende predecir.

---

# 5. Predicción de forma y trayectoria

## 5.1. Evidencia favorable y sensibilidad

Hay evidencia favorable en configuraciones determinadas:

- Doitrand et al. [26, p. 6] obtienen caminos finales de AT1 y AT2 casi superpuestos en su ejemplo de taladro cuadrado, aunque AT1 presenta una zona dañada más extensa. Su formulación adapta localmente la longitud a resistencia y estado tensional; no es una demostración de invariancia para cualquier $\ell$ fija.
- Abaza et al. [30] comparan phase field y CC para cerámicas con entalla en V y grieta embotada por una cavidad; describen buena concordancia para los casos estudiados, pero la calibración dependió de la geometría local.
- Cavuoto et al. [53] comparan AT1 y AT2 con experimentos fotoelásticos en PMMA con entallas y agujeros. Reproducen trayectorias curvas, atracción hacia huecos y, en las configuraciones estudiadas, arrestos y nucleación secundaria. Para ajustar cargas, AT2 precisó valores de $\ell$ mayores que su estimación uniaxial inicial.

También hay contraejemplos importantes. En cortante modo II, Molnár et al. [25, pp. 10 y 14] informan de una transición del ángulo de inicio de aproximadamente $73$–$74^\circ$ a $45^\circ$ al cambiar resistencia y escala interna. Esto no es un barrido de $\ell$ manteniendo necesariamente todas las propiedades físicas independientes. En modo III, Molnár, Doitrand y Lazarus [28] relacionan forma y espaciamiento de facetas con escala interna y coeficiente de Poisson. Mandal et al. [43] muestran que una escala grande puede afectar simultáneamente carga y camino.

**Conclusión:** $\ell/R\ll1$ puede ser una hipótesis razonable para buscar menor influencia geométrica, especialmente lejos de bifurcaciones, pero no existe aquí una cota universal verificada. En AT1/AT2, reducir $\ell$ sin cambiar la ley aumenta la resistencia; PF-CZM permite estudiar con mayor claridad la sensibilidad numérica manteniendo parámetros cohesivos fijados.

## 5.2. Casos de referencia

Una secuencia de validación puede incluir:

1. **Entalla a tracción y a cortante:** separación de modos, dirección inicial y comparación entre splits [8,9,25].
2. **Entalla y taladro; flexión asimétrica:** desviación, atracción y arresto; los experimentos de Cavuoto et al. [53] son especialmente pertinentes.
3. **Panel en L:** geometría propuesta para contrastar trayectoria curva y sensibilidad de malla; requiere seleccionar una referencia experimental concreta antes de afirmar validación.
4. **Placas con varios taladros**, en la línea de los problemas LEFM de Bittencourt et al. [49]; [53] ofrece una comparación experimental específica con phase field.
5. **Kalthoff y ramificación dinámica:** útiles como pruebas avanzadas, pero no equivalentes al inicio cuasiestático del CC [10,41].

Una grieta difusa no proporciona automáticamente una línea nítida única. El contorno de un umbral de $d$ y una línea de máximos pueden diferir, especialmente en bandas anchas o bifurcadas. Existen métodos específicos de identificación de camino [66]; la sensibilidad al procedimiento de extracción forma parte de la incertidumbre.

## 5.3. Comparación con criterios LEFM

Para una grieta preexistente bajo modo mixto, el criterio de máxima tensión circunferencial puede escribirse, con una convención habitual y $K_I>0$,

$$
\theta_0=
2\arctan\!\left(
\frac{K_I-\sqrt{K_I^2+8K_{II}^2}}{4K_{II}}
\right),
\qquad
\theta_0\sim-2K_{II}/K_I
\quad(K_{II}\to0).
$$

El criterio de simetría local busca $K_{II}$ nulo en la punta propagada [48,59]. Ambos son comparaciones útiles para grietas con punta singular; **no se aplican sin reservas al inicio desde un taladro liso sin grieta previa**.

---

# 6. Alternativas para liberar la forma

- **Isocontornos tensionales.** Doitrand y Leguillon [44] utilizan contornos de tensión para construir una geometría de iniciación en una interfaz tridimensional. Es un precedente de candidatos guiados por tensión, no una garantía para cualquier grieta curva 2D.
- **Trayectorias principales.** En modo I ideal, la normal de la grieta puede aproximarse por la dirección de máxima tensión principal; en 2D, la tangente es ortogonal a ella. Es una heurística: el campo cambia al introducir la grieta y puede ser inadecuada en modo mixto.
- **Daño regularizado más CC.** Li et al. [56] calculan primero daño continuo y usan seguimiento de grieta y CC para la transición a una discontinuidad. Es un antecedente directo de liberar la trayectoria sin adoptar exactamente el acoplamiento PF→CC propuesto.
- **Optimización de forma.** Puede parametrizarse la grieta y minimizar una función energética o, como propuesta, la carga CC sujeta a restricciones. Suchan et al. [57] estudian optimización de forma frente a phase field para propagación anisótropa; no es una demostración de optimización CC.
- **Level sets y *thick level set*.** Los level sets representan implícitamente superficies y frentes, pero necesitan una ley que determine su avance [58]. Zghal et al. [55] comparan daño *thick level set* con CC en cavidades y entallas, con buena concordancia bajo las condiciones estudiadas.
- **Eigenfracture/eigenerosion.** Representan fractura mediante relajación o eliminación regularizada de material y pueden generar topología sin fijar una grieta nítida [45,46]. Su regularización y discretización también requieren validación.
- **Daño no local y peridinámica.** Los modelos de daño de gradiente son parientes conceptuales de phase field [5,6]. La peridinámica representa interacciones no locales y admite discontinuidades [47], pero requiere calibración de horizonte y ley de rotura; ninguna alternativa satisface automáticamente el CC.

---

# 7. Síntesis y propuestas de hipótesis

## 7.1. Comparación de modelos

| Modelo | Parámetros y escala | Camino y nucleación | Coste y observaciones |
|---|---|---|---|
| **FFM/CC** | $E,\nu,G_c,\sigma_c$; $L_{\rm ch}$ material | Inicio por salto finito; requiere buscar una familia candidata, singular o no singular | Cada candidata exige evaluar tensiones y energía; muchas formas pueden encarecerlo |
| **AT1** | $E,\nu,G_c,\ell$; resistencia 1D implícita | Camino libre difuso; umbral homogéneo elástico | Refinamiento alrededor de $\ell$; resultado depende de split y selección evolutiva |
| **AT2** | Los mismos; resistencia de pico implícita | Camino libre; daño homogéneo desde carga positiva | Primer daño y pico estructural no son el mismo evento |
| **PF-CZM** | $E,\nu,G_c,\sigma_t$, ley cohesiva y $\ell$ | Camino libre; resistencia separable de regularización bajo condiciones del modelo | Más parámetros y funciones; estudiar admisibilidad y malla |
| **CZM** | Elasticidad, resistencia, energía y forma de ablandamiento | Interfaz normalmente predefinida; existen inserciones dinámicas | Puede ser eficiente en interfaces conocidas; ley y camino influyen en la respuesta |

Todos pueden mostrar efecto de tamaño, pero no necesariamente la misma ley de escala ni la misma longitud inicial. Para grietas largas, una comparación debe recuperar el régimen de tenacidad apropiado; para concentradores pequeños, la resistencia y su representación son determinantes [17,25,38–40,50].

## 7.2. Hipótesis de trabajo

1. **Pertinencia geométrica — respaldo medio.** Un campo phase field puede proponer caminos curvos plausibles para el CC [26,32,53]; la correspondencia con el salto inicial debe demostrarse caso por caso.
2. **Robustez para $\ell/R$ pequeña — respaldo limitado.** Es plausible lejos de bifurcaciones, pero no hay garantía general ni umbral universal [25,28,43].
3. **Calibración transferible — por demostrar.** Una $\ell$ ajustada en tracción uniaxial podría no transferirse a una entalla singular, un taladro y un estado mixto [26,30,53].
4. **Independencia de discretización — verificable.** A $\ell$ y propiedades fijas, refinar $h$, incrementos de carga y tolerancias hasta estabilizar carga, energía y forma [17,43].
5. **Definición de inicio — imprescindible.** Comparar pico de fuerza, pérdida de rigidez y aparición de daño localizado; no equiparar primer $d>0$ en AT2 con nucleación de grieta.
6. **Comparabilidad energética — imprescindible.** No mezclar inadvertidamente el estado virgen del CC con energía ya disipada por daño. Un CC para un estado previamente dañado es otra formulación y debe definirse como tal [29,56].
7. **Validación progresiva.** Primero el taladro simétrico y su segmento recto de referencia; después geometrías capaces de producir curvatura o competición entre caminos. Un caso rectilíneo por simetría, por sí solo, no valida la predicción de formas generales.

---

# Tabla de fórmulas clave

Todas las expresiones de resistencia son para la barra homogénea 1D indicada y $\kappa=0$.

| Modelo | $w(d)$ | $c_w$ | Resistencia o umbral | Relación de escala | Fuente |
|---|---:|---:|---|---|---|
| AT1 | $d$ | $8/3$ | $\sqrt{3EG_c/(8\ell)}$ | $\ell=(3/8)L_{\rm ch}$ | [5,17,53] |
| AT2 | $d^2$ | $2$ | Pico: $\frac9{16}\sqrt{EG_c/(3\ell)}$ | $\ell=(27/256)L_{\rm ch}$ | [17,53] |
| PF-CZM, ejemplo | $2d-d^2$ | $\pi$ | Umbral $\sigma_t$ ajustado mediante $A$ | $A=2L_{\rm ch}/(\pi\ell)$; $\ell$ no queda fijada por $\sigma_t$ | [21,22,54] |
| CC | No aplica | No aplica | Resistencia explícita $\sigma_c$ y tenacidad $G_c$ | $L_{\rm ch}=EG_c/\sigma_c^2$; el salto se optimiza | [24] |

---

# Tabla de trabajos comparativos o relacionados

**ND:** detalle no comprobado en las fuentes accesibles; no significa que el artículo no lo contenga.

| Trabajo y problema | Calibración / comparación | Carga y forma o longitud |
|---|---|---|
| **Molnár et al. 2020 [25]**: tracción, cortante y arresto | PF clásico frente a CC; relación entre resistencia y $\ell$ | Buena correspondencia en casos estudiados; ángulo de modo II cambia con resistencia/escala; se compara arresto |
| **Doitrand et al. 2023 [26]**: grieta y taladro cuadrado | AT1/AT2 “length-free”, con $G_c,\sigma_c$, Poisson y estado local | Cargas próximas al CC y caminos AT1/AT2 similares en el ejemplo; AT1 más difuso |
| **Molnár et al. 2022 [27]** | Daño lineal de gradiente, irreversibilidad mediante multiplicadores; validación frente a LEFM | Estudio de consistencia y referencias; no se presenta aquí como comparación directa universal PF–CC |
| **Molnár et al. 2024 [28]**: modo III | PF y CC, escala interna y propiedades materiales | Espaciamiento y forma de facetas dependen de escala y Poisson; no extrapolar sin más a modo I 2D |
| **Doitrand y Molnár 2026 [29]**: entalla en V | CC con zona inicial regularizada; calibración detallada ND | La zona atenúa singularidad y reduce liberación incremental; aumenta factor crítico de inicio |
| **Abaza et al. 2022 [30]**: cerámicas porosas | PF frente a CC, entalla en V y grieta embotada | Buena concordancia en casos estudiados; para una misma cerámica se citan ajustes de $\ell=0{,}020$ y $0{,}007$ mm para geometrías distintas [26, p. 2] |
| **Reinoso et al. 2017 [31]**: laminados con taladro | FFM y PF frente a experimentos; calibración detallada de $\ell$ ND | Error máximo FFM ≈11%; PF subestima en los casos informados, con desviaciones ≈1,6–10,4%; salto/forma comparable ND |
| **Jiménez-Alfaro et al. 2022 [32]**: microvoladizos entallados | CC y dos formulaciones PF AT1; $\ell$ ligada a longitud de Irwin | Tendencias semejantes; diferencias mayores entre formulaciones PF cuando $\ell$ se aproxima al tamaño de probeta. Proponen PF primero si el camino CC es desconocido |
| **Paggi y Reinoso 2017 [36]** | PF en volumen y CZM en interfaz preexistente; no es CC | Penetración, desviación y ramificación dependen de parámetros del volumen y de interfaz |
| **Guillén-Hernández et al. 2019–2020 [34,35]** | Micromecánica de compuestos; [34] combina PF y CZM | Ilustran interacción matriz/interfaz; no atribuirles automáticamente acoplamiento CC |
| **Quintanas-Corominas et al. [37,61]** | PF anisótropo y, en [37], PF+CZM | Referencias de fractura intralaminar y delaminación; no son comparación CC directa |
| **García et al. 2014; Cornetti et al. 2016; Doitrand et al. 2019 [38,39,50]** | CZM frente a FFM/CC | Pueden coincidir en ciertos tamaños, pero diferir en escalas pequeñas y según ley cohesiva; no implican identidad entre modelos |
| **Strobl et al. 2017 y Strobl–Seelig 2020 [40,62]** | Indentación hertziana mediante FFM y PF en trabajos distintos | Comparación contextual del mismo tipo de problema; no se atribuye al artículo PF una comparación directa no verificada |
| **Zghal et al. 2018 [55]** | *Thick level set* frente a CC | Buena concordancia en cavidades y entallas bajo condiciones del estudio; no es AT1/AT2 |

---

# Afirmaciones clave y confianza

| Afirmación | Confianza | Alcance |
|---|---|---|
| Las fórmulas AT1/AT2 de la tabla son correctas | **Alta** | Convenciones y barra homogénea indicadas |
| La calibración da $2{,}143$ y $0{,}603$ mm | **Alta** | Con los datos proporcionados y fórmula 1D |
| PF puede generar caminos sin predefinirlos | **Alta** | Dependen de modelo, solución y extracción |
| PF y CC son universalmente equivalentes | **No respaldada** | Hay concordancia en casos concretos, no identidad general |
| PF puede ser primer paso del CC | **Alta como antecedente** | Propuesta explícita en [32], no procedimiento completo demostrado allí |
| La trayectoria es independiente de $\ell$ | **Baja** | Hay ejemplos favorables y contraejemplos |
| $\ell/R\ll1$ garantiza una trayectoria correcta | **No respaldada** | Puede ayudar; no garantiza selección física ni elimina sensibilidad al split |
| Convergencia $\Gamma$ garantiza nucleación y evolución correctas | **No respaldada** | Es una afirmación más fuerte que el resultado energético |
| PF-CZM separa resistencia y escala | **Alta, condicionada** | Para variantes y rangos admisibles; no invariancia universal |

---

# Bibliografía verificada

**Estado:** **T** = texto original consultado; **R** = resumen o extracto original consultado; **M** = metadatos/DOI comprobados; **P** = prepublicación, sin revisión por pares comprobada. En varios registros se verificó la fecha de publicación en línea y la del volumen impreso; se cita normalmente el año del volumen.

1. **[M]** Francfort, G. A.; Marigo, J.-J. (1998). “Revisiting brittle fracture as an energy minimization problem”. *Journal of the Mechanics and Physics of Solids*, 46, 1319–1342. [DOI](https://doi.org/10.1016/S0022-5096(98)00034-9).
2. **[M]** Ambrosio, L.; Tortorelli, V. M. (1990). “Approximation of functionals depending on jumps by elliptic functionals via $\Gamma$-convergence”. *Communications on Pure and Applied Mathematics*, 43, 999–1036. [DOI](https://doi.org/10.1002/cpa.3160430805).
3. **[M]** Bourdin, B.; Francfort, G. A.; Marigo, J.-J. (2000). “Numerical experiments in revisited brittle fracture”. *JMPS*, 48, 797–826. [DOI](https://doi.org/10.1016/S0022-5096(99)00028-9).
4. **[M]** Bourdin, B.; Francfort, G. A.; Marigo, J.-J. (2008). “The Variational Approach to Fracture”. *Journal of Elasticity*, 91, 5–148. [DOI](https://doi.org/10.1007/s10659-007-9107-3).
5. **[M]** Pham, K.; Amor, H.; Marigo, J.-J.; Maurini, C. (2011). “Gradient Damage Models and Their Use to Approximate Brittle Fracture”. *International Journal of Damage Mechanics*, 20, 618–652. [DOI](https://doi.org/10.1177/1056789510386852).
6. **[M]** Marigo, J.-J.; Maurini, C.; Pham, K. (2016). “An overview of the modelling of fracture by gradient damage models”. *Meccanica*, 51, 3107–3128. [DOI](https://doi.org/10.1007/s11012-016-0538-4).
7. **[M]** Amor, H.; Marigo, J.-J.; Maurini, C. (2009). “Regularized formulation of the variational brittle fracture with unilateral contact: Numerical experiments”. *JMPS*, 57, 1209–1229. [DOI](https://doi.org/10.1016/j.jmps.2009.04.011).
8. **[M]** Miehe, C.; Welschinger, F.; Hofacker, M. (2010). “Thermodynamically consistent phase-field models of fracture”. *International Journal for Numerical Methods in Engineering*, 83, 1273–1311. [DOI](https://doi.org/10.1002/nme.2861).
9. **[M]** Miehe, C.; Hofacker, M.; Welschinger, F. (2010). “A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits”. *CMAME*, 199, 2765–2778. [DOI](https://doi.org/10.1016/j.cma.2010.04.011).
10. **[R]** Borden, M. J.; Verhoosel, C. V.; Scott, M. A.; Hughes, T. J. R.; Landis, C. M. (2012). “A phase-field description of dynamic brittle fracture”. *CMAME*, 217–220, 77–95. [DOI](https://doi.org/10.1016/j.cma.2012.01.008).
11. **[M]** Freddi, F.; Royer-Carfagni, G. (2010). “Regularized variational theories of fracture: A unified approach”. *JMPS*, 58, 1154–1174. [DOI](https://doi.org/10.1016/j.jmps.2010.02.010).
12. **[M]** De Lorenzis, L.; Maurini, C. (2022). “Nucleation under multi-axial loading in variational phase-field models of brittle fracture”. *International Journal of Fracture*, 237, 61–81. [DOI](https://doi.org/10.1007/s10704-021-00555-6).
13. **[T]** Vicentini, F.; Zolesi, C.; Carrara, P.; Maurini, C.; De Lorenzis, L. (2024). “On the energy decomposition in variational phase-field models for brittle fracture under multi-axial stress states”. *International Journal of Fracture*, 247, 291–317. [DOI](https://doi.org/10.1007/s10704-024-00763-w).
14. **[M]** Kristensen, P. K.; Martínez-Pañeda, E. (2020). “Phase field fracture modelling using quasi-Newton methods and a new adaptive step scheme”. *Theoretical and Applied Fracture Mechanics*, 107, 102446. [DOI](https://doi.org/10.1016/j.tafmec.2019.102446).
15. **[M]** Wu, J.-Y.; Huang, Y.; Nguyen, V. P. (2020). “On the BFGS monolithic algorithm for the unified phase field damage theory”. *CMAME*, 360, 112704. [DOI](https://doi.org/10.1016/j.cma.2019.112704).
16. **[M]** Nguyen, T. T.; Yvonnet, J.; Bornert, M.; Chateau, C.; Sab, K.; Romani, R.; Le Roy, R. (2016). “On the choice of parameters in the phase field method for simulating crack initiation with experimental validation”. *International Journal of Fracture*, 197, 213–226. [DOI](https://doi.org/10.1007/s10704-016-0082-1).
17. **[T]** Tanné, E.; Li, T.; Bourdin, B.; Marigo, J.-J.; Maurini, C. (2018). “Crack nucleation in variational phase-field models of brittle fracture”. *JMPS*, 110, 80–99. [DOI](https://doi.org/10.1016/j.jmps.2017.09.006).
18. **[M]** Kumar, A.; Bourdin, B.; Francfort, G. A.; Lopez-Pamies, O. (2020). “Revisiting nucleation in the phase-field approach to brittle fracture”. *JMPS*, 142, 104027. [DOI](https://doi.org/10.1016/j.jmps.2020.104027).
19. **[M]** Kumar, A.; Ravi-Chandar, K.; Lopez-Pamies, O. (2022). “The revisited phase-field approach to brittle fracture: application to indentation and notch problems”. *International Journal of Fracture*, 237, 83–100. [DOI](https://doi.org/10.1007/s10704-022-00653-z).
20. **[T]** Lopez-Pamies, O.; Dolbow, J. E.; Francfort, G. A.; Larsen, C. J. (2025; preprint 2024). “Classical variational phase-field models cannot predict fracture nucleation”. *CMAME*, 433, 117520. [DOI](https://doi.org/10.1016/j.cma.2024.117520).
21. **[M]** Wu, J.-Y. (2017). “A unified phase-field theory for the mechanics of damage and quasi-brittle failure”. *JMPS*, 103, 72–99. [DOI](https://doi.org/10.1016/j.jmps.2017.03.015).
22. **[M]** Wu, J.-Y.; Nguyen, V. P. (2018). “A length scale insensitive phase-field damage model for brittle fracture”. *JMPS*, 119, 20–42. [DOI](https://doi.org/10.1016/j.jmps.2018.06.006).
23. **[M]** Conti, S.; Focardi, M.; Iurlano, F. (2016). “Phase field approximation of cohesive fracture models”. *Annales de l’Institut Henri Poincaré C*, 33, 1033–1067. [DOI](https://doi.org/10.1016/j.anihpc.2015.02.001).
24. **[M]** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids*, 21, 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
25. **[T]** Molnár, G.; Doitrand, A.; Estevez, R.; Gravouil, A. (2020). “Toughness or strength? Regularization in phase-field fracture explained by the coupled criterion”. *TAFM*, 109, 102736. [DOI](https://doi.org/10.1016/j.tafmec.2020.102736).
26. **[T]** Doitrand, A.; Molnár, G.; Estevez, R.; Gravouil, A. (2023). “Strength-based regularization length in phase field fracture”. *TAFM*, 124, 103728. [DOI](https://doi.org/10.1016/j.tafmec.2022.103728). El orden indicado es el de la versión publicada; HAL muestra otro orden.
27. **[R]** Molnár, G.; Doitrand, A.; Jaccon, G.; Prabel, B.; Gravouil, A. (2022). “Thermodynamically consistent linear-gradient damage model in Abaqus”. *Engineering Fracture Mechanics*, 266, 108390. [DOI](https://doi.org/10.1016/j.engfracmech.2022.108390).
28. **[R]** Molnár, G.; Doitrand, A.; Lazarus, V. (2024). “Phase-field simulation and coupled criterion link echelon cracks to internal length in antiplane shear”. *JMPS*, 188, 105675. [DOI](https://doi.org/10.1016/j.jmps.2024.105675).
29. **[R]** Doitrand, A.; Molnár, G. (2026). “Initiation of regularized cracks is explained by the coupled criterion”. *JMPS*, 212, 106576. [DOI](https://doi.org/10.1016/j.jmps.2026.106576).
30. **[R]** Abaza, A.; Laurencin, J.; Nakajo, A.; Meille, S.; Debayle, J.; Leguillon, D. (2022). “Prediction of crack nucleation and propagation in porous ceramics using the phase-field approach”. *TAFM*, 119, 103349. [DOI](https://doi.org/10.1016/j.tafmec.2022.103349). La lista verificada no incluye a Lachal.
31. **[R]** Reinoso, J.; Arteiro, A.; Paggi, M.; Camanho, P. (2017). “Strength prediction of notched thin ply laminates using finite fracture mechanics and the phase field approach”. *Composites Science and Technology*, 150, 205–216. [DOI](https://doi.org/10.1016/j.compscitech.2017.07.020).
32. **[T]** Jiménez-Alfaro, S.; Reinoso, J.; Leguillon, D.; Maurini, C. (2022). “Finite Fracture Mechanics from the macro- to the micro-scale. Comparison with the Phase Field model”. *Procedia Structural Integrity*, 42, 553–560. [DOI](https://doi.org/10.1016/j.prostr.2022.12.070).
33. **[M]** Jiménez-Alfaro, S.; Leguillon, D. (2021). “Finite Fracture Mechanics at the micro-scale. Application to bending tests of micro cantilever beams”. *Engineering Fracture Mechanics*, 258, 108012. [DOI](https://doi.org/10.1016/j.engfracmech.2021.108012).
34. **[M]** Guillén-Hernández, T.; García, I. G.; Reinoso, J.; Paggi, M. (2019). “A micromechanical analysis of inter-fiber failure in long reinforced composites based on the phase field approach of fracture combined with the cohesive zone model”. *International Journal of Fracture*. [DOI](https://doi.org/10.1007/s10704-019-00384-8). Volumen y paginación **no comprobados**.
35. **[M]** Guillén-Hernández, T.; Quintana-Corominas, A.; García, I. G.; Reinoso, J.; Paggi, M.; Turón, A. (2020). “In-situ strength effects in long fibre reinforced composites: A micro-mechanical analysis using the phase field approach of fracture”. *TAFM*, 108, 102621. [DOI](https://doi.org/10.1016/j.tafmec.2020.102621).
36. **[T]** Paggi, M.; Reinoso, J. (2017). “Revisiting the problem of a crack impinging on an interface: A modeling framework for the interaction between the phase field approach for brittle fracture and the interface cohesive zone model”. *CMAME*, 321, 145–172. [DOI](https://doi.org/10.1016/j.cma.2017.04.004).
37. **[M]** Quintanas-Corominas, A.; Turon, A.; Reinoso, J.; Casoni, E.; Paggi, M.; Mayugo, J. A. (2020; en línea 2019). “A phase field approach enhanced with a cohesive zone model for modeling delamination induced by matrix cracking”. *CMAME*, 358, 112618. [DOI](https://doi.org/10.1016/j.cma.2019.112618).
38. **[M]** Cornetti, P.; Sapora, A.; Carpinteri, A. (2016). “Short cracks and V-notches: Finite Fracture Mechanics vs. Cohesive Crack Model”. *Engineering Fracture Mechanics*, 168, 2–12. [DOI](https://doi.org/10.1016/j.engfracmech.2015.12.016).
39. **[M]** Doitrand, A.; Estevez, R.; Leguillon, D. (2019). “Comparison between cohesive zone and coupled criterion modeling of crack initiation in rhombus hole specimens under quasi-static compression”. *TAFM*, 99, 51–59. [DOI](https://doi.org/10.1016/j.tafmec.2018.11.007).
40. **[M]** Strobl, M.; Seelig, T. (2020). “Phase field modeling of Hertzian indentation fracture”. *JMPS*, 143, 104026. [DOI](https://doi.org/10.1016/j.jmps.2020.104026).
41. **[M]** Bleyer, J.; Roux-Langlois, C.; Molinari, J.-F. (2017; en línea 2016). “Dynamic crack propagation with a variational phase-field model: limiting speed, crack branching and velocity-toughening mechanisms”. *International Journal of Fracture*, 204, 79–100. [DOI](https://doi.org/10.1007/s10704-016-0163-1).
42. **[M]** Zhang, X.; Vignes, C.; Sloan, S. W.; Sheng, D. (2017). “Numerical evaluation of the phase-field model for brittle fracture with emphasis on the length scale”. *Computational Mechanics*, 59, 737–752. [DOI](https://doi.org/10.1007/s00466-017-1373-8).
43. **[R]** Mandal, T. K.; Nguyen, V. P.; Wu, J.-Y. (2019). “Length scale and mesh bias sensitivity of phase-field models for brittle and cohesive fracture”. *Engineering Fracture Mechanics*, 217, 106532. [DOI](https://doi.org/10.1016/j.engfracmech.2019.106532).
44. **[M]** Doitrand, A.; Leguillon, D. (2018). “3D application of the coupled criterion to crack initiation prediction in epoxy/aluminum specimens under four point bending”. *International Journal of Solids and Structures*, 143, 175–182. [DOI](https://doi.org/10.1016/j.ijsolstr.2018.03.005).
45. **[M]** Schmidt, B.; Fraternali, F.; Ortiz, M. (2009). “Eigenfracture: An Eigendeformation Approach to Variational Fracture”. *Multiscale Modeling & Simulation*, 7, 1237–1266. [DOI](https://doi.org/10.1137/080712568).
46. **[M]** Pandolfi, A.; Ortiz, M. (2012). “An eigenerosion approach to brittle fracture”. *International Journal for Numerical Methods in Engineering*, 92, 694–714. [DOI](https://doi.org/10.1002/nme.4352).
47. **[M]** Silling, S. A. (2000). “Reformulation of elasticity theory for discontinuities and long-range forces”. *JMPS*, 48, 175–209. [DOI](https://doi.org/10.1016/S0022-5096(99)00029-0).
48. **[M]** Erdogan, F.; Sih, G. C. (1963). “On the Crack Extension in Plates Under Plane Loading and Transverse Shear”. *Journal of Basic Engineering*, 85, 519–525. [DOI](https://doi.org/10.1115/1.3656897).
49. **[M]** Bittencourt, T. N.; Wawrzynek, P. A.; Ingraffea, A. R.; Sousa, J. L. (1996). “Quasi-automatic simulation of crack propagation for 2D LEFM problems”. *Engineering Fracture Mechanics*, 55, 321–334. [DOI](https://doi.org/10.1016/0013-7944(95)00247-2).
50. **[R]** García, I. G.; Paggi, M.; Mantič, V. (2014). “Fiber-size effects on the onset of fiber–matrix debonding under transverse tension: A comparison between cohesive zone and finite fracture mechanics models”. *Engineering Fracture Mechanics*, 115, 96–110. [DOI](https://doi.org/10.1016/j.engfracmech.2013.10.014).
51. **[M]** Lancioni, G.; Royer-Carfagni, G. (2009). “The Variational Approach to Fracture Mechanics. A Practical Application to the French Panthéon in Paris”. *Journal of Elasticity*, 95, 1–30. [DOI](https://doi.org/10.1007/s10659-009-9189-1).
52. **[M]** Ambati, M.; Gerasimov, T.; De Lorenzis, L. (2015). “A review on phase-field models of brittle fracture and a new fast hybrid formulation”. *Computational Mechanics*, 55, 383–405. [DOI](https://doi.org/10.1007/s00466-014-1109-y).
53. **[T]** Cavuoto, R.; Lenarda, P.; Misseroni, D.; Paggi, M.; Bigoni, D. (2022). “Failure through crack propagation in components with holes and notches: An experimental assessment of the phase field model”. *International Journal of Solids and Structures*, 257, 111798. [DOI](https://doi.org/10.1016/j.ijsolstr.2022.111798).
54. **[T, P]** Wu, J.-Y. (2024). “Unified analysis of phase-field models for cohesive fracture”. *arXiv:2412.03836*. [DOI del preprint](https://doi.org/10.48550/arXiv.2412.03836).
55. **[R]** Zghal, J.; Moreau, K.; Moës, N.; Leguillon, D.; Stolz, C. (2018). “Analysis of the failure at notches and cavities in quasi-brittle media using the Thick Level Set damage model and comparison with the coupled criterion”. *International Journal of Fracture*, 211, 253–280. [DOI](https://doi.org/10.1007/s10704-018-0287-6).
56. **[R]** Li, J.; Leguillon, D.; Martin, E.; Zhang, X.-B. (2019). “Numerical implementation of the coupled criterion for damaged materials”. *International Journal of Solids and Structures*, 165, 93–103. [DOI](https://doi.org/10.1016/j.ijsolstr.2019.01.025).
57. **[R]** Suchan, T.; Kandekar, C.; Weber, W. E.; Welker, K. (2024). “Crack propagation in anisotropic brittle materials: From a phase-field model to a shape optimization approach”. *Engineering Fracture Mechanics*, 303, 110065. [DOI](https://doi.org/10.1016/j.engfracmech.2024.110065).
58. **[R]** Moës, N.; Gravouil, A.; Belytschko, T. (2002). “Non-planar 3D crack growth by the extended finite element and level sets—Part I: Mechanical model”. *International Journal for Numerical Methods in Engineering*, 53, 2549–2568. [DOI](https://doi.org/10.1002/nme.429).
59. **[M]** Cotterell, B.; Rice, J. R. (1980). “Slightly curved or kinked cracks”. *International Journal of Fracture*, 16, 155–169. [DOI](https://doi.org/10.1007/BF00012619).
60. **[R]** Lorentz, E.; Cuvilliez, S.; Kazymyrenko, K. (2011; en línea 2010). “Convergence of a gradient damage model toward a cohesive zone model”. *Comptes Rendus Mécanique*, 339, 20–26. [DOI](https://doi.org/10.1016/j.crme.2010.10.010).
61. **[M]** Quintanas-Corominas, A.; Reinoso, J.; Casoni, E.; Turon, A.; Mayugo, J. A. (2019). “A phase field approach to simulate intralaminar and translaminar fracture in long fiber composite materials”. *Composite Structures*, 220, 899–911. [DOI](https://doi.org/10.1016/j.compstruct.2019.02.007).
62. **[M]** Strobl, M.; Dowgiałło, P.; Seelig, T. (2017). “Analysis of Hertzian indentation fracture in the framework of finite fracture mechanics”. *International Journal of Fracture*, 206, 67–79. [DOI](https://doi.org/10.1007/s10704-017-0201-7).
63. **[R]** Barki, A.; Zghal, J.; Gallimard, L.; Bruant, I.; Chevaugeon, N.; Davenne, L. (2025). “Enforcement of the irreversibility condition in the phase field damage model: Influence of the history variable approximation”. *Engineering Fracture Mechanics*, 328, 111518. [DOI](https://doi.org/10.1016/j.engfracmech.2025.111518).
64. **[M]** Kumar, A.; Lopez-Pamies, O. (2020). “The phase-field approach to self-healable fracture of elastomers: A model accounting for fracture nucleation at large, with application to a class of conspicuous experiments”. *TAFM*, 107, 102550. [DOI](https://doi.org/10.1016/j.tafmec.2020.102550).
65. **[R, P]** Larsen, C. J.; Dolbow, J. E.; Lopez-Pamies, O. (2024). “A variational formulation of Griffith phase-field fracture with material strength”. *arXiv:2401.13938*. [DOI del preprint](https://doi.org/10.48550/arXiv.2401.13938).
66. **[R]** Ziaei-Rad, V.; Shen, L.; Jiang, J.; Shen, Y. (2016). “Identifying the crack path for the phase field approach to fracture with non-maximum suppression”. *CMAME*, 312, 304–321. [DOI](https://doi.org/10.1016/j.cma.2016.08.025).
