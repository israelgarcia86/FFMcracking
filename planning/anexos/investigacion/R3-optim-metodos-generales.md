> **Dosier de investigación R3 — Optimización: métodos para minimax no suave, caro y ruidoso (gradiente, sin derivadas, bayesiana).**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Estado del arte y recomendación de optimización para FFMcracking

## Resumen ejecutivo

Para la longitud de grieta en 1D, recomiendo un **método híbrido local**: muestreo inicial, detección de cruce y refinamiento mediante Brent o bisección salvaguardada. Si el mínimo está en el interior de la rama energética, debe utilizarse minimización escalar acotada y compararse con cruces y extremos. La derivada de energía sólo debe emplearse tras comprobar su coherencia con la energía calculada por el modelo FE.

Para 2D–6D, el cruce de criterios no basta para caracterizar un óptimo. Recomiendo modelos locales por componente y, como opción global, **optimización bayesiana compuesta que modele únicamente la energía**, conservando el criterio tensional como función barata conocida [40, 43, 54].

Debe conservarse la implementación bayesiana actual como `legacy_bayes`, seleccionable por configuración. Una nueva opción `auto` podría pasar del método local a una BO compuesta mejorada, reutilizando las evaluaciones válidas y reservando presupuesto para el cambio.

La posible discretización XFEM exige especial cuidado: si la energía liberada es escalonada, el criterio energético no tiene por qué ser plano; puede presentar dientes y saltos. En ese caso no se garantizan ni un cruce exacto ni las hipótesis habituales de convergencia suave. La documentación de Abaqus distingue entre grietas estacionarias y propagantes, por lo que la resolución efectiva debe comprobarse para la configuración concreta [64].

Los intervalos de evaluaciones de este informe son **estimaciones de planificación**, no resultados experimentales ni garantías. Con 20–30 análisis no puede garantizarse el óptimo global de una caja negra multimodal en 3–6 dimensiones. No se han ejecutado Abaqus ni pruebas.

---

# 1. Formulación

Sea $\mathcal X$ el conjunto físicamente admisible y acotado de geometrías, con $\ell\geq\ell_{\min}>0$. Definimos

$$
F(x)=
\begin{pmatrix}
f_1(x)\\f_2(x)
\end{pmatrix}
=
\begin{pmatrix}
t_{\rm SC}(x)\\t_{\rm EC}(x)
\end{pmatrix},
\qquad
f(x)=h(F(x)),\qquad h(y)=\max(y_1,y_2).
$$

La función exterior $h$ es convexa y poliédrica, aunque $f$ puede ser no convexa. Para componentes $C^1$ en un entorno de $x$, su subdiferencial de Clarke es [3–6]

$$
\partial_C f(x)=
\operatorname{conv}\{\nabla f_i(x):i\in I(x)\},
\qquad
I(x)=\{i:f_i(x)=f(x)\}.
$$

En un mínimo interior con ambas ramas activas, la condición necesaria es

$$
\exists\lambda\in[0,1]:
\quad
\lambda\nabla f_1(x)+(1-\lambda)\nabla f_2(x)=0.
$$

Con restricciones de caja debe incluirse el cono normal: $0\in\partial_C f(x)+N_{\mathcal X}(x)$. En 1D, para un vértice interior, las pendientes activas deben encerrar cero; en el caso típico, $f_1'\geq0$ y $f_2'\leq0$. El punto es una **cúspide de mínimo**, no un máximo local.

En varias dimensiones, $f_1=f_2$ es sólo una condición de actividad: dos gradientes pueden no equilibrarse. Además, el mínimo de tensión a lo largo de un camino puede cambiar de punto activo; por tanto, $f_1$ tampoco es necesariamente $C^1$. Si el cálculo FE presenta saltos, la función no es localmente Lipschitz en ellos y las fórmulas anteriores no se aplican directamente.

Bajo longitud efectiva igual a $\ell$ y energía positiva $R(\ell)$,

$$
f_2(\ell)=\sqrt{\frac{G_c\ell}{R(\ell)}},
\qquad
f_2'=\frac{f_2}{2}\left(\frac1\ell-\frac{R'}R\right).
$$

Por tanto, un mínimo interior suave de la rama energética satisface $R'(\ell)=R(\ell)/\ell$. Identificar $R'$ con la tasa en punta $G$ exige verificar unidades, espesor, convención de carga y familia de grietas: no debe suponerse para el resultado discreto XFEM.

**Detalle del código.** La implementación calcula $R$ mediante una diferencia de trabajos y usa $\sqrt{|\mathrm{DE}/R|}$, no sólo $R>0$; además, si $R=0$ devuelve infinito. Conviene registrar el signo y validar la convención física antes de modelar $\log |R|$ (`israelgarcia86/FFMcracking:src/FFMcracking.py:296-299`, `:541-550`). La longitud empleada en $\mathrm{DE}$ se obtiene de un camino efectivo y puede diferir del parámetro geométrico (`israelgarcia86/FFMcracking:src/FFMcracking.py:301-341`).

---

# 2. Reformulaciones suaves y gradientes

## 2.1 Epígrafe y métodos minimax

La reformulación

$$
\min_{x,z}z
\quad\text{sujeto a}\quad f_i(x)-z\leq0,\quad x\in\mathcal X
$$

elimina el máximo explícito. Si las componentes son suaves, puede resolverse mediante SQP, con aproximaciones cuadráticas, búsqueda lineal y restricciones de caja [7–9]. La programación lineal secuencial minimax [10, 11], los algoritmos específicos de Charalambous–Conn, Murray–Overton y Pshenichnyi–Pironneau–Polak [12–14], y MMA [15] son alternativas históricas.

La reformulación **no suaviza** una rama que ya sea no diferenciable o escalonada. SQP tampoco elimina la no convexidad. Con sólo $G$ en longitud, cada gradiente energético por diferencias progresivas requiere hasta $n-1$ análisis adicionales, reutilizando el análisis base; sin $G$, hasta $n$.

MATLAB `fminimax` es una referencia práctica para comparar formulaciones, no una dependencia propuesta. Su documentación oficial no pudo consultarse directamente por bloqueo de acceso: [NO VERIFICADA directamente](https://www.mathworks.com/help/optim/ug/fminimax.html).

## 2.2 Suavizado

La función KS/log-sum-exp [16–18]

$$
f_\rho(x)=\rho^{-1}\log\!\left(e^{\rho f_1(x)}+
e^{\rho f_2(x)}\right)
$$

cumple

$$
f(x)\leq f_\rho(x)\leq f(x)+\frac{\log 2}{\rho}.
$$

Debe evaluarse restando previamente el mayor exponente. Una continuación aumenta $\rho$ progresivamente: reduce el sesgo, pero aumenta la curvatura y puede amplificar los problemas de condicionamiento. La cota es sobre el **valor**, no garantiza una pequeña desviación en $x$.

Para ramas no negativas, la norma $p$ tiene sesgo relativo acotado por $2^{1/p}$. También puede suavizarse

$$
\max(a,b)=\tfrac12(a+b+|a-b|)
$$

mediante una aproximación suave de $|a-b|$, relacionada con las funciones de Chen–Mangasarian [19]. Ninguno de estos procedimientos arregla los saltos internos de $R$.

## 2.3 Dirección minimax de norma mínima

Con ambas ramas activas y gradientes fiables $g_1,g_2$, sea $d=g_1-g_2$. La proyección del origen sobre su envolvente convexa es

$$
\lambda_*=
\operatorname{clip}_{[0,1]}
\left(-\frac{g_2^\top d}{d^\top d}\right),
\qquad
g_*=g_2+\lambda_*d.
$$

Si $d=0$, se toma $g_*=g_2$. Si $g_*\ne0$, $-g_*$ es una dirección de descenso minimax; si $g_*=0$, se satisface la condición estacionaria interior. Un algoritmo práctico calcula esta dirección, realiza una búsqueda lineal sobre el **máximo real** y comprueba actividad, cotas y ruido. En una frontera debe resolverse el problema de dirección restringido, no limitarse a recortar el paso.

---

# 3. Métodos no suaves

- **Subgradiente:** sencillo, pero la selección de pasos y la convergencia pueden ser lentas [20]. Un subgradiente de la rama dominante puede oscilar a ambos lados de la cúspide.
- **Bundle:** conserva cortes y gradientes anteriores; es más adecuado para cúspides, pero necesita gestión de proximidad, QP y tratamiento específico de la no convexidad [21–23].
- **Gradient sampling:** aproxima la envolvente de gradientes vecinos y posee teoría para problemas no convexos bajo hipótesis apropiadas [24]. Sin derivadas, su coste puede ser prohibitivo: en $n=6$, siete puntos con seis diferencias más evaluación base pueden suponer aproximadamente 49 análisis antes de reutilizaciones.
- **BFGS no suave:** puede funcionar sorprendentemente bien en algunos problemas, pero la búsqueda lineal y el ruido pueden provocar fallos; no proporciona una garantía general para este caso [25].

Estas familias son buenas **referencias de comparación**, pero no son la primera implementación recomendada con un presupuesto de 10–30 FE.

---

# 4. Métodos sin derivadas

Nelder–Mead es fácil de implementar y útil como línea base [26, 27], pero existe un contraejemplo de convergencia a un punto no estacionario [28]. La búsqueda por patrones es simple y puede detenerse a una resolución compatible con la malla [29, 30]. MADS mejora la exploración direccional y tiene resultados de convergencia bajo hipótesis de regularidad que no incluyen saltos arbitrarios [31].

COBYLA utiliza modelos lineales; NEWUOA y BOBYQA emplean modelos cuadráticos de región de confianza [32–35]. Son útiles, pero modelar directamente el máximo puede difuminar la cúspide. Un cuadrático completo requiere $(n+1)(n+2)/2$ coeficientes: **28 en $n=6$**, casi todo el presupuesto. BOBYQA suele utilizar modelos cuadráticos infradeterminados con $2n+1$ puntos [34].

El método **implicit filtering** combina diferencias a escalas decrecientes con un umbral de ruido [36]. DIRECT explora globalmente una caja sin pedir la constante de Lipschitz [37]; CMA-ES es una alternativa poblacional [38]. Ambos pueden necesitar muchos análisis.

### Explotar la estructura compuesta

Manifold sampling modela las componentes y usa el máximo conocido para construir pasos y detectar ramas activas. La versión de 2016 se estudia para $\ell_1$ [39]; la extensión de 2018 cubre composiciones lineales a trozos, incluido el máximo [40]. Hare–Nutini abordan específicamente minimax finito sin derivadas [41]; Garmanjani y coautores estudian regiones de confianza sin derivadas para el caso no suave [42]. Larson y Menickelly presentan métodos estructurados posteriores y código abierto [43].

**Recomendación de implementación:** una región de confianza *inspirada* en estos métodos, con modelos separados y regresión local, es viable como prototipo. No debe denominarse una implementación completa de manifold sampling ni atribuirle sus garantías sin implementar y verificar todos sus requisitos.

Como referencia externa, IBCDFO construye modelos, identifica ramas y resuelve un subproblema de envolvente (`POptUS/IBCDFO:manifold_sampling/py/manifold_sampling_primal.py:183-220`). Su versión actual requiere SciPy y Python moderno, por lo que no es una dependencia apropiada de Abaqus 2020–2023 (`POptUS/IBCDFO:manifold_sampling/py/minimize_affine_envelope.py:1-4`; `POptUS/IBCDFO:ibcdfo_pypkg/pyproject.toml:23-34`).

Las revisiones generales de DFO y comparativas de implementaciones son [44–46]. Una variante reciente de BOBYQA usa regresión de Hermite y derivadas parciales [62]; sus resultados favorables se notifican especialmente cuando se dispone de al menos la mitad de las derivadas, condición que se cumple en 2D con $G_\ell$, pero no necesariamente en 3–6D.

---

# 5. Ruido, discretización y diferencias finitas

Moré y Wild estudian estimación de ruido computacional y selección casi óptima del paso de diferencias finitas [47, 48]. Con error acotado de magnitud $\epsilon$ y curvatura característica $M_2$, el equilibrio entre truncamiento y ruido da, en orden de magnitud,

$$
h_{\rm progresivo}=O\!\left(\sqrt{\epsilon/M_2}\right).
$$

Para diferencias centrales, si existe una tercera derivada acotada $M_3$,

$$
h_{\rm central}=O\!\left((\epsilon/M_3)^{1/3}\right).
$$

Estas expresiones no son aplicables sin más en una discontinuidad. En una meseta, una diferencia demasiado pequeña puede dar cero y una que cruza un salto puede dar un valor enorme.

**Punto importante:** si $R$ es constante dentro de un intervalo pero $\ell$ cambia, $f_2\propto\sqrt{\ell}$ aumenta dentro de ese intervalo. Por tanto, una $R$ escalonada puede producir un $t_{\rm EC}$ **en dientes de sierra**, con saltos descendentes, no una función plana.

Protocolo propuesto:

1. Reservar unas pocas evaluaciones para explorar escalas cercanas a la solución candidata.
2. Distinguir ruido verdaderamente aleatorio de cambios deterministas por geometría, interpolación y malla. Repetir exactamente el mismo punto no estima por sí solo el error determinista.
3. Ajustar modelos por regresión y mantener una distancia de paso mínima compatible con la resolución observada.
4. Si el signo del cruce es ambiguo o hay saltos, conservar los candidatos a ambos lados y devolver el mejor observado junto con la incertidumbre.
5. Contrastar mallas en la validación futura: la variación entre mallas es error de discretización, no simplemente ruido estadístico.

La bisección es robusta **si los signos del intervalo son fiables**; no garantiza una raíz continua donde existe un salto. Las búsquedas directas son relativamente tolerantes a falta de derivadas, pero tampoco garantizan que un salto pequeño no oculte un mínimo.

La documentación de Abaqus indica propagación por elementos completos para grietas propagantes y distingue el tratamiento de grietas estacionarias [64]. El código crea la característica XFEM sin explicitar `allowCrackGrowth` (`israelgarcia86/FFMcracking:src/FFMcracking.py:281-292`). La presencia y escala exactas del escalonamiento deben medirse en el modelo concreto.

---

# 6. Optimización bayesiana compuesta

## 6.1 Deficiencias y mejoras

EGO y las revisiones generales proporcionan los fundamentos de BO [49–52]. En el código actual se observan dos GP RBF de escala fija, inversión explícita, combinación heurística de incertidumbres y una rejilla de 100 candidatos (`israelgarcia86/FFMcracking:src/modOptimization.py:25-58`, `:68-91`). Cuando la desviación es cero, la fórmula actual tampoco evalúa correctamente el límite de EI (`:56-57`).

Recomiendo:

1. Normalizar parámetros a $[0,1]$ y estandarizar salidas finitas.
2. Ajustar hiperparámetros por verosimilitud marginal, con límites y regularización; para pocas muestras en 3–6D, preferir pocas escalas compartidas frente a una escala libre por dimensión.
3. Probar Matérn $5/2$ y comparar con RBF; el nugget ayuda con ruido, pero no convierte un salto en una función suave verdadera.
4. Factorizar $K+\sigma_n^2I+\eta I=LL^\top$ mediante Cholesky; distinguir varianza de observación y jitter numérico.
5. Optimizar la adquisición con candidatos distribuidos y refinamiento local barato, no sólo sobre una rejilla fija.
6. Evitar duplicados para un solver determinista. Permitir réplicas cuando exista ruido aleatorio real y se quiera estimarlo.
7. No introducir infinitos en el GP: separar geometría físicamente inviable, energía no resoluble y fallo del solver.

## 6.2 El máximo de dos gaussianas

Si $Y_i$ son gaussianas con medias $\mu_i$, desviaciones $s_i$ y correlación $\rho$, sean

$$
d=\sqrt{s_1^2+s_2^2-2\rho s_1s_2},
\qquad a=(\mu_1-\mu_2)/d.
$$

Para $d>0$, Clark [53] da los momentos exactos de $M=\max(Y_1,Y_2)$:

$$
\mathbb E[M]=\mu_1\Phi(a)+\mu_2\Phi(-a)+d\phi(a),
$$

$$
\mathbb E[M^2]=(s_1^2+\mu_1^2)\Phi(a)
+(s_2^2+\mu_2^2)\Phi(-a)
+(\mu_1+\mu_2)d\phi(a).
$$

La varianza es $\mathbb E[M^2]-\mathbb E[M]^2$; $d=0$ se trata por límite. **Los momentos son exactos, pero el máximo no es generalmente gaussiano.** Sustituirlos en la EI gaussiana habitual sigue siendo una aproximación.

## 6.3 Explotar el criterio tensional conocido

No es necesario ajustar un GP para $t_{\rm SC}$ si puede evaluarse de forma barata. Sea $a(x)=t_{\rm SC}(x)$ determinista y $Y(x)\sim N(\mu,s^2)$ el posterior latente de $t_{\rm EC}$. Para mejor valor observado $b$, definamos

$$
J(c)=(c-\mu)\Phi\!\left(\frac{c-\mu}{s}\right)
+s\phi\!\left(\frac{c-\mu}{s}\right).
$$

Entonces, para $s>0$,

$$
\operatorname{EI}(x)
=\mathbf1_{\{a<b\}}\,[J(b)-J(a)].
$$

Esta expresión es **exacta bajo ese modelo gaussiano**; para $s=0$ se usa el límite determinista. Es un caso especialmente simple de BO compuesta [54].

Para mantener positividad puede modelarse $Y=\log R$ o $\log(R/\ell_{\rm eff})$ y calcular la EI de

$$
\max\!\left(a,\sqrt{G_c\ell_{\rm eff}}\,e^{-Y/2}\right)
$$

mediante cuadratura gaussiana unidimensional o Monte Carlo. La transformación de la media por sí sola ignora la incertidumbre.

Si $a(x)\geq b$, ninguna evaluación energética determinista puede mejorar estrictamente ese incumbente. Es una poda útil; con incumbente ruidoso o cuando se busca información sobre otros puntos, debe aplicarse con cautela.

Si $G_\ell=R'$ está validada, puede añadirse como observación parcial:

$$
\partial_\ell\log R=G_\ell/R.
$$

GEK y BO con derivadas permiten combinar valores y derivadas ruidosas o incompletas [55, 56]. No obstante, aumenta la complejidad y no debe usarse $G_\ell$ si representa mal la derivada del modelo discreto.

Con observaciones ruidosas, la **noisy EI** integra la incertidumbre sobre valores latentes del incumbente, en lugar de tratar el mejor valor medido como exacto [57]. Para parar, combinar presupuesto, resolución física y $\max \operatorname{EI}$ menor que una tolerancia durante varias iteraciones. La parada por EI es heurística si el GP está mal especificado o la adquisición no se optimiza bien. Los criterios de Makarova y de Ishibashi son referencias adicionales [58, 59]; trasladar sus umbrales a error de malla FE requiere validación propia.

TuRBO utiliza modelos y regiones locales para problemas mayores [60]; es interesante como comparación futura, pero su complejidad no parece prioritaria para este TFM.

---

# 7. Globalización y estrategia híbrida

Para 1D, comenzar con 4–6 longitudes físicamente válidas, incluyendo extremos útiles. Si se observa un cruce con signos fiables y la rama energética decrece a la escala relevante, aplicar Brent o bisección; con derivada validada, usar Newton **salvaguardado por el intervalo**. Si no hay cruce, examinar mínimos interiores de $f_2$ y extremos.

Cuando $f_1$ es no decreciente y $f_2$ no creciente **en todo el intervalo**, el cruce es un mínimo global; sin cruce, el mínimo está en el extremo correspondiente. Unas pocas muestras pueden contradecir estas hipótesis, pero no demostrarlas.

Para varias dimensiones:

- Utilizar diseños iniciales escalados y, cuando sea viable, varias semillas locales.
- Considerar BO o DIRECT para explorar y después refinar con modelos por componente.
- MLSL combina muestreo y búsquedas locales [61], pero puede superar rápidamente el presupuesto.
- Un esquema por ángulos y raíz en longitud es interpretable, aunque multiplicar varias raíces por varios ángulos puede consumir más de 30 FE.

**Disparadores de fallback:** ausencia de intervalo fiable, varios cambios de signo, evidencia de no unimodalidad, modelos locales mal condicionados, pasos sin mejora por encima del ruido o discrepancia entre descenso previsto y observado. Una caja no acotada debe corregirse físicamente antes de usar tanto el método local como BO.

Reservar por ejemplo 5–8 evaluaciones del presupuesto de 30 para el fallback; reutilizar el historial válido. La función bayesiana actual inicializa internamente sus propios puntos, por lo que aceptar historial necesitaría una extensión compatible con su interfaz actual (`israelgarcia86/FFMcracking:src/modOptimization.py:68-75`).

---

# 8. Matriz de recomendación

**D**: disponible $G_\ell$ validada; en más de una dimensión es sólo una derivada parcial. **N**: número orientativo de análisis con grieta, incluidas diferencias finitas; sumar el análisis sin grieta si aún no existe. No son garantías.

| Escenario | D | Ruido | Recomendación; alternativa | N FE | Riesgo principal |
|---|---|---|---|---:|---|
| 1D, cruce | No | Bajo | Brent/bisección; BO compuesta | 8–18 | Cruce no único |
| 1D, cruce | Sí | Bajo | Newton salvaguardado; Brent | 6–15 | $G_\ell$ incompatible con $R'$ |
| 1D, cruce | No | Alto | Intervalo y candidatos a ambos lados; barrido local | 8–20 | Salto sin raíz |
| 1D, cruce | Sí | Alto | Intervalo robusto; Newton sólo si se valida | 8–20 | Derivada de punta engañosa |
| 1D, mínimo $f_2$ | No | Bajo | Brent acotado; BO compuesta | 10–25 | Múltiples valles |
| 1D, mínimo $f_2$ | Sí | Bajo | Raíz $R'\ell-R=0$ salvaguardada; Brent | 8–18 | La rama $f_2$ puede no estar activa |
| 1D, mínimo $f_2$ | No | Alto | Barrido y refinamiento con resolución mínima; BO | 12–25 | Dientes locales |
| 1D, mínimo $f_2$ | Sí | Alto | Barrido robusto; derivada sólo como indicio | 12–25 | Falsa estacionariedad |
| 2D, longitud–ángulo | No | Bajo | Región de confianza por componente; BO | 15–30 | Mínimos locales |
| 2D, longitud–ángulo | Sí | Bajo | SQP epígrafe o modelo con derivada parcial; BO | 12–30 | Diferencia angular adicional |
| 2D, longitud–ángulo | No | Alto | BO compuesta con nugget; patrones con escala mínima | 18–30 | GP puede suavizar saltos |
| 2D, longitud–ángulo | Sí | Alto | BO/modelo de componentes con $G_\ell$ sólo si es fiable; patrones | 18–30 | Derivada sesgada |
| 3–6 parámetros | No | Bajo | BO compuesta regularizada; modelo local por componente | 20–30 | Cobertura insuficiente |
| 3–6 parámetros | Sí | Bajo | BO con derivada parcial o regresión Hermite; BO sin derivada | 20–30 | Sólo una derivada de 3–6 |
| 3–6 parámetros | No | Alto | BO robusta más exploración inicial; patrones locales | 20–30 | No se garantiza el global |
| 3–6 parámetros | Sí | Alto | BO robusta; usar $G_\ell$ sólo tras validarla | 20–30 | Modelo y derivada mal especificados |

---

# 9. Implementabilidad y plan de validación

Las cifras son estimaciones de código nuevo, sin contar integración, documentación ni pruebas:

| Método | Líneas aproximadas | Piezas principales |
|---|---:|---|
| Intervalo, bisección y Newton salvaguardado | 80–160 | Signos, cotas, caché y parada |
| Brent/minimización escalar | 100–200 | Interpolación salvaguardada y extremos |
| Búsqueda por patrones | 150–300 | Direcciones, escala mínima, restricciones |
| Dirección minimax de dos gradientes | 30–80 adicionales | Fórmula cerrada, búsqueda lineal |
| SQP epígrafe robusto | 500–1200 | QP pequeño, caja, mérito, Hessiano y recuperación |
| Región de confianza simplificada por componente | 350–800 | Regresión, geometría de muestras, subproblema y aceptación |
| BO compuesta | 450–1000 | Kernels, Cholesky, ajuste interno, adquisición y parada |
| GEK o noisy EI | 150–400 adicionales cada una | Covarianzas derivadas o integración Monte Carlo |
| Manifold sampling completo / MADS completo | Más de 1000 | Gestión rigurosa de modelos, actividad y convergencia |

Para Python 2.7/3.10: evitar f-strings y anotaciones, usar operaciones NumPy compatibles con la versión instalada, `np.isfinite` y un generador reproducible compatible. La transición de Abaqus 2024x a Python 3.10.5 está documentada por SIMULIA [65].

**Arquitectura propuesta:** `auto`, `local`, `bayes_composite` y `legacy_bayes`; registro común de parámetros, valores, estado FE, signo de energía y coste. Separar el cálculo barato de $t_{\rm SC}$ del lanzador FE permitiría descartar candidatos inviables antes de ejecutar Abaqus: actualmente ambos se realizan dentro de `Compute_crit_factor_FFM` (`israelgarcia86/FFMcracking:src/FFMcracking.py:476-481`, `:513-522`).

Para comparaciones futuras, fuera de Abaqus: [SciPy `brentq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html), `minimize_scalar`, Nelder–Mead, SLSQP y COBYLA; [NLopt](https://nlopt.readthedocs.io/); [Py-BOBYQA](https://github.com/numericalalgorithmsgroup/pybobyqa); [BoTorch](https://github.com/pytorch/botorch); [scikit-optimize](https://github.com/scikit-optimize/scikit-optimize); [NOMAD](https://github.com/bbopt/nomad); e [IBCDFO](https://github.com/POptUS/IBCDFO). Son referencias externas, no dependencias propuestas.

Validación futura: funciones sintéticas con cúspide, mínimo energético, varios valles, infinitos y energía escalonada; después, casos FE y comparación entre mallas. Medir mejor valor frente a FE consumidos, repetibilidad, fallos y sensibilidad de la geometría. Si se paralelizan simulaciones, deben aislarse nombres y carpetas: el código actual reutiliza nombres y elimina archivos previos (`israelgarcia86/FFMcracking:src/FFMcracking.py:515-522`).

---

# Tabla comparativa global

Los rangos son **presupuestos exploratorios estimados**, no cifras medidas de convergencia ni comparaciones empíricas para FFMcracking.

| Familia | Gradiente | Pico | Ruido | Alcance | FE orientativos $n=1,2,4$ | Implementación | Ref. |
|---|---|---|---|---|---|---|---|
| Raíz salvaguardada | Opcional | Sí, si hay cruce | Signos fiables | Local; global bajo monotonía | 6–18, –, – | Baja | SciPy `brentq` |
| Brent escalar | No | Sí | Moderado | Local/unimodal | 10–25, –, – | Baja | SciPy |
| SQP epígrafe | Sí o diferencias | Sí | Limitado | Local | 8–20, 12–30, 25–60 | Alta | [7–9] |
| Suavizado + BFGS | Sí o diferencias | Aproximado | Limitado | Local | 8–25, 15–40, 25–70 | Media–alta | [16–19, 25] |
| Bundle/gradient sampling | Subgradientes | Sí | Limitado | Local | 15–50, 25–100, >60 | Alta | [21–24] |
| Nelder–Mead | No | Heurístico | Moderado | Local | 12–40, 20–80, 50–150 | Baja | [26–28] |
| Patrones/MADS | No | Sí | Moderado | Local | 10–40, 20–100, >60 | Baja/alta | [29–31] |
| Modelo por componente | No; parcial opcional | Sí | Con regresión | Local | 8–25, 15–40, 25–70 | Media–alta | [40–43, 62] |
| Implicit filtering | Diferencias | Heurístico | Diseñado para ruido | Local | 10–30, 20–80, 40–150 | Media | [36] |
| BO compuesta | No; parcial opcional | Sí, por composición | Con modelo adecuado | Global heurístico | 8–25, 15–40, 25–80+ | Alta | [54, 57] |
| DIRECT | No | Sí | Sin garantía ante saltos | Global asintótico | 20–60, 40–150, >100 | Media | [37] |
| CMA-ES | No | Sí | Relativamente tolerante | Global heurístico | 30–100, 50–200, >100 | Media–alta | [38] |

---

# Tabla de afirmaciones clave

| Afirmación | Fuente | Confianza |
|---|---|---|
| El máximo de componentes suaves tiene subdiferencial igual a la envolvente de gradientes activos | [3, 6] | Alta, bajo hipótesis |
| El cruce es global en 1D si una rama crece y la otra decrece en todo el intervalo | Consecuencia matemática | Alta, bajo hipótesis |
| El máximo de dos gaussianas no es generalmente gaussiano | [53] | Alta |
| La BO compuesta aprovecha una transformación exterior conocida | [54] | Alta; mejora concreta depende del problema |
| Manifold sampling cubre máximos de componentes suaves | [40, 43] | Alta, bajo hipótesis |
| El ruido determina una escala útil para diferencias finitas | [47, 48] | Alta, bajo hipótesis |
| Las grietas propagantes XFEM de Abaqus avanzan por elementos completos | [64] | Alta para esa formulación; no universal para toda XFEM |
| Una $R$ escalonada puede dar $t_{\rm EC}$ en dientes de sierra | Consecuencia de la fórmula | Alta |
| 20–30 FE bastarán para la solución requerida | No se ha medido | Baja |
| BO compuesta superará a la implementación actual en este proyecto | Inferencia para validar | Baja–media |

---

# Bibliografía

**Estado:** `[V]` indica metadatos contrastados mediante Crossref, OpenAlex, editorial, proceedings o repositorio institucional. No implica acceso al texto completo de todas las obras. DOI de arXiv identificados como tales.

1. **[V]** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids*, 21, 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
2. **[V]** Doitrand, A., Martin, E., Leguillon, D. (2020). “Numerical implementation of the coupled criterion: matched asymptotic and full finite element approaches”. *Finite Elements in Analysis and Design*, 168, 103344. [DOI](https://doi.org/10.1016/j.finel.2019.103344).
3. **[V]** Clarke, F. H. (1983; reed. 1990). *Optimization and Nonsmooth Analysis*. Wiley/SIAM. [DOI de la reedición](https://doi.org/10.1137/1.9781611971309).
4. **[V]** Demyanov, V. F., Malozemov, V. N. (1974). *Introduction to Minimax*. Wiley, 307 pp. [Catálogo](https://books.google.com/books?vid=ISBN0470208503).
5. **[V]** Polak, E. (1997). *Optimization: Algorithms and Consistent Approximations*. Springer. [DOI](https://doi.org/10.1007/978-1-4612-0663-7).
6. **[V]** Rockafellar, R. T., Wets, R. J.-B. (1998). *Variational Analysis*. Springer. [DOI](https://doi.org/10.1007/978-3-642-02431-3).
7. **[V]** Han, S. P. (1977). “A globally convergent method for nonlinear programming”. *Journal of Optimization Theory and Applications*, 22, 297–309. [DOI](https://doi.org/10.1007/BF00932858).
8. **[V]** Powell, M. J. D. (1978). “A fast algorithm for nonlinearly constrained optimization calculations”. *Lecture Notes in Mathematics*, 144–157. [DOI](https://doi.org/10.1007/BFb0067703).
9. **[V]** Nocedal, J., Wright, S. J. (2006). *Numerical Optimization*, 2.ª ed. Springer. [DOI](https://doi.org/10.1007/978-0-387-40065-5).
10. **[V]** Madsen, K. (1975). “An Algorithm for Minimax Solution of Overdetermined Systems of Non-linear Equations”. *IMA Journal of Applied Mathematics*, 16, 321–328. [DOI](https://doi.org/10.1093/imamat/16.3.321).
11. **[V]** Hald, J., Madsen, K. (1981). “Combined LP and quasi-Newton methods for minimax optimization”. *Mathematical Programming*, 20, 49–62. [DOI](https://doi.org/10.1007/BF01589332).
12. **[V]** Charalambous, C., Conn, A. R. (1978). “An Efficient Method to Solve the Minimax Problem Directly”. *SIAM Journal on Numerical Analysis*, 15, 162–187. [DOI](https://doi.org/10.1137/0715011).
13. **[V]** Murray, W., Overton, M. L. (1980). “A Projected Lagrangian Algorithm for Nonlinear Minimax Optimization”. *SIAM Journal on Scientific and Statistical Computing*, 1, 345–370. [DOI](https://doi.org/10.1137/0901025).
14. **[V]** Polak, E. (2008). “On the Convergence of the Pshenichnyi-Pironneau-Polak Minimax Algorithm with an Active Set Strategy”. *Journal of Optimization Theory and Applications*, 138, 305–309. [DOI](https://doi.org/10.1007/s10957-008-9354-x).
15. **[V]** Svanberg, K. (1987). “The method of moving asymptotes—a new method for structural optimization”. *International Journal for Numerical Methods in Engineering*, 24, 359–373. [DOI](https://doi.org/10.1002/nme.1620240207).
16. **[V]** Kreisselmeier, G., Steinhauser, R. (1979). “Systematic Control Design by Optimizing a Vector Performance Index”. *IFAC Proceedings Volumes*, 12(7), 113–117. [DOI](https://doi.org/10.1016/S1474-6670(17)65584-8).
17. **[V]** Li, X. (1992). “An entropy-based aggregate method for minimax optimization”. *Engineering Optimization*, 18, 277–285. [DOI](https://doi.org/10.1080/03052159208941026).
18. **[V]** Xu, S. (2001). “Smoothing Method for Minimax Problems”. *Computational Optimization and Applications*, 20, 267–279. [DOI](https://doi.org/10.1023/A:1011211101714).
19. **[V]** Chen, C., Mangasarian, O. L. (1996). “A class of smoothing functions for nonlinear and mixed complementarity problems”. *Computational Optimization and Applications*, 5, 97–138. [DOI](https://doi.org/10.1007/BF00249052).
20. **[V]** Shor, N. Z. (1985). *Minimization Methods for Non-Differentiable Functions*. Springer. [DOI](https://doi.org/10.1007/978-3-642-82118-9).
21. **[V]** Lemaréchal, C. (1975). “An extension of Davidon methods to non differentiable problems”. *Mathematical Programming Studies*, 3, 95–109. [DOI](https://doi.org/10.1007/BFb0120700).
22. **[V]** Kiwiel, K. C. (1985). *Methods of Descent for Nondifferentiable Optimization*. Springer. [DOI](https://doi.org/10.1007/BFb0074500).
23. **[V]** Mäkelä, M. M. (2002). “Survey of Bundle Methods for Nonsmooth Optimization”. *Optimization Methods and Software*, 17, 1–29. [DOI](https://doi.org/10.1080/10556780290027828).
24. **[V]** Burke, J. V., Lewis, A. S., Overton, M. L. (2005). “A Robust Gradient Sampling Algorithm for Nonsmooth, Nonconvex Optimization”. *SIAM Journal on Optimization*, 15, 751–779. [DOI](https://doi.org/10.1137/030601296).
25. **[V]** Lewis, A. S., Overton, M. L. (2013). “Nonsmooth optimization via quasi-Newton methods”. *Mathematical Programming*, 141, 135–163. [DOI](https://doi.org/10.1007/s10107-012-0514-2).
26. **[V]** Nelder, J. A., Mead, R. (1965). “A Simplex Method for Function Minimization”. *The Computer Journal*, 7, 308–313. [DOI](https://doi.org/10.1093/comjnl/7.4.308).
27. **[V]** Lagarias, J. C., Reeds, J. A., Wright, M. H., Wright, P. E. (1998). “Convergence Properties of the Nelder–Mead Simplex Method in Low Dimensions”. *SIAM Journal on Optimization*, 9, 112–147. [DOI](https://doi.org/10.1137/S1052623496303470).
28. **[V]** McKinnon, K. I. M. (1998). “Convergence of the Nelder–Mead Simplex Method to a Nonstationary Point”. *SIAM Journal on Optimization*, 9, 148–158. [DOI](https://doi.org/10.1137/S1052623496303482).
29. **[V]** Torczon, V. (1997). “On the Convergence of Pattern Search Algorithms”. *SIAM Journal on Optimization*, 7, 1–25. [DOI](https://doi.org/10.1137/S1052623493250780).
30. **[V]** Kolda, T. G., Lewis, R. M., Torczon, V. (2003). “Optimization by Direct Search: New Perspectives on Some Classical and Modern Methods”. *SIAM Review*, 45, 385–482. [DOI](https://doi.org/10.1137/S003614450242889).
31. **[V]** Audet, C., Dennis, J. E. (2006). “Mesh Adaptive Direct Search Algorithms for Constrained Optimization”. *SIAM Journal on Optimization*, 17, 188–217. [DOI](https://doi.org/10.1137/040603371).
32. **[V]** Powell, M. J. D. (1994). “A Direct Search Optimization Method That Models the Objective and Constraint Functions by Linear Interpolation”. *Advances in Optimization and Numerical Analysis*, 51–67. [DOI](https://doi.org/10.1007/978-94-015-8330-5_4).
33. **[V]** Powell, M. J. D. (2006). “The NEWUOA software for unconstrained optimization without derivatives”. *Nonconvex Optimization and Its Applications*, 255–297. [DOI](https://doi.org/10.1007/0-387-30065-1_16).
34. **[V]** Powell, M. J. D. (2009). “The BOBYQA algorithm for bound constrained optimization without derivatives”. Informe DAMTP 2009/NA06, Cambridge. [Texto](https://optimization-online.org/2010/05/2616/).
35. **[V]** Conn, A. R., Scheinberg, K., Vicente, L. N. (2009). *Introduction to Derivative-Free Optimization*. SIAM. [DOI](https://doi.org/10.1137/1.9780898718768).
36. **[V]** Kelley, C. T. (2011). *Implicit Filtering*. SIAM. [DOI](https://doi.org/10.1137/1.9781611971903).
37. **[V]** Jones, D. R., Perttunen, C. D., Stuckman, B. E. (1993). “Lipschitzian optimization without the Lipschitz constant”. *Journal of Optimization Theory and Applications*, 79, 157–181. [DOI](https://doi.org/10.1007/BF00941892).
38. **[V]** Hansen, N., Ostermeier, A. (2001). “Completely Derandomized Self-Adaptation in Evolution Strategies”. *Evolutionary Computation*, 9, 159–195. [DOI](https://doi.org/10.1162/106365601750190398).
39. **[V]** Larson, J., Menickelly, M., Wild, S. M. (2016). “Manifold Sampling for $\ell_1$ Nonconvex Optimization”. *SIAM Journal on Optimization*, 26, 2540–2563. [DOI](https://doi.org/10.1137/15M1042097).
40. **[V]** Khan, K. A., Larson, J., Wild, S. M. (2018). “Manifold Sampling for Optimization of Nonconvex Functions That Are Piecewise Linear Compositions of Smooth Components”. *SIAM Journal on Optimization*, 28, 3001–3024. [DOI](https://doi.org/10.1137/17M114741X).
41. **[V]** Hare, W., Nutini, J. (2013). “A derivative-free approximate gradient sampling algorithm for finite minimax problems”. *Computational Optimization and Applications*, 56, 1–38. [DOI](https://doi.org/10.1007/s10589-013-9547-6).
42. **[V]** Garmanjani, R., Júdice, D., Vicente, L. N. (2016). “Trust-Region Methods Without Using Derivatives: Worst Case Complexity and the Nonsmooth Case”. *SIAM Journal on Optimization*, 26, 1987–2011. [DOI](https://doi.org/10.1137/151005683).
43. **[V]** Larson, J., Menickelly, M. (2024). “Structure-aware methods for expensive derivative-free nonsmooth composite optimization”. *Mathematical Programming Computation*, 16, 1–36. [DOI](https://doi.org/10.1007/s12532-023-00245-5).
44. **[V]** Larson, J., Menickelly, M., Wild, S. M. (2019). “Derivative-free optimization methods”. *Acta Numerica*, 28, 287–404. [DOI](https://doi.org/10.1017/S0962492919000060).
45. **[V]** Audet, C., Hare, W. (2017). *Derivative-Free and Blackbox Optimization*. Springer. [DOI](https://doi.org/10.1007/978-3-319-68913-5).
46. **[V]** Rios, L. M., Sahinidis, N. V. (2013). “Derivative-free optimization: a review of algorithms and comparison of software implementations”. *Journal of Global Optimization*, 56, 1247–1293. [DOI](https://doi.org/10.1007/s10898-012-9951-y).
47. **[V]** Moré, J. J., Wild, S. M. (2011). “Estimating Computational Noise”. *SIAM Journal on Scientific Computing*, 33, 1292–1314. [DOI](https://doi.org/10.1137/100786125).
48. **[V]** Moré, J. J., Wild, S. M. (2012). “Estimating Derivatives of Noisy Simulations”. *ACM Transactions on Mathematical Software*, 38(3), artículo 19, 21 pp. [DOI](https://doi.org/10.1145/2168773.2168777).
49. **[V]** Jones, D. R., Schonlau, M., Welch, W. J. (1998). “Efficient Global Optimization of Expensive Black-Box Functions”. *Journal of Global Optimization*, 13, 455–492. [DOI](https://doi.org/10.1023/A:1008306431147).
50. **[V]** Rasmussen, C. E., Williams, C. K. I. (2005; frecuentemente citado como 2006). *Gaussian Processes for Machine Learning*. MIT Press. [DOI](https://doi.org/10.7551/mitpress/3206.001.0001).
51. **[V]** Shahriari, B., Swersky, K., Wang, Z., Adams, R. P., de Freitas, N. (2016). “Taking the Human Out of the Loop: A Review of Bayesian Optimization”. *Proceedings of the IEEE*, 104, 148–175. [DOI](https://doi.org/10.1109/JPROC.2015.2494218).
52. **[V]** Frazier, P. I. (2018). “A Tutorial on Bayesian Optimization”. arXiv. [DOI arXiv](https://doi.org/10.48550/arXiv.1807.02811).
53. **[V]** Clark, C. E. (1961). “The Greatest of a Finite Set of Random Variables”. *Operations Research*, 9, 145–162. [DOI](https://doi.org/10.1287/opre.9.2.145).
54. **[V]** Astudillo, R., Frazier, P. (2019). “Bayesian Optimization of Composite Functions”. *PMLR*, 97, 354–363. [Proceedings](https://proceedings.mlr.press/v97/astudillo19a.html).
55. **[V]** Wu, J., Poloczek, M., Wilson, A. G., Frazier, P. I. (2017). “Bayesian Optimization with Gradients”. *NeurIPS*, 30, 5267–5278. [DOI arXiv](https://doi.org/10.48550/arXiv.1703.04389).
56. **[V]** Laurenceau, J., Sagaut, P. (2008). “Building Efficient Response Surfaces of Aerodynamic Functions with Kriging and Cokriging”. *AIAA Journal*, 46, 498–507. [DOI](https://doi.org/10.2514/1.32308).
57. **[V]** Letham, B., Karrer, B., Ottoni, G., Bakshy, E. (2019). “Constrained Bayesian Optimization with Noisy Experiments”. *Bayesian Analysis*, 14, 495–519. [DOI](https://doi.org/10.1214/18-BA1110).
58. **[V]** Makarova, A. y otros (2022). “Automatic Termination for Hyperparameter Optimization”. *PMLR*, 188, 7/1–21. [Proceedings](https://proceedings.mlr.press/v188/makarova22a.html).
59. **[V]** Ishibashi, H., Karasuyama, M., Takeuchi, I., Hino, H. (2023). “A stopping criterion for Bayesian optimization by the gap of expected minimum simple regrets”. *PMLR*, 206, 6463–6497. [Proceedings](https://proceedings.mlr.press/v206/ishibashi23a.html).
60. **[V]** Eriksson, D., Pearce, M., Gardner, J., Turner, R., Poloczek, M. (2019). “Scalable Global Optimization via Local Bayesian Optimization”. *NeurIPS*, 32, 5496–5507. [DOI arXiv](https://doi.org/10.48550/arXiv.1910.01739).
61. **[V]** Rinnooy Kan, A. H. G., Timmer, G. T. (1987). “Stochastic global optimization methods part II: Multi level methods”. *Mathematical Programming*, 39, 57–78. [DOI](https://doi.org/10.1007/BF02592071).
62. **[V]** Fuhrländer, M., Schöps, S. (2023). “Hermite least squares optimization: a modification of BOBYQA for optimization with limited derivative information”. *Optimization and Engineering*, 24, 2827–2853. [DOI](https://doi.org/10.1007/s11081-023-09795-y).
63. **[V]** Cartis, C., Fiala, J., Marteau, B., Roberts, L. (2019). “Improving the Flexibility and Robustness of Model-based Derivative-free Optimization Solvers”. *ACM Transactions on Mathematical Software*, 45(3), 1–41. [DOI](https://doi.org/10.1145/3338517).
64. **[V]** Dassault Systèmes. “Extended finite element method (XFEM)”. Documentación Abaqus 2026. [URL](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-xfem.htm).
65. **[V]** Dassault Systèmes (2023). “Abaqus Python 3 Update”. [URL](https://3dswym.3dexperience.3ds.com/wiki/simulia-community/abaqus-python-3-update_Jh6mYnf4RwWRxe1OF4pxQw).
