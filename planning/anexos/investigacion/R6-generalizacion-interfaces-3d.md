> **Dosier de investigación R6 — Generalización del criterio acoplado: interfases, uniones adhesivas, compuestos, modo mixto, 3D y cargas no proporcionales.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Generalización de FFMcracking a interfases, compuestos y problemas 3D

## Resumen ejecutivo

La ampliación más útil para un TFM es incorporar **grietas de interfase 2D**, criterios tensionales de modo mixto y propiedades específicas de cada pareja de materiales. Conviene conservar inicialmente la elasticidad lineal, una trayectoria de carga conocida y grietas candidatas predefinidas.

La segunda prioridad es admitir **tensiones residuales y cargas independientes** mediante superposición: el campo tensional es afín y la energía liberada es cuadrática en los factores de carga, pero la resistencia energética puede depender también de ellos si cambia la mixticidad.

La extensión 3D sustituye la longitud por una **superficie de grieta**. Es viable como demostrador limitado, pero requiere controlar topología, coste computacional y limitaciones de Abaqus. La documentación recomienda especialmente superficies cohesivas o VCCT para delaminación; no justifica afirmar que toda grieta de interfase sea imposible con XFEM.

El contacto, la plasticidad, la fatiga y la dinámica requieren modelos adicionales y no deberían incluirse todos en el mismo TFM. Las soluciones analíticas de Mantič, los datos BEM y experimentales de García y colaboradores y los ensayos 3D de Doitrand y Leguillon ofrecen referencias de validación concretas [1, 24, 28, 37].

El README sitúa precisamente la iniciación en interfases y en sólidos 3D entre las funciones futuras (`israelgarcia86/FFMcracking:README.md:19-28`).

## Alcance y formulación común

Sea $\Gamma(\mathbf q)$ la grieta candidata, parametrizada por $\mathbf q$: longitud, orientación, ángulo de despegue, superficie o conjunto de grietas. La generalización conceptual del CC es

$$
t_c=\inf_{\mathbf q}\inf\left\{t\geq0:
f_\sigma(\mathbf x,t)\geq1\ \forall\mathbf x\in\Gamma(\mathbf q),\quad
\Pi_0(t)-\Pi_{\mathbf q}(t)\geq D_{\mathbf q}(t)\right\}.
$$

$\Pi_0-\Pi_{\mathbf q}$ es la energía potencial liberada entre el estado inicial y el estado con la grieta candidata, bajo las **mismas condiciones externas finales**. $D_{\mathbf q}$ es la energía requerida para crearla. En 2D, por unidad de espesor, el área se reduce a una longitud; en 3D debe integrarse sobre el área real. La tenacidad habitual $G_c$ ya corresponde a energía por unidad de área de grieta: no debe duplicarse por contar sus dos caras [52, 53].

Con carga proporcional, elasticidad lineal y resistencia energética independiente de su amplitud, se recupera la minimización de $\max(t_\sigma,t_E)$. No debe suponerse que ambos umbrales siempre se cortan en el óptimo: puede gobernar únicamente la energía [1, 37].

## 1. Grietas de interfase y despegues

### 1.1. Fibra–matriz y partículas

Mantič [1] estudia una inclusión cilíndrica rígida respecto a la matriz, bajo tracción transversal, con una grieta de interfase simétrica descrita por su **semiángulo** $\theta_d$. Predice conjuntamente la carga crítica y la extensión finita inicial. Para radios pequeños obtiene carga crítica proporcional a $a^{-1/2}$ y un semiángulo límite constante; para radios grandes, la longitud y la carga críticas tienden a valores aproximadamente constantes.

Una precisión importante: el artículo de 2009 utiliza un **criterio tensional normal**, mientras que la dependencia de modo mixto entra en la **tenacidad**. No debe atribuírsele automáticamente un criterio cuadrático normal–cortante. Mantič y García [2] amplían el problema a carga transversal biaxial dominada por tracción, incluida compresión secundaria.

García, Mantič y Graciani [3] comparan una grieta con dos despegues simétricos: en los casos estudiados, la configuración asimétrica aparece antes, con diferencias superiores al 10 % en algunos casos. El resultado aconseja **no imponer simetría en la topología de fallo**. García, Paggi y Mantič [4] comparan FFM con zona cohesiva: ambos predicen efecto de tamaño, pero son modelos distintos, no implementaciones equivalentes.

Para partículas esféricas, García y colaboradores [5] utilizan un modelo axisimétrico con contacto. Es una alternativa útil entre la interfase 2D plana y el 3D completo.

**Implementación.**

- Representar una interfase mediante coordenadas locales normal–tangente y parametrizar el despegue por posición y ángulo.
- Asignar propiedades de fractura a la **interfase**, no heredarlas automáticamente de la fibra o de la matriz.
- Resolver explícitamente las configuraciones de uno y dos despegues: la interacción impide obtener, en general, la energía de dos grietas duplicando la de una.
- Evaluar las tracciones del estado sin grieta con signos y orientaciones coherentes en ambos lados.

### 1.2. Tenacidad de interfase, oscilaciones y contacto

Para materiales distintos, los campos de punta pueden presentar una singularidad oscilatoria. La fase de modo mixto depende de una **longitud de referencia**; debe ser la misma que se empleó para calibrar la tenacidad [1, 6]. Una forma fenomenológica de Hutchinson–Suo utilizada por Mantič es

$$
G_c(\psi)=G_{Ic}\left[1+\tan^2\!\left((1-\lambda)(\psi-\psi_0)\right)\right].
$$

$G_{Ic}$, $\lambda$, $\psi_0$ y la definición de $\psi$ requieren calibración y un dominio de aplicación explícito. Las propiedades existentes $\tau_c$ y $G_{c2}$ no definen por sí solas una curva $G_c(\psi)$ única [1, 6].

El modelo abierto, con caras libres de tracción, puede producir una zona de interpenetración matemática próxima a la punta; el modelo de Comninou introduce contacto [7]. La importancia de esta zona depende del contraste y de la carga: no debe asumirse ni que siempre es despreciable ni que siempre invalida el modelo abierto. Mantič [1] justifica su uso para los casos concretos estudiados.

### 1.3. Interfase elástica frágil: LEBIM

En LEBIM, la unión intacta puede representarse mediante muelles distribuidos:

$$
t_n=k_n\llbracket u_n\rrbracket,\qquad
t_t=k_t\llbracket u_t\rrbracket .
$$

Esto incorpora **compliance interfacial** antes de la rotura y permite aproximar una capa delgada sin mallar su espesor. Távara y colaboradores [8] estudiaron despegue fibra–matriz; Cornetti, Mantič y Carpinteri [9] formularon FFM para interfases elásticas; Muñoz-Reja y colaboradores [10–12] trataron biaxialidad, implementación numérica y ensayo *double pull-push*.

La energía almacenada en los muelles intactos debe entrar en $\Pi_0-\Pi_{\mathbf q}$. No debe sumarse de nuevo como disipación cohesiva si el CC ya contabiliza la misma fractura mediante $G_c$. Si se adopta una **ley cohesiva local específica** de muelle lineal que rompe bruscamente, su energía de separación impone una relación entre rigidez y resistencia; esto no debe confundirse con elegir independientemente rigidez, resistencia y tenacidad en una formulación CC.

Muñoz-Reja, Mantič y Távara [13] demostraron equivalencia entre la formulación clásica y PMTE-SC en el problema DCB lineal estudiado, tanto bajo control de fuerza como de desplazamiento. No es una demostración automática de equivalencia para toda geometría y constitución.

### 1.4. Esquinas y deflexión o penetración

Las esquinas bimateriales y multimateriales **pueden** presentar varios exponentes singulares y campos anisótropos [14]. La evaluación numérica debe evitar tomar como valor representativo la tensión exactamente en la singularidad y comprobar convergencia de las integrales y de la condición tensional a lo largo de la grieta finita.

He y Hutchinson [15] estudian deflexión o penetración de una **grieta preexistente** al alcanzar una interfase. Para nucleación CC, la comparación requiere candidatas finitas diferentes —interfacial y penetrante—, cada una con su resistencia y tenacidad. El contraste elástico puede modificar la resistencia incluso sin deflexión [16, 22].

## 2. Uniones adhesivas

Una junta puede fallar en el adhesivo, en cualquiera de sus interfases o por mecanismos competidores. Cada trayectoria necesita su geometría, orientación y datos de fractura. Weißgraeber y Becker [17] desarrollan un modelo FFM de modo mixto; Hell y colaboradores [18] presentan una implementación numérica para *single-lap joints*. Stein y colaboradores [19] amplían el estudio a configuraciones de solape; Carrère y colaboradores [20] y Martin y colaboradores [21] comparan formulaciones CC y modelos de daño o cohesivos. García y Leguillon [22] estudian una entalla en V con capa adhesiva; Le Pavic y colaboradores [23] proponen una evaluación rápida de estructuras adhesivadas.

Una **capa explícita** permite campos variables a través del espesor y rotura dentro del adhesivo, pero encarece la malla. Una **interfase débil** reduce el coste y concentra la compliance en una ley de unión; pierde los gradientes internos que no pueda representar dicha ley. Como aproximación de ingeniería pueden relacionarse rigideces interfaciales con módulo efectivo dividido por espesor, siempre bajo las hipótesis cinemáticas apropiadas.

Doitrand y Leguillon [24] estudian juntas *scarf* con adherentes de acero y adhesivo epoxi. Su criterio tensional usa la máxima razón entre tensión normal o cortante y sus respectivas resistencias; no debe sustituirse sin más por una elipse. La comparación 2D/3D identifica parámetros por ajuste en tracción y contrasta posteriormente la predicción en flexión.

## 3. Laminados y compuestos

En un laminado cross-ply, una grieta transversal puede nacer en la capa $90^\circ$, interactuar con las capas vecinas y detenerse cerca de la interfase. García y colaboradores [25] predicen mediante CC un efecto del espesor de capa: las capas internas más delgadas pueden soportar mayor deformación antes de agrietarse. La resistencia aparente *in situ* no es necesariamente una nueva constante intrínseca del material; refleja también confinamiento, geometría y energía disponible [25, 49].

García y colaboradores [26] incorporan tensiones térmicas residuales; el estudio 3D [27] compara nucleación interior y desde borde libre; los ensayos de García y colaboradores [28] muestran efecto de tamaño y dispersión experimental. Para taladros en laminados existen modelos CC de Camanho y colaboradores [29] y Martin y colaboradores [30]; Reinoso y colaboradores [31] comparan FFM y *phase field*. Para delaminación de borde libre son relevantes Martin y colaboradores [32] y Frey y colaboradores [33].

**Implementación.**

- Almacenar elasticidad, orientación, resistencias y tenacidades **por capa y dirección**.
- Transformar tensiones globales al sistema local y evaluar el plano de fractura correspondiente.
- Un laminado homogeneizado puede servir para respuestas macroscópicas, pero no resuelve por sí solo la competencia entre grieta intralaminar y delaminación.
- La densidad de grietas requiere repetir la evaluación desde estados ya agrietados e incluir interacción entre grietas; no se obtiene de una única predicción de iniciación.

## 4. Modo mixto

Para una normal $\mathbf n$, la tracción inicial es $\mathbf t=\boldsymbol\sigma\mathbf n$. Una opción de criterio combinado es

$$
f_\sigma=
\left(\frac{\langle t_n\rangle_+}{\sigma_c}\right)^2+
\left(\frac{\|\mathbf t_t\|}{\tau_c}\right)^2\geq1
\quad\text{en toda }\Gamma .
$$

Es una **elección de modelo**, no una ley universal. También pueden utilizarse máxima razón normal–cortante, criterios elípticos alternativos o Mohr–Coulomb con corte a tracción. La parte positiva evita tratar compresión normal como apertura, pero **no modela el aumento de resistencia por fricción bajo compresión**. Ese fenómeno necesita una ley y parámetros específicos. Véanse aplicaciones de modo mixto y entallas [17, 24, 34, 50].

Para la energía, cuando la tenacidad varía durante la creación de la grieta,

$$
D_{\mathbf q}(t)=\int_{\Gamma(\mathbf q)}
G_c\!\left(\psi_{\mathbf q,t}(\mathbf x)\right)\,dA.
$$

La fase debe definirse para la creación virtual de cada porción de superficie a la carga final considerada. Mantič [1] integra la tenacidad a lo largo del crecimiento angular virtual. Sustituir esta integral por $A\,G_c(\psi_{\rm punta\ final})$ o por una fase media es una **aproximación adicional**, no una identidad.

**Cálculo FE de mixticidad.**

1. Una integral de apertura/cierre por componentes puede separar trabajos normal y tangencial para una grieta finita, con signos y sistemas locales documentados.
2. VCCT proporciona tasas locales de liberación por modo en una punta o frente; para un salto finito puede requerirse integrar a través de configuraciones intermedias.
3. Integrales de interacción proporcionan información de punta, siempre que sean válidas para material, interfase y versión del solver.
4. Debe comprobarse que la suma de componentes reproduce la energía total y que el resultado converge con malla, longitud de cierre y convención de fase.

Talmon l’Armée y colaboradores [35] estudian expresamente la mixticidad de grietas finitas y la integral de apertura no lineal. La fase de tracciones del estado intacto y la fase de una punta de grieta interfacial no son, en general, intercambiables.

## 5. Tres dimensiones

La incógnita es ahora una **superficie**, posiblemente con varios frentes. El criterio tensional debe verificarse en toda ella y la energía requerida integrarse sobre su área. Leguillon [36] aborda la extensión 3D bajo hipótesis restrictivas; García y colaboradores [27] estudian grietas transversales 3D y Doitrand y colaboradores [38] el inicio de daño en compuestos tejidos.

Doitrand y Leguillon [37] usan isocontornos de tensión normal para construir familias de grietas planas en una interfase epoxi/aluminio bajo flexión a cuatro puntos. Es una reducción útil del espacio de búsqueda, **no una garantía general de forma óptima**: el propio trabajo distingue casos gobernados por energía en los que la forma ya no queda determinada de manera general por el isocontorno crítico.

**Abaqus.** La documentación consultada para 2025/2026 admite XFEM en sólidos 3D, pero exige refinamiento suficiente; limita los campos asintóticos estacionarios a elasticidad isótropa y señala, entre otras restricciones, que un elemento enriquecido no puede ser cortado por más de una grieta y que los elementos sólidos compuestos no están soportados [A1–A2]. Las superficies cohesivas y VCCT se indican como opciones adecuadas para delaminación interfacial [A1, A3].

**Inferencia de diseño:** una grieta exactamente coincidente con una frontera entre materiales debe considerarse un riesgo de implementación XFEM, no una prohibición universal demostrada por esas páginas. Para un primer desarrollo interfacial es más controlable una malla conforme con nodos o superficies duplicados y liberación prescrita de la zona candidata. Debe comprobarse la versión concreta de Abaqus disponible.

## 6. Cargas no proporcionales y tensiones residuales

Con un estado residual fijo y una carga mecánica escalada por $t$, la elasticidad lineal permite escribir

$$
\boldsymbol\sigma(\mathbf x,t)
=\boldsymbol\sigma^{r}(\mathbf x)+t\,\boldsymbol\sigma^{m}(\mathbf x),
\qquad
\Delta\Pi_{\mathbf q}(t)=A_{\mathbf q}t^2+B_{\mathbf q}t+C_{\mathbf q}.
$$

$B_{\mathbf q}$ es el término de acoplamiento y $C_{\mathbf q}$ permite liberación de energía incluso en $t=0$. El **campo** tensional es afín, pero un criterio combinado puede no ser monótono. Si $G_c$ depende de una fase que cambia con $t$, también cambia el término resistente: no basta resolver una única ecuación cuadrática.

**Conteo FE**, contando soluciones de estados independientes, no necesariamente trabajos separados:

- Carga proporcional sin residual: una solución intacta compartida y una agrietada por candidato.
- Residual fijo más una carga mecánica: dos estados base intactos compartidos y dos agrietados por candidato, si los términos cruzados se calculan con las formas bilineales correctas.
- Si solo se dispone de una evaluación escalar de energía como caja negra, pueden usarse $t=0,1,-1$: tres evaluaciones por configuración para reconstruir el polinomio.
- Con $m$ cargas independientes y un estado fijo: $m+1$ estados base por configuración. Sin trayectoria de carga prescrita se obtiene una superficie de fallo en el espacio de cargas, no un único factor crítico.

Estos conteos presuponen superposición válida, idénticas condiciones y una solución intacta reutilizable; si cada candidata exige una malla distinta, puede ser necesario recalcularla. El balance debe incluir cargas, desplazamientos impuestos y deformaciones térmicas. La reciprocidad basada solo en contorno no debe trasladarse a eigenstrain térmico sin comprobar sus términos adicionales.

La importancia práctica está documentada en laminados [26] y cerámicas con tensiones residuales [39]; para patrones térmicos, véase [40]. En el material concreto estudiado por García y colaboradores [26], omitir las tensiones residuales sobreestimó en más del 100 % la deformación crítica de los primeros inicios: no es un porcentaje universal.

## 7. No linealidades y otras extensiones

- **Contacto unilateral:** puede cambiar el conjunto de contacto; con precarga o cambios de estado no es válida la superposición general. En casos proporcionalmente homogéneos particulares puede mantenerse una ley de escala, pero debe demostrarse. Contacto sin fricción acotado podría ser una segunda fase del TFM.
- **Fricción y plasticidad:** introducen historia y, en general, disipación. La diferencia de potencial elástico no representa por sí sola el balance completo. Leguillon y Yosibash [41] consideran zona dañada o plástica pequeña; Doitrand y Sapora [42] estudian una implementación no lineal con contacto y comportamiento material no lineal.
- **Hiperelasticidad:** puede conservar potencial, pero no la superposición ni necesariamente la escala cuadrática [43].
- **Dinámica:** exige considerar inercia, velocidad y energía cinética [44, 45].
- **Fatiga:** necesita parámetros y leyes cíclicas adicionales [46, 47].
- **Dispersión:** Weibull y CC pueden aportar explicaciones complementarias; una capa estadística simple podría ser un complemento, no una validación de la física de fractura [48].

**Alcance recomendado:** interfase 2D lineal y modo mixto; tensiones residuales si queda tiempo. Dejar fricción, plasticidad general, dinámica y fatiga fuera del núcleo del TFM.

## 8. Síntesis de diseño priorizada

1. **Separar geometría, material, criterio y backend FE.** Una candidata debe describir trayectoria o superficie, materiales a sus lados, cuadratura y topología.
2. **Añadir interfase 2D conforme.** Permite validar despegues y competición entre configuraciones sin depender de que XFEM corte exactamente una frontera.
3. **Añadir tracción combinada y tenacidad de modo mixto como estrategias independientes.** Registrar sistema local, referencia de fase y método de partición.
4. **Añadir estados base y términos cruzados.** Desbloquea tensiones térmicas y trayectorias mecánicas conocidas.
5. **Añadir capas y grietas competidoras.** Cada material e interfase requiere propiedades propias.
6. **Solo después, un demostrador 3D.** Limitar inicialmente las formas a una familia reproducible y comparar con una referencia publicada.

## Tabla de extensiones

En la columna FE, los estados intactos se comparten cuando la geometría y la malla lo permiten.

| Extensión | Concepto físico nuevo | Cambio tensional | Cambio energético | Análisis FE por candidato | Viabilidad con Abaqus XFEM | Dificultad | Fuente |
|---|---|---|---|---|---|---|---|
| Interfase 2D | Dos materiales, despegue angular | Tracciones locales; propiedades interfaciales | Área de interfase y $G_c$ propio | 1; intacto compartido | Riesgo en frontera exacta; preferible malla conforme | Media | [1–3], [A1] |
| Modo mixto | Apertura y cortante | Añadir $\tau_c$ y ley combinada | $G_c(\psi)$; partición y referencia de fase | 1 con apertura finita apropiada; más estados para integrar la evolución de $\psi$ | Depende de método y material | Media–alta | [1, 6, 35] |
| LEBIM | Compliance de unión | Ley de tracción de interfase | Incluir energía almacenada en muelles | 1, si el estado es lineal | Superficies o elementos interfaciales son alternativa natural | Media | [8–13] |
| Laminado capa a capa | Anisotropía y confinamiento | Resistencias y orientaciones por capa | Tenacidades por trayectoria | 1 por candidata | Posible en volumen; restricciones de elementos y contornos | Media–alta | [25, 27, 49] |
| Residual térmico | Eigenstrain fijo | Campo afín, no necesariamente umbral monótono | Polinomio con términos cruzados | 2 estados base; o 3 evaluaciones escalares | Factible si la formulación y energía se verifican | Media | [26, 39] |
| $m$ cargas independientes | Trayectoria multidimensional | Evaluar sobre la trayectoria | Forma cuadrática y posible $\psi(t)$ variable | $m+1$ con residual fijo | Posible bajo hipótesis lineales | Alta | [26, 35] |
| Superficie 3D | Área y frente espacial | Condición en toda la superficie | Integral sobre área; posible modo III | 1 por forma en el caso proporcional simple | Sólidos 3D; limitaciones [A1–A2] | Alta | [27, 36–38] |
| Contacto/fricción | Cierre y deslizamiento | Compresión y rozamiento | Contacto y posible disipación | Múltiples soluciones por carga y candidata | Contacto XFEM disponible; requiere validación | Alta | [5, 7, A1] |
| Plasticidad/dinámica/fatiga | Historia, disipación, ciclos o inercia | Ley dependiente del estado | Balance e historia adicionales | Múltiples análisis e incrementos | Capacidades del solver no equivalen a CC validado | Muy alta | [41–47] |

## Casos de validación propuestos

| Caso | Referencia y valor verificable | Uso y cautela |
|---|---|---|
| Despegue cilíndrico | Mantič [1], tablas 1 y 3: carbono/epoxi equivalente en deformación plana, $E_1=13.0$ GPa, $\nu_1=0.20$, $E_2=2.79$ GPa, $\nu_2=0.33$; $\lambda=0.3$, ángulo de referencia $0.1^\circ$. Se tabulan $\theta_{\min}^{E}=50.7^\circ$, $g=0.70$ y $\gamma_{\rm th}=2.6$. | Para $\gamma=5$, el escenario energético da $\theta_c=50.7^\circ$ y, usando el $g$ redondeado, $\sigma_\infty^c/\sigma_c\approx5\sqrt{0.70}=4.18$. Es una **deducción** de la ecuación publicada, no un dato experimental. |
| Uno frente a dos despegues | García y colaboradores [3]: la configuración de un despegue necesita menor carga que la simétrica doble; en algunos casos la diferencia supera el 10 %. | Validar ambas topologías sin imponer simetría; no extrapolar el porcentaje a cualquier material. |
| Energía en cross-ply | García y colaboradores [28], ecuación 5 y figura B.8: para AS4/8852, $a/t_{90}=0.727273$ da $\widehat G=1.67914$, con $\widehat G=G/(E_{22}\varepsilon_{yy}^2t_{90})$. | Comparar primero la **tasa diferencial** con BEM; integrar después para obtener la energía de un salto finito. |
| Ensayos cross-ply | [28], tabla A.2: probeta 1-1, $2t_{90}=0.201$ mm y primera grieta a $0.6766\%$; probeta 10-1, $1.899$ mm y $0.2000\%$. | Son observaciones individuales, no predicciones deterministas. Usar el conjunto y su dispersión; las probetas tienen $t_0/t_{90}=2$. |
| Residual térmico | [28], tabla 1: AS4/8852, $E_{22}=9.239$ GPa, $\alpha_1=-1\times10^{-6}/^\circ$C, $\alpha_2=26\times10^{-6}/^\circ$C y $\Delta T=-157^\circ$C. | Verificar superposición y término cruzado; comparar después con resultados térmicos de [26]. |
| Junta scarf | [24]: ajuste 2D $G_c=0.085$ MPa·mm, $\sigma_c=26.7$ MPa, $\tau_c=15.2$ MPa; ajuste 3D $0.090$ MPa·mm, $26.7$ MPa y $10.2$ MPa. | Son **parámetros ajustados**, no cargas críticas independientes. La aplicación posterior en flexión constituye la comparación ciega publicada. |
| Flexión 3D epoxi/aluminio | [37]: el preprint HAL indica para la interfase pulida $G_c=0.055$ MPa·mm y $\sigma_c=9.45$ MPa en §5.1/fig. 7; §5.2/fig. 11 menciona $0.051$ MPa·mm. | Existe esa discrepancia en el manuscrito consultado: comprobar la versión final antes de fijar un valor de referencia. |
| Grieta circular 3D | Cornetti y Sapora [51]. | Referencia analítica de avance finito de una grieta preexistente; no valida por sí sola la nucleación desde un sólido intacto. |

## Afirmaciones clave y confianza

| Afirmación | Confianza y límite |
|---|---|
| La tenacidad interfacial puede depender de la fase de modo mixto. | **Alta**; la fase y su longitud de referencia deben definirse [1, 6]. |
| El CC necesita condición tensional y energética sobre una grieta finita. | **Alta** dentro de la formulación adoptada [52, 53]. |
| Dos despegues simétricos pueden perder frente a uno asimétrico. | **Alta para los casos de [3]**; no universal. |
| La energía con residual fijo es cuadrática en una carga mecánica. | **Alta bajo elasticidad lineal y condiciones compatibles**; no implica que $G_c(\psi(t))$ sea constante. |
| Los isocontornos determinan siempre la grieta 3D óptima. | **Baja**; son una hipótesis útil y tienen excepciones [37]. |
| XFEM está universalmente prohibido en una interfase bimaterial. | **No demostrado** por la documentación consultada; sí existe un riesgo y hay alternativas recomendadas [A1–A3]. |
| Una primera extensión 2D con interfase conforme y CC externo es abordable. | **Media**; es una recomendación de diseño, pendiente de implementación y validación. |

# Bibliografía verificada

**Estado V:** metadatos contrastados con Crossref, editorial o repositorio institucional. La verificación bibliográfica no implica acceso íntegro a todos los artículos.

1. **V** Mantič, V. (2009). “Interface crack onset at a circular cylindrical inclusion under a remote transverse tension. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 46, 1287–1304. [DOI](https://doi.org/10.1016/j.ijsolstr.2008.10.036).
2. **V** Mantič, V., García, I.G. (2012). “Crack onset and growth at the fibre–matrix interface under a remote biaxial transverse load. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 49, 2273–2290. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.023).
3. **V** García, I.G., Mantič, V., Graciani, E. (2015). “Debonding at the fibre–matrix interface under remote transverse tension. One debond or two symmetric debonds?”. *European Journal of Mechanics – A/Solids*, 53, 75–88. [DOI](https://doi.org/10.1016/j.euromechsol.2015.02.007).
4. **V** García, I.G., Paggi, M., Mantič, V. (2014). “Fiber-size effects on the onset of fiber–matrix debonding under transverse tension: A comparison between cohesive zone and finite fracture mechanics models”. *Engineering Fracture Mechanics*, 115, 96–110. [DOI](https://doi.org/10.1016/j.engfracmech.2013.10.014).
5. **V** García, I.G., Mantič, V., Graciani, E. (2015). “A model for the prediction of debond onset in spherical-particle-reinforced composites under tension. Application of a coupled stress and energy criterion”. *Composites Science and Technology*, 106, 60–67. [DOI](https://doi.org/10.1016/j.compscitech.2014.10.010).
6. **V** Hutchinson, J.W., Suo, Z. (1991; frecuentemente citado como 1992). “Mixed Mode Cracking in Layered Materials”. *Advances in Applied Mechanics*, 29, 63–191. [DOI](https://doi.org/10.1016/S0065-2156(08)70164-9).
7. **V** Comninou, M. (1977). “The Interface Crack”. *Journal of Applied Mechanics*, 44, 631–636. [DOI](https://doi.org/10.1115/1.3424148).
8. **V** Távara, L., Mantič, V., Graciani, E., París, F. (2011). “BEM analysis of crack onset and propagation along fiber–matrix interface under transverse tension using a linear elastic–brittle interface model”. *Engineering Analysis with Boundary Elements*, 35, 207–222. [DOI](https://doi.org/10.1016/j.enganabound.2010.08.006).
9. **V** Cornetti, P., Mantič, V., Carpinteri, A. (2012). “Finite Fracture Mechanics at elastic interfaces”. *International Journal of Solids and Structures*, 49, 1022–1032. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.01.002).
10. **V** Muñoz-Reja, M., Távara, L., Mantič, V., Cornetti, P. (2016). “Crack onset and propagation at fibre–matrix elastic interfaces under biaxial loading using finite fracture mechanics”. *Composites Part A*, 82, 267–278. [DOI](https://doi.org/10.1016/j.compositesa.2015.09.023).
11. **V** Muñoz-Reja, M., Távara, L., Mantič, V., Cornetti, P. (2020). “A numerical implementation of the Coupled Criterion of Finite Fracture Mechanics for elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 108, 102607. [DOI](https://doi.org/10.1016/j.tafmec.2020.102607).
12. **V** Muñoz-Reja, M., Cornetti, P., Távara, L., Mantič, V. (2020). “Interface crack model using finite fracture mechanics applied to the double pull-push shear test”. *International Journal of Solids and Structures*, 188–189, 56–73. [DOI](https://doi.org/10.1016/j.ijsolstr.2019.09.008).
13. **V** Muñoz-Reja, M., Mantič, V., Távara, L. (2022). “Comparative analytical study of the coupled criterion and the principle of minimum total energy with stress condition applied to linear elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 119, 103274. [DOI](https://doi.org/10.1016/j.tafmec.2022.103274).
14. **V** Barroso, A., Mantič, V., París, F. (2003). “Singularity analysis of anisotropic multimaterial corners”. *International Journal of Fracture*, 119, 1–23. [DOI](https://doi.org/10.1023/A:1023937819943).
15. **V** He, M.-Y., Hutchinson, J.W. (1989). “Crack deflection at an interface between dissimilar elastic materials”. *International Journal of Solids and Structures*, 25, 1053–1067. [DOI](https://doi.org/10.1016/0020-7683(89)90021-8).
16. **V** Leguillon, D., Martin, E. (2013; en línea 2012). “The strengthening effect caused by an elastic contrast—part I: the bimaterial case”. *International Journal of Fracture*, 179, 157–167. [DOI](https://doi.org/10.1007/s10704-012-9787-y).
17. **V** Weißgraeber, P., Becker, W. (2013). “Finite Fracture Mechanics model for mixed mode fracture in adhesive joints”. *International Journal of Solids and Structures*, 50, 2383–2394. [DOI](https://doi.org/10.1016/j.ijsolstr.2013.03.012).
18. **V** Hell, S., Weißgraeber, P., Felger, J., Becker, W. (2014). “A coupled stress and energy criterion for the assessment of crack initiation in single lap joints: A numerical approach”. *Engineering Fracture Mechanics*, 117, 112–126. [DOI](https://doi.org/10.1016/j.engfracmech.2014.01.012).
19. **V** Stein, N., Weißgraeber, P., Becker, W. (2015). “A model for brittle failure in adhesive lap joints of arbitrary joint configuration”. *Composite Structures*, 133, 707–718. [DOI](https://doi.org/10.1016/j.compstruct.2015.07.100).
20. **V** Carrère, N., Martin, E., Leguillon, D. (2015). “Comparison between models based on a coupled criterion for the prediction of the failure of adhesively bonded joints”. *Engineering Fracture Mechanics*, 138, 185–201. [DOI](https://doi.org/10.1016/j.engfracmech.2015.03.004).
21. **V** Martin, E., Vandellos, T., Leguillon, D., Carrère, N. (2016). “Initiation of edge debonding: coupled criterion versus cohesive zone model”. *International Journal of Fracture*, 199, 157–168. [DOI](https://doi.org/10.1007/s10704-016-0101-2).
22. **V** García, I.G., Leguillon, D. (2012). “Mixed-mode crack initiation at a V-notch in presence of an adhesive joint”. *International Journal of Solids and Structures*, 49, 2138–2149. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.018).
23. **V** Le Pavic, J., Stamoulis, G., Bonnemains, T., Da Silva, D., Thévenet, D. (2019; en línea 2018). “Fast failure prediction of adhesively bonded structures using a coupled stress-energetic failure criterion”. *Fatigue & Fracture of Engineering Materials & Structures*, 42, 627–639. [DOI](https://doi.org/10.1111/ffe.12938).
24. **V** Doitrand, A., Leguillon, D. (2018). “Comparison between 2D and 3D applications of the coupled criterion to crack initiation prediction in scarf adhesive joints”. *International Journal of Adhesion and Adhesives*, 85, 69–76. [DOI](https://doi.org/10.1016/j.ijadhadh.2018.05.022).
25. **V** García, I.G., Mantič, V., Blázquez, A., París, F. (2014). “Transverse crack onset and growth in cross-ply $[0/90]_s$ laminates under tension. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 51, 3844–3856. [DOI](https://doi.org/10.1016/j.ijsolstr.2014.06.015).
26. **V** García, I.G., Mantič, V., Blázquez, A. (2018). “The effect of residual thermal stresses on transverse cracking in cross-ply laminates: an application of the coupled criterion of the finite fracture mechanics”. *International Journal of Fracture*, 211, 61–74. [DOI](https://doi.org/10.1007/s10704-018-0276-9).
27. **V** García, I.G., Carter, B.J., Ingraffea, A.R., Mantič, V. (2016). “A numerical study of transverse cracking in cross-ply laminates by 3D finite fracture mechanics”. *Composites Part B*, 95, 475–487. [DOI](https://doi.org/10.1016/j.compositesb.2016.03.023).
28. **V** García, I.G., Justo, J., Simon, A., Mantič, V. (2019). “Experimental study of the size effect on transverse cracking in cross-ply laminates and comparison with the main theoretical models”. *Mechanics of Materials*, 128, 24–37. [DOI](https://doi.org/10.1016/j.mechmat.2018.09.006).
29. **V** Camanho, P.P., Erçin, G.H., Catalanotti, G., Mahdi, S., Linde, P. (2012). “A finite fracture mechanics model for the prediction of the open-hole strength of composite laminates”. *Composites Part A*, 43, 1219–1225. [DOI](https://doi.org/10.1016/j.compositesa.2012.03.004).
30. **V** Martin, E., Leguillon, D., Carrère, N. (2012). “A coupled strength and toughness criterion for the prediction of the open hole tensile strength of a composite plate”. *International Journal of Solids and Structures*, 49, 3915–3922. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.08.020).
31. **V** Reinoso, J., Arteiro, A., Paggi, M., Camanho, P. (2017). “Strength prediction of notched thin ply laminates using finite fracture mechanics and the phase field approach”. *Composites Science and Technology*, 150, 205–216. [DOI](https://doi.org/10.1016/j.compscitech.2017.07.020).
32. **V** Martin, E., Leguillon, D., Carrère, N. (2010). “A twofold strength and toughness criterion for the onset of free-edge shear delamination in angle-ply laminates”. *International Journal of Solids and Structures*, 47, 1297–1305. [DOI](https://doi.org/10.1016/j.ijsolstr.2010.01.018).
33. **V** Frey, C., Dölling, S., Leštáková, M., Becker, W. (2021). “Free-edge crack onset induced by thermal loading”. *International Journal of Solids and Structures*, 230–231, 111160. [DOI](https://doi.org/10.1016/j.ijsolstr.2021.111160).
34. **V** Sapora, A., Cornetti, P., Carpinteri, A. (2013). “A Finite Fracture Mechanics approach to V-notched elements subjected to mixed-mode loading”. *Engineering Fracture Mechanics*, 97, 216–226. [DOI](https://doi.org/10.1016/j.engfracmech.2012.11.006).
35. **V** Talmon l’Armée, A., Hell, S., Rosendahl, P.L., Felger, J., Becker, W. (2017). “Nonlinear crack opening integral: Mode mixity for finite cracks”. *Engineering Fracture Mechanics*, 186, 283–299. [DOI](https://doi.org/10.1016/j.engfracmech.2017.10.006).
36. **V** Leguillon, D. (2014). “An attempt to extend the 2D coupled criterion for crack nucleation in brittle materials to the 3D case”. *Theoretical and Applied Fracture Mechanics*, 74, 7–17. [DOI](https://doi.org/10.1016/j.tafmec.2014.05.004).
37. **V** Doitrand, A., Leguillon, D. (2018). “3D application of the coupled criterion to crack initiation prediction in epoxy/aluminum specimens under four point bending”. *International Journal of Solids and Structures*, 143, 175–182. [DOI](https://doi.org/10.1016/j.ijsolstr.2018.03.005); [preprint HAL](https://hal.sorbonne-universite.fr/hal-01741801).
38. **V** Doitrand, A., Fagiano, C., Carrère, N., Chiaruttini, V., Hirsekorn, M. (2017). “Damage onset modeling in woven composites based on a coupled stress and energy criterion”. *Engineering Fracture Mechanics*, 169, 189–200. [DOI](https://doi.org/10.1016/j.engfracmech.2016.11.021).
39. **V** Leguillon, D., Martin, E., Ševeček, O., Bermejo, R. (2015). “Application of the coupled stress-energy criterion to predict the fracture behaviour of layered ceramics designed with internal compressive stresses”. *European Journal of Mechanics – A/Solids*, 54, 94–104. [DOI](https://doi.org/10.1016/j.euromechsol.2015.06.008).
40. **V** Leguillon, D. (2013). “A simple model of thermal crack pattern formation using the coupled criterion”. *Comptes Rendus. Mécanique*, 341, 538–546. [DOI](https://doi.org/10.1016/j.crme.2013.04.002).
41. **V** Leguillon, D., Yosibash, Z. (2017). “Failure initiation at V-notch tips in quasi-brittle materials”. *International Journal of Solids and Structures*, 122–123, 1–13. [DOI](https://doi.org/10.1016/j.ijsolstr.2017.05.036).
42. **V** Doitrand, A., Sapora, A. (2020). “Nonlinear implementation of Finite Fracture Mechanics: A case study on notched Brazilian disk samples”. *International Journal of Non-Linear Mechanics*, 119, 103245. [DOI](https://doi.org/10.1016/j.ijnonlinmec.2019.103245).
43. **V** Rosendahl, P.L., Staudt, Y., Schneider, A.P., Schneider, J., Becker, W. (2019). “Nonlinear elastic finite fracture mechanics: Modeling mixed-mode crack nucleation in structural glazing silicone sealants”. *Materials & Design*, 182, 108057. [DOI](https://doi.org/10.1016/j.matdes.2019.108057).
44. **V** Doitrand, A., Molnár, G., Leguillon, D., Martin, E., Carrère, N. (2022). “Dynamic crack initiation assessment with the coupled criterion”. *European Journal of Mechanics – A/Solids*, 93, 104483. [DOI](https://doi.org/10.1016/j.euromechsol.2021.104483).
45. **V** Chao Correas, A., Cornetti, P., Corrado, M., Sapora, A. (2023; en línea 2022). “Finite Fracture Mechanics extension to dynamic loading scenarios”. *International Journal of Fracture*, 239, 149–165. [DOI](https://doi.org/10.1007/s10704-022-00655-x).
46. **V** Sapora, A., Cornetti, P., Campagnolo, A., Meneghetti, G. (2020). “Fatigue limit: Crack and notch sensitivity by Finite Fracture Mechanics”. *Theoretical and Applied Fracture Mechanics*, 105, 102407. [DOI](https://doi.org/10.1016/j.tafmec.2019.102407).
47. **V** Mirzaei, A.M., Cornetti, P., Sapora, A. (2023). “A novel Finite Fracture Mechanics approach to assess the lifetime of notched components”. *International Journal of Fatigue*, 173, 107659. [DOI](https://doi.org/10.1016/j.ijfatigue.2023.107659).
48. **V** Leguillon, D., Martin, E., Lafarie-Frénot, M.-C. (2015). “Flexural vs. tensile strength in brittle materials”. *Comptes Rendus. Mécanique*, 343, 275–281. [DOI](https://doi.org/10.1016/j.crme.2015.02.003).
49. **V** Camanho, P.P., Dávila, C.G., Pinho, S.T., Iannucci, L., Robinson, P. (2006). “Prediction of in situ strengths and matrix cracking in composites under transverse tension and in-plane shear”. *Composites Part A*, 37, 165–176. [DOI](https://doi.org/10.1016/j.compositesa.2005.04.023).
50. **V** Cornetti, P., Sapora, A., Carpinteri, A. (2013). “Mode mixity and size effect in V-notched structures”. *International Journal of Solids and Structures*, 50, 1562–1582. [DOI](https://doi.org/10.1016/j.ijsolstr.2013.01.026).
51. **V** Cornetti, P., Sapora, A. (2019). “Penny-shaped cracks by Finite Fracture Mechanics”. *International Journal of Fracture*, 219, 153–159. [DOI](https://doi.org/10.1007/s10704-019-00383-9).
52. **V** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics – A/Solids*, 21, 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
53. **V** Cornetti, P., Pugno, N., Carpinteri, A., Taylor, D. (2006). “Finite fracture mechanics: a coupled stress and energy failure criterion”. *Engineering Fracture Mechanics*, 73, 2021–2033. [DOI](https://doi.org/10.1016/j.engfracmech.2006.03.010).

### Documentación técnica

- **A1.** Abaqus 2026, [Modeling Discontinuities as an Enriched Feature Using XFEM](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm).
- **A2.** Abaqus 2026, [Extended finite element method: teoría y enriquecimiento](https://docs.software.vt.edu/abaqusv2026/English/SIMACAETHERefMap/simathe-c-xfem.htm).
- **A3.** Abaqus 2025, [Crack Propagation Analysis: superficies y VCCT](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-crackpropagation.htm).
- **A4.** Abaqus 2025, [The extended finite element method: Abaqus/CAE](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-c-engconcxfemoverview.htm).
