> **Dosier de investigación R5 — Generalización del criterio acoplado: concentradores en medio homogéneo, parametrización de la grieta y variantes del criterio.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Generalización de FFMcracking a concentradores y grietas en 2D

## Resumen ejecutivo

1. La generalización debe optimizar **la configuración completa de grieta** —posición, dirección, longitud y número de grietas—, no sólo su longitud. El mínimo de la tensión o el máximo de liberación de energía, por separado, no garantizan la configuración crítica del Criterio Acoplado (CC) [1,2].

2. En un concentrador suave, la tensión permanece finita y la energía incremental tiende a cero al reducir la grieta. En una entalla en V, la tensión diverge y la energía incremental también tiende a cero, pero con exponentes distintos. En una grieta existente, el límite de incremento infinitesimal recupera Griffith; una minimización que admita saltos finitos no tiene por qué coincidir exactamente con él [3,14,21].

3. La condición **puntual en todo el camino** y la condición **promediada** son modelos diferentes. La segunda puede admitir parte del camino bajo compresión. No debe sustituirse una por otra sin identificar la hipótesis y volver a validar [2,4].

4. La estabilidad posterior no se deduce sólo del mínimo de la envolvente. Hay que comparar la tasa de liberación **instantánea** $G$ con $G_c$, considerar el control de carga y seguir la evolución posterior. Una iniciación por salto puede ir seguida de propagación adicional o arresto [2,8].

5. Las comprobaciones de mayor valor para el TFM son: Kirsch e Inglis; entalla en V y modo mixto de Yosibash; flexión sin entalla; competencia de una y dos grietas; y los ensayos de PMMA del grupo de Sevilla. Las cargas experimentales disponibles incluyen **20 307 N** para una placa con agujero de $0{,}5$ mm y **301 N** para una probeta V en flexión mixta [16,34].

6. Como alcance incremental, conviene implementar primero geometrías suaves y V con una grieta recta; después ubicación y dirección variables; y sólo luego polilíneas, varias grietas y contacto. La mixticidad de $G_c$ debe ser una opción calibrada, no una consecuencia automática de la isotropía.

**Alcance y evidencia.** Se acepta la descripción del código proporcionada por el solicitante; no se ha auditado su implementación local ni se ha ejecutado Abaqus. El README público declara la evaluación de geometrías fijadas y la optimización de longitud con origen y dirección conocidos, y presenta la optimización de ubicación y dirección como futura: `israelgarcia86/FFMcracking:README.md:17-25`.

---

## 1. Taxonomía de concentradores y comportamiento del CC

### 1.1. Formulación común

Para una configuración admisible $\Gamma$, sea $D_\Gamma=\Pi_0-\Pi_\Gamma$ la disminución de energía potencial entre los estados sin y con grieta, y $L_\Gamma$ la **longitud física total nueva**. Para espesor $b$ y tenacidad constante:

$$
\bar G_\Gamma=\frac{D_\Gamma}{bL_\Gamma},\qquad
\bar G_\Gamma\geq G_c.
$$

Bajo carga proporcional $t\geq0$, elasticidad lineal y geometría fija, las tensiones escalan como $t$ y $D_\Gamma$ como $t^2$. Si las tensiones normales unitarias son positivas en todo el camino:

$$
t_{\rm SC}(\Gamma)=
\frac{\sigma_c}{\min_{\mathbf x\in\Gamma}\sigma^0_{nn}(\mathbf x)},
\qquad
t_{\rm EC}(\Gamma)=
\sqrt{\frac{bG_cL_\Gamma}{D_\Gamma(1)}}.
$$

Por tanto,

$$
t_c=\min_{\Gamma\in\mathcal A}
\max\{t_{\rm SC}(\Gamma),t_{\rm EC}(\Gamma)\}.
$$

La igualdad de ambos umbrales es frecuente para una familia anidada con curvas monótonas, **pero no es general**: el mínimo puede estar en un extremo o estar gobernado sólo por energía [2, §§2.2–2.6]. Si el campo normal unitario es no positivo en algún tramo, esa candidata no cumple el criterio exclusivamente normal a ningún factor positivo finito.

La longitud de Irwin y una medida posible de fragilidad son:

$$
\ell_c=\frac{E'G_c}{\sigma_c^2}
      =\left(\frac{K_{Ic}}{\sigma_c}\right)^2,\quad
E'=
\begin{cases}
E & \text{tensión plana},\\
E/(1-\nu^2) & \text{deformación plana},
\end{cases}
\qquad
\beta=\frac{L_{\rm geom}}{\ell_c}.
$$

La literatura también usa raíces o factores de $\beta$; debe indicarse siempre la convención [1,2].

### 1.2. Concentradores no singulares

**Taladro circular.** En una placa infinita sometida a tensión remota $\sigma_\infty$, sobre el radio perpendicular a la carga, Kirsch da:

$$
\sigma_{nn}^0(r)=\sigma_\infty
\left[1+\frac12\left(\frac Rr\right)^2+
\frac32\left(\frac Rr\right)^4\right],
\quad r\ge R.
$$

Vale $3\sigma_\infty$ en el borde y disminuye hacia $\sigma_\infty$. Para una grieta corta que parte de él, $\bar G\propto\ell$ y $t_{\rm EC}\propto\ell^{-1/2}$; el umbral tensional parte de un valor finito. Habitualmente el mínimo está próximo al cruce de curvas. Para el problema ideal de placa infinita, al aumentar $R/\ell_c$ la resistencia remota tiende hacia $\sigma_c/3$; al disminuirlo tiende hacia $\sigma_c$ [5–7]. Estos límites no son leyes universales para placas finitas o cargas arbitrarias.

Sapora et al. comparan configuraciones de una y dos grietas para el taladro ideal y presentan ensayos en PMMA y GPPS [7]. Rosendahl et al. muestran que la flexión en el plano puede favorecer una grieta unilateral [9]. Una condición de simetría no puede, por tanto, imponerse antes de comparar ramas.

**Elipse, U y entallas romas.** La tensión en la raíz es finita; influyen el radio local, el gradiente y el ligamento. Para una elipse de semiejes $a$ horizontal y $b_e$ vertical, traccionada verticalmente, $K_t=1+2a/b_e$ y $\rho=b_e^2/a$ en sus extremos. Weißgraeber et al. proporcionan una solución de FFM y factores de intensidad para agujeros elípticos [10]. En una V redondeada, $\ell\ll\rho$ ve una raíz suave, mientras que para $\rho\ll\ell$ puede aparecer un régimen aproximadamente singular; la validez depende también del tamaño de la entalla [11,12,15,17].

**Cavidades y poros.** No basta con buscar el punto de mayor tensión: un poro cercano a un borde puede competir mediante una grieta en el ligamento, otra en el lado opuesto o ambas. Doitrand y Leguillon encuentran que la rama preferida depende del ligamento y de $\ell_c$ respecto al diámetro [42]. Esto exige comparar configuraciones completas.

**Flexión de probetas lisas.** Existe gradiente sin entalla. Cornetti et al. obtienen, para su modelo promediado y su idealización de flexión a tres puntos bajo fuerza, un efecto de tamaño y una resistencia aparente que crece como $h^{-1/4}$ en su límite de tamaño pequeño [4, pp. 2027–2032]. Es una predicción del modelo, no una ley universal ni una justificación para extrapolar fuera de elasticidad lineal.

### 1.3. Singularidades débiles: V y esquinas reentrantes

Para una V homogénea con un solo modo singular dominante:

$$
\sigma^0_{nn}(r,\theta)=K\,a(\theta)r^{\lambda-1},
\qquad \frac12<\lambda<1,
$$

donde $K$ es un factor de intensidad generalizado. Para una grieta corta en una dirección fijada, una representación asintótica es:

$$
\frac{D(\ell)}b=
\frac{K^2}{E'}H(\theta)\ell^{2\lambda},\qquad H>0.
$$

Así, $\bar G\propto\ell^{2\lambda-1}$, mientras el umbral tensional crece como $\ell^{1-\lambda}$ y el energético decrece como $\ell^{1/2-\lambda}$. Bajo estas hipótesis, ambos se cruzan en [3,14]:

$$
\ell_{\rm puntual}=\frac{a(\theta)^2}{H(\theta)}\ell_c,
\qquad
K_c\propto \sigma_c^{\,2\lambda-1}(E'G_c)^{\,1-\lambda}.
$$

En geometrías semejantes grandes respecto a $\ell_c$, la tensión nominal crítica escala como $L_{\rm geom}^{\,\lambda-1}$. Para $\omega=315^\circ$ de **ángulo sólido**, la tabla 1 de Yosibash et al. da $\lambda_I=0{,}5050097$ y $\lambda_{II}=0{,}6597016$ [16]. La abertura de la entalla es $45^\circ$.

En modo mixto los dos exponentes pueden diferir, y aparecen términos energéticos $K_I^2\ell^{2\lambda_I}$, $K_IK_{II}\ell^{\lambda_I+\lambda_{II}}$ y $K_{II}^2\ell^{2\lambda_{II}}$. No debe aplicarse la fórmula de un solo exponente. La dirección crítica se obtiene minimizando la carga del CC sobre dirección y longitud [16–19]. Una esquina reentrante o cambio brusco de sección se trata de forma análoga si presenta la singularidad correspondiente.

### 1.4. Grieta previa, compresión y estabilidad

**Grieta previa.** Para $\Delta\ell\to0$, $\bar G\to G$ y la condición energética se convierte en Griffith. Sin embargo, permitir y optimizar saltos finitos puede dar una carga distinta. Por ejemplo, para dos puntas de una grieta central de semilongitud $a$, extendidas cada una $\delta$ bajo tensión remota constante:

$$
\bar G=\frac{\pi\sigma_\infty^2}{E'}\left(a+\frac{\delta}{2}\right)
\longrightarrow\frac{\pi\sigma_\infty^2a}{E'}.
$$

El segundo término desaparece sólo en el límite. Las grietas cortas y la $T$-stress pueden modificar la comparación y favorecer trayectorias curvadas [21–23].

**Compresión y cizalla.** Una carga remota compresiva puede producir tensión local positiva alrededor de un agujero o poro; no se debe descartar el inicio por modo I únicamente por el signo remoto. Si todo el campo principal es compresivo, el criterio normal de tracción no inicia una grieta: se necesita otro mecanismo constitutivo. Taladros rómbicos en PMMA bajo compresión se han estudiado con el CC y experimentalmente [24,38]; los discos brasileños perforados aportan otro caso [26,41]. El contacto entre caras, y eventualmente la fricción, deben modelarse si las caras pueden cerrar.

**Estabilidad.** Para una familia unidimensional, a carga mantenida:

$$
G(\ell)=\bar G(\ell)+\ell\frac{d\bar G}{d\ell}.
$$

Si $\bar G=G_c$ en la iniciación y $\bar G'>0$, entonces $G>G_c$: hay fuerza impulsora para propagación adicional. No se deduce necesariamente la rotura final; la grieta puede arrestarse más adelante. Para el régimen singular anterior, $G(\ell_c)=2\lambda G_c$ en el cruce ideal. Si el inicio coincide con un máximo suave de $\bar G$, puede producirse propagación posterior estable bajo el control considerado. El control de carga y la curva completa son decisivos [2, p. 6; 8].

---

## 2. Parametrización y optimización de grietas

### Conjunto admisible

Una representación general debe distinguir:

- **Grieta de borde:** origen $s$ sobre el contorno, ángulo $\theta$ y longitud $\ell$.
- **Polilínea o curva:** vértices o parámetros de forma, longitud de arco y normales locales; en un quiebro usar los límites por ambos lados.
- **Grieta interior:** posición, orientación y longitud total, con dos puntas. Si se usa semilongitud $a$, la longitud creada es $2a$.
- **Varias grietas:** número $N$, puntos, direcciones y longitudes de cada una. La energía de la unión requiere un cálculo conjunto: en general $D_{\Gamma_1\cup\Gamma_2}\ne D_{\Gamma_1}+D_{\Gamma_2}$.

La admisibilidad geométrica debe impedir caminos fuera del sólido, autointersecciones y duplicidades, y definir la interacción con bordes y grietas existentes. La búsqueda de $N$ caminos presenta un coste combinatorio: Li y Leguillon describen una implementación multicrack que compara configuraciones posibles [32].

### Reducciones físicas: útiles, pero no demostraciones

1. **Máxima tensión principal del contorno.** Es una buena semilla en una raíz suave. En un vértice singular, el máximo numérico depende de la malla; deben compararse intensidades generalizadas o campos evaluados a distancias controladas.
2. **Normal paralela a la dirección principal máxima.** Permite construir una trayectoria isostática con tensiones del estado sin grieta. Es una hipótesis cinemática: las direcciones cambian al introducir la grieta y pueden ser indeterminadas cuando coinciden tensiones principales.
3. **Isocontornos tensionales.** Doitrand y Leguillon los emplean para construir frentes de grieta en un problema **3D interfacial** [40]. Es una inspiración para reducir familias, no una demostración de que una línea isostática sea óptima en 2D homogéneo. La revisión también documenta casos gobernados por energía en los que la forma basada en tensión no es óptima [2, pp. 12–15].
4. **Máxima energía liberada.** Tampoco basta sola si la condición tensional restringe la configuración.
5. **Entalla mixta.** Para cada ángulo se calcula la carga acoplada y se elige el menor valor. Esta doble minimización se usa en [16–19].

El algoritmo debe conservar ramas alternativas, incluidas las asimétricas. García, Mantič y Graciani mostraron en un problema **interfacial**, como analogía metodológica, que una separación puede competir con dos simétricas [27]; no debe transferirse su resultado cuantitativo a un sólido homogéneo.

---

## 3. Variantes del criterio tensional

### Puntual en todo el camino frente a promediado

La condición original exige $\sigma_{nn}^0(\mathbf x)\ge\sigma_c$ **para todo** $\mathbf x\in\Gamma$. Es una condición sobre toda la extensión finita, no el método de tensión en un único punto a distancia fija. Cornetti et al. sustituyen esa condición por [4]:

$$
\frac1\ell\int_0^\ell \sigma_{nn}^0(s)\,ds\ge\sigma_c.
$$

La media es menos restrictiva para un mismo camino. En la V asintótica de un solo modo de §1.3, una deducción directa da:

$$
\frac{\ell_{\rm media}}{\ell_{\rm puntual}}=\lambda^{-2},
\qquad
\frac{K_{c,\rm media}}{K_{c,\rm puntual}}
=\lambda^{\,2\lambda-1}.
$$

Para $\lambda=0{,}73$, la longitud es aproximadamente $1{,}88$ veces mayor y la carga generalizada aproximadamente un **13,5 % menor**. Es una comparación teórica bajo las hipótesis indicadas, no una diferencia experimental universal. La revisión señala diferencias habitualmente menores del 10 %, pero reconoce excepciones [2, p. 3].

En flexión lineal $\sigma(s)=\sigma_{\max}(1-2s/h)$, para $\ell=h/4$ el umbral puntual es $2\sigma_c$ y el promediado $4\sigma_c/3$. La media puede incluso permitir $\ell>h/2$, aunque parte del camino inicial esté comprimida; el puntual de apertura no. El límite $h^{-1/4}$ de [4] no debe atribuirse automáticamente a la variante puntual.

### Multiaxialidad y caminos curvos

Opciones intercambiables, que requieren calibración, incluyen:

- $\sigma_{nn}\ge\sigma_c$.
- Una envolvente cuadrática, por ejemplo

  $$
  f=\sqrt{
  \left(\frac{\langle\sigma_{nn}\rangle_+}{\sigma_c}\right)^2+
  \left(\frac{\sigma_{nt}}{\tau_c}\right)^2}\ge1.
  $$

- Una ley de tipo Mohr–Coulomb con cohesión y fricción, o una condición de máxima tensión principal.

La tensión principal máxima completa en 2D depende también de $\sigma_{tt}$. Si se usa para fijar la orientación, debe especificarse además cómo se selecciona la normal del plano. Una ley con cizalla bajo compresión necesita una decisión explícita sobre cierre y fricción; no basta con recortar tensiones negativas.

Para curvas y polilíneas, evaluar tensiones sobre normales locales del **modelo sin grieta**, con orientación y signos coherentes. Cerca de una raíz suave, extrapolar tensiones desde puntos de integración y comprobar convergencia. En una V matemática, ajustar el campo singular a distancias mayores que el tamaño de elemento y menores que la escala geométrica; no usar el valor nodal infinito como máximo físico [2,16].

---

## 4. Variantes energéticas

### Tenacidad y mixticidad

$G_c$ constante es una hipótesis razonable inicial, no una consecuencia obligatoria de isotropía. Puede emplearse una ley calibrada dependiente del modo. La revisión recoge, entre otras, la forma de Hutchinson–Suo [2,29]:

$$
G_c(\psi)=G_{Ic}\left[1+\tan^2((1-\eta_H)\psi)\right],\quad
\eta_H=1-\frac2\pi
\arctan\sqrt{\frac{G_{IIc}}{G_{Ic}}-1}.
$$

Otra opción es Benzeggagh–Kenane [30]:

$$
G_c(r)=G_{Ic}+(G_{IIc}-G_{Ic})r^\eta,\qquad
r=\frac{G_{II}}{G_I+G_{II}}.
$$

Ambas proceden de contextos de interfaces o delaminación; su uso en rotura homogénea requiere datos específicos.

Para una grieta finita, una descomposición por trabajo de apertura, bajo elasticidad lineal y convenciones coherentes, es:

$$
\bar G_I=\frac1{2L}\int_\Gamma \sigma^0_{nn}\,\delta_n\,ds,\qquad
\bar G_{II}=\frac1{2L}\int_\Gamma \sigma^0_{nt}\,\delta_t\,ds.
$$

Su suma reproduce el trabajo total de apertura con la solución agrietada conjunta. También puede integrarse la contribución modal **instantánea de punta** durante el avance. En geometrías mixtas o curvadas las particiones no son automáticamente intercambiables; las contribuciones de trabajo pueden ser negativas. Hay que documentar la definición, verificar su suma y no aplicar ciegamente una ley que exige $0\le r\le1$ [2,28].

Una tenacidad local exige $D\ge b\int_\Gamma G_c(\psi(s))ds$; evaluar $G_c$ con una mixticidad global media es otra hipótesis.

### Varias grietas, simetría y condiciones de contorno

- La disipación suma la longitud física nueva de todas las grietas. No se cuentan dos veces las dos caras de una misma grieta: $G_c$ ya corresponde al área creada según la convención de fractura.
- La multiplicidad de energía y la de longitud deben guardarse por separado. Si una reflexión genera dos grietas alejadas del plano, ambas pueden duplicarse. Si una grieta yace **sobre** el plano de simetría de un modelo mitad, la energía completa es el doble, pero la longitud física de la grieta puede ser una sola.
- Debe usarse energía potencial, no sólo energía elástica, con fuerzas impuestas. Para rigideces $k_0>k_\ell$ y la misma carga inicial $F=k_0u$:

$$
D_u=\tfrac12(k_0-k_\ell)u^2,\qquad
D_F=\tfrac12F^2\left(\frac1{k_\ell}-\frac1{k_0}\right).
$$

En esta idealización $D_F>D_u$. La revisión muestra que fuerza y desplazamiento pueden dar máximos y estabilidad distintos [2, pp. 11–12].

Con varios parámetros de carga, $D(\mathbf p)=\mathbf p^TB_\Gamma\mathbf p$ en elasticidad lineal para una configuración fija. Si $\mathbf p(t)=\mathbf p_0+t\mathbf d$, aparecen término constante y término cruzado: no es, en general, $t^2D(1)$. La mixticidad también puede variar con $t$. El contacto unilateral añade cambios de estado que deben resolverse, no suponerse lineales.

---

## 5. Implementaciones numéricas y arquitectura

Doitrand, Martin y Leguillon comparan desarrollos asintóticos emparejados y FE completo en Abaqus. El primero reutiliza un problema local y es más eficiente cuando la grieta es pequeña respecto a las dimensiones pertinentes; el segundo representa la estructura completa y es preferible cuando esa separación de escalas falla [31]. En el caso de V estudiado, la revisión resume que la longitud inicial debe ser al menos un orden de magnitud menor que la longitud de la entalla para el uso asintótico [2, p. 10]; no es una tolerancia universal.

Li y Leguillon emplean trayectorias de tensiones principales, búsqueda de configuraciones y retirada de elementos para varias grietas [32]. La revisión también describe BEM, liberación de nodos y modelos sustitutos [2]. Los autores de [31] indican que suministran códigos y tutoriales; no se ha comprobado su licencia. **FFMcracking** es el código público identificado [37], aunque depende de Abaqus.

**Recomendaciones FE, no reglas publicadas universales:**

- Refinar independientemente campo sin grieta, geometría de raíz, punta y energía de inserción. Si se conoce $\ell_*$, comenzar probando $h\lesssim\ell_*/10$ y refinar; exigir convergencia de $\ell_*$, carga, dirección y rama.
- Comparar energía por Betti/apertura con diferencia de potencial y, cuando proceda, integración de $G$. Las diferencias de energías grandes pueden perder precisión para grietas pequeñas.
- Verificar que la grieta insertada es efectivamente libre de tracción o que el contacto está definido; no confundir daño cohesivo parcial con una grieta totalmente abierta.
- Muestrear primero todas las ramas y después refinar mínimos y cruces. Un optimizador bayesiano local no certifica por sí solo el mínimo global.

**Arquitectura sugerida —inferencia de diseño:** `Material` y ley de resistencia; `LoadProgram`; `CrackFamily` con lista de grietas, geometría, puntas y simetrías; evaluador tensional; evaluador energético; registro de muestras y envolvente; resultado con rama, incertidumbre de malla y procedencia. Mantener por separado energía, longitud física y multiplicidades evita errores de simetría.

### Tabla de concentradores y configuraciones

| Tipo | Cambio tensional | Cambio energético | Parámetros | Estabilidad posterior |
|---|---|---|---|---|
| Taladro circular | Campo finito y gradiente | $\bar G\sim\ell$ al inicio | $s,\theta,\ell$, una/dos | Generalmente impulso adicional; arresto depende de $G$ y control [7–9] |
| Elipse/U roma | Radio y orientación locales | Geometría finita y curvatura | $s,\theta,\ell,\rho$ | Condicional [10–12,17] |
| V/esquina | Campo $r^{\lambda-1}$ | $\bar G\sim\ell^{2\lambda-1}$ | $\theta,\ell$; modos | Impulso adicional en el cruce asintótico ideal [3,14,16] |
| Probeta lisa a flexión | Gradiente; puede cambiar de signo | Sensible al control | $s,\theta,\ell$ | Condicional; media y puntual difieren [4] |
| Grieta previa | Singularidad fuerte | Griffith sólo en límite infinitesimal | Puntas, dirección, incrementos | Según $G$ y trayectoria [21–23] |
| Poro cercano a borde | Compiten ubicaciones | Interacción con borde | Una/dos grietas y longitudes | Condicional [42] |
| Compresión/cizalla | Tracción local o ley de cizalla | Apertura, cierre y fricción | Ubicación, dirección, contacto | No inferible sin evolución [24,26,38] |

---

## 6. Catálogo de validación recomendado

Son **propuestas**; no se han ejecutado. Los valores experimentales citados proceden de las tablas indicadas.

| Orden | Caso y material | Referencia y dato | Qué valida |
|---:|---|---|---|
| 1 | Placa infinita, taladro circular, tracción; material elástico arbitrario | Kirsch: $\sigma_{nn}(R)=3\sigma_\infty$ y $\sigma_{nn}(2R)=39\sigma_\infty/32$; [5,7] | Tensiones sin grieta, normales y extrapolación |
| 2 | Taladro elíptico, tracción perpendicular al eje mayor | $K_t=1+2a/b_e$; solución de grieta en [10] | Geometría y concentración antes de optimizar |
| 3 | Flexión a tres puntos sin entalla; hormigón tratado como medio efectivo | [4], figs. 3–8. Ajuste: $\sigma_c=8{,}27$ MPa y $K_{Ic}=1{,}52$ MPa$\sqrt{\rm m}$; **son valores ajustados**, no validación independiente | Gradiente, media frente a puntual y tamaño |
| 4 | PMMA, placa con agujero $d=0{,}5$ mm, tracción | [34], tabla 4.21: ancho $39{,}91$ mm, espesor $8{,}74$ mm, rotura **20 307 N**, $58{,}24$ MPa nominales | Energía, espesor y carga experimental |
| 5 | PMMA, serie de agujeros, tracción | [34], tabla 4.22: para $d=4{,}25$ mm, media **16 179 N** y $48{,}39$ MPa, excluyendo el valor atípico indicado por la fuente | Efecto de diámetro y comparación estadística |
| 6 | Misma serie de Sevilla | [34], tablas 4.6 y 4.17: $E=2{,}82$ GPa medido, $\nu=0{,}34$, resistencia media $63{,}40$ MPa y $G_{Ic}=495{,}96$ J/m²; el análisis usa $E=3$ GPa ajustado | Entradas trazables; no mezclar valores de lotes |
| 7 | V redondeada, PMMA, flexión mixta, probeta B2-3 | [16], tablas 8–9: **301 N** y $79^\circ$ experimentales; predicción $209$–$253$ N, $82^\circ$, $\ell=0{,}0165$ mm | Ángulo, radio y discrepancia de la V ideal |
| 8 | V mixta, PMMA, $\omega=320^\circ$ de ángulo sólido | Datos de Seweryn y Lukaszewicz reproducidos en [16], tabla 6: **2150 N**, $65^\circ$; predicción **2118 N**, $65^\circ$, $\ell=0{,}0205$ mm | Doble minimización; respetar la convención angular de [16] |
| 9 | V de Dunn et al., PMMA, flexión | [20], usado por Leguillon [3]. **No se ha accedido a una tabla primaria de cargas** | Validación futura de singularidad y tamaño |
| 10 | U en flexión mixta | Gómez et al. [13]; Priel et al. [17] para V redondeada en PMMA con radios $0{,}03$ y $0{,}25$ mm | Transición raíz roma–singular; cargas de [13] no verificadas aquí |
| 11 | Grieta central con dos puntas, tensión | Griffith y la fórmula de $\bar G(\delta)$ de §1.4 | Límite infinitesimal y área de dos puntas |
| 12 | Disco brasileño perforado; PMMA/GPPS | [26]: diámetro exterior $80$ mm; agujeros de diámetro $0{,}5$–$8$ mm; espesores $10$ y $8$ mm, respectivamente. Cargas tabuladas no recuperadas con suficiente claridad | Compresión remota, tensión local y contacto con apoyos |
| 13 | Poro junto a borde libre; material homogéneo | Competencia ligamento/lado opuesto/dos grietas [42] | Inicio variable y topología |
| 14 | Agujero rómbico en PMMA, compresión | Ensayo y CC en [24]; tabla de cargas no accesible | Cierre, ramas y diferencia 2D–3D |

**Advertencia experimental.** El PMMA del estudio de Sevilla presenta no linealidad y sensibilidad a velocidad; la tabla es un referente experimental, no una garantía de que un modelo estrictamente lineal reproduzca cada carga [33,34]. Las probetas de [16] tienen radio finito: en B2-3, el salto predicho es menor que el radio de $0{,}03$ mm, lo que limita la comparación con una V matemáticamente aguda.

## Requisitos funcionales derivados

1. Admitir familias de grietas de borde e interiores, rectas y poligonales; conservar puntas y longitudes físicas.
2. Admitir $N$ grietas simultáneas y evaluar su interacción en un único estado agrietado.
3. Optimizar ubicación, orientación, longitud y rama; registrar restricciones y mínimos alternativos.
4. Intercambiar criterios puntual, promediado y multiaxial, sin tratar $\tau_c$ como calibrado por defecto.
5. Ofrecer $G_c$ constante y leyes mixtas calibradas, con definición explícita de mixticidad.
6. Separar factores de simetría de energía y longitud, espesor y convención de área.
7. Distinguir fuerza, desplazamiento y carga multiparamétrica; usar la energía potencial apropiada.
8. Incorporar contacto de caras antes de afirmar resultados en cierre o fricción.
9. Guardar campos, curvas $t_{\rm SC}$, $t_{\rm EC}$ y envolvente, malla, unidades y procedencia.
10. Comprobar convergencia de carga, longitud, ángulo y rama, además de la energía.

## Afirmaciones clave y confianza

| Afirmación | Confianza | Alcance |
|---|---|---|
| El CC exige condiciones de tensión y energía sobre una grieta finita | Alta | [1–4] |
| El cruce de ambas curvas siempre es el mínimo | Baja: **no es general** | [2] |
| El CC recupera Griffith | Alta **sólo en el límite infinitesimal** | [2,21] |
| Una simetría geométrica obliga a dos grietas simétricas | Baja: **falso en general** | [7,9,27,42] |
| Puntual y promedio dan resultados equivalentes | Baja | [2,4]; derivación de §3 |
| La iniciación identifica por sí sola el arresto o la rotura final | Baja | [2,8] |
| Las cifras de [16,34] permiten casos concretos | Alta para su transcripción | No eliminan incertidumbre experimental ni de modelo |

## Bibliografía y estado de verificación

**V**: metadatos contrastados en Crossref, OpenAlex, editorial o repositorio de autores. **T**: texto o tablas consultados. **M**: sólo metadatos/resumen o texto indexado; no se atribuyen tablas no consultadas. Los años son los de publicación en volumen cuando difieren del adelanto en línea.

1. **[V-M]** Weißgraeber, P.; Leguillon, D.; Becker, W. (2016). “A review of Finite Fracture Mechanics: crack initiation at singular and non-singular stress raisers”. *Archive of Applied Mechanics* 86, 375–401. [DOI](https://doi.org/10.1007/s00419-015-1091-7).
2. **[V-T]** Doitrand, A.; Duminy, T.; Girard, H.; Chen, X. (2024). “A review of the coupled criterion”. *Journal of Theoretical, Computational and Applied Mechanics*, 1–37. [DOI](https://doi.org/10.46298/jtcam.11072).
3. **[V-M]** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids* 21, 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
4. **[V-T]** Cornetti, P.; Pugno, N.; Carpinteri, A.; Taylor, D. (2006). “Finite fracture mechanics: A coupled stress and energy failure criterion”. *Engineering Fracture Mechanics* 73, 2021–2033. [DOI](https://doi.org/10.1016/j.engfracmech.2006.03.010).
5. **[V-M]** Li, J.; Zhang, X. (2006). “A criterion study for non-singular stress concentrations in brittle or quasi-brittle materials”. *Engineering Fracture Mechanics* 73, 505–523. [DOI](https://doi.org/10.1016/j.engfracmech.2005.09.001).
6. **[V-M]** Li, J.; Zhang, X. (2005). “A criterion study for non-singular stress concentrations with size effect”. *Strength, Fracture and Complexity* 3, 205–215. [DOI](https://doi.org/10.3233/SFC-2005-060).
7. **[V-M]** Sapora, A.; Torabi, A. R.; Etesam, S.; Cornetti, P. (2018). “Finite Fracture Mechanics crack initiation from a circular hole”. *Fatigue & Fracture of Engineering Materials & Structures* 41, 1627–1636. [DOI](https://doi.org/10.1111/ffe.12801).
8. **[V-M]** Sapora, A.; Cornetti, P. (2018). “Crack onset and propagation stability from a circular hole under biaxial loading”. *International Journal of Fracture* 214, 97–104. [DOI](https://doi.org/10.1007/s10704-018-0315-6).
9. **[V-M]** Rosendahl, P. L.; Weißgraeber, P.; Stein, N.; Becker, W. (2017). “Asymmetric crack onset at open-holes under tensile and in-plane bending loading”. *International Journal of Solids and Structures* 113–114, 10–23. [DOI](https://doi.org/10.1016/j.ijsolstr.2016.09.011).
10. **[V-M]** Weißgraeber, P.; Felger, J.; Geipel, D.; Becker, W. (2016). “Cracks at elliptical holes: Stress intensity factor and Finite Fracture Mechanics solution”. *European Journal of Mechanics A/Solids* 55, 192–198. [DOI](https://doi.org/10.1016/j.euromechsol.2015.09.002).
11. **[V-M]** Leguillon, D.; Quesada, D.; Putot, C.; Martin, E. (2007). “Prediction of crack initiation at blunt notches and cavities—size effects”. *Engineering Fracture Mechanics* 74, 2420–2436. [DOI](https://doi.org/10.1016/j.engfracmech.2006.11.008).
12. **[V-M]** Carpinteri, A.; Cornetti, P.; Sapora, A. (2012). “A Finite Fracture Mechanics approach to the asymptotic behaviour of U-notched structures”. *Fatigue & Fracture of Engineering Materials & Structures* 35, 451–457. [DOI](https://doi.org/10.1111/j.1460-2695.2011.01637.x).
13. **[V-M]** Gómez, F. J.; Elices, M.; Berto, F.; Lazzarin, P. (2009). “Fracture of U-notched specimens under mixed mode: Experimental results and numerical predictions”. *Engineering Fracture Mechanics* 76, 236–249. [DOI](https://doi.org/10.1016/j.engfracmech.2008.10.001).
14. **[V-M]** Carpinteri, A.; Cornetti, P.; Pugno, N.; Sapora, A.; Taylor, D. (2008). “A finite fracture mechanics approach to structures with sharp V-notches”. *Engineering Fracture Mechanics* 75, 1736–1752. [DOI](https://doi.org/10.1016/j.engfracmech.2007.04.010).
15. **[V-M]** Leguillon, D.; Yosibash, Z. (2003). “Crack onset at a V-notch. Influence of the notch tip radius”. *International Journal of Fracture* 122, 1–21. [DOI](https://doi.org/10.1023/B:FRAC.0000005372.68959.1d).
16. **[V-T]** Yosibash, Z.; Priel, E.; Leguillon, D. (2006). “A failure criterion for brittle elastic materials under mixed-mode loading”. *International Journal of Fracture* 141, 291–312. [DOI](https://doi.org/10.1007/s10704-006-0083-6).
17. **[V-T]** Priel, E.; Yosibash, Z.; Leguillon, D. (2008). “Failure initiation at a blunt V-notch tip under mixed mode loading”. *International Journal of Fracture* 149, 143–173. [DOI](https://doi.org/10.1007/s10704-008-9234-2).
18. **[V-M]** Sapora, A.; Cornetti, P.; Carpinteri, A. (2013). “A Finite Fracture Mechanics approach to V-notched elements subjected to mixed-mode loading”. *Engineering Fracture Mechanics* 97, 216–226. [DOI](https://doi.org/10.1016/j.engfracmech.2012.11.006).
19. **[V-M]** Cornetti, P.; Sapora, A.; Carpinteri, A. (2013). “Mode mixity and size effect in V-notched structures”. *International Journal of Solids and Structures* 50, 1562–1582. [DOI](https://doi.org/10.1016/j.ijsolstr.2013.01.026).
20. **[V-M]** Dunn, M. L.; Suwito, W.; Cunningham, S. (1997). “Fracture initiation at sharp notches: Correlation using critical stress intensities”. *International Journal of Solids and Structures* 34, 3873–3883. [DOI](https://doi.org/10.1016/S0020-7683(96)00236-3).
21. **[V-M]** Cornetti, P.; Sapora, A.; Carpinteri, A. (2016). “Short cracks and V-notches: Finite Fracture Mechanics vs. Cohesive Crack Model”. *Engineering Fracture Mechanics* 168, 2–12. [DOI](https://doi.org/10.1016/j.engfracmech.2015.12.016).
22. **[V-M]** Sapora, A.; Cornetti, P.; Mantič, V. (2016). “T-stress effects on crack deflection: Straight vs. curved crack advance”. *European Journal of Mechanics A/Solids* 60, 52–57. [DOI](https://doi.org/10.1016/j.euromechsol.2016.06.002).
23. **[V-M]** Sapora, A.; Mantič, V. (2016). “Finite Fracture Mechanics: a deeper investigation on negative T-stress effects”. *International Journal of Fracture* 197, 111–118. [DOI](https://doi.org/10.1007/s10704-015-0059-5).
24. **[V-M]** Doitrand, A.; Estevez, R.; Leguillon, D. (2019). “Experimental characterization and numerical modeling of crack initiation in rhombus hole PMMA specimens under compression”. *European Journal of Mechanics A/Solids* 76, 290–299. [DOI](https://doi.org/10.1016/j.euromechsol.2019.04.013).
25. **[V-M]** Doitrand, A.; Cornetti, P.; Sapora, A.; Estevez, R. (2021). “Experimental and theoretical characterization of mixed mode brittle failure from square holes”. *International Journal of Fracture* 228, 33–43. [DOI](https://doi.org/10.1007/s10704-020-00512-9).
26. **[V-M]** Torabi, A. R.; Etesam, S.; Sapora, A.; Cornetti, P. (2017). “Size effects on brittle fracture of Brazilian disk samples containing a circular hole”. *Engineering Fracture Mechanics* 186, 496–503. [DOI](https://doi.org/10.1016/j.engfracmech.2017.11.008).
27. **[V-M]** García, I. G.; Mantič, V.; Graciani, E. (2015). “Debonding at the fibre–matrix interface under remote transverse tension. One debond or two symmetric debonds?” *European Journal of Mechanics A/Solids* 53, 75–88. [DOI](https://doi.org/10.1016/j.euromechsol.2015.02.007).
28. **[V-M]** Talmon l’Armée, A.; Hell, S.; Rosendahl, P. L.; Felger, J.; Becker, W. (2017). “Nonlinear crack opening integral: Mode mixity for finite cracks”. *Engineering Fracture Mechanics* 186, 283–299. [DOI](https://doi.org/10.1016/j.engfracmech.2017.10.006).
29. **[V-M]** Hutchinson, J. W.; Suo, Z. (1992). “Mixed Mode Cracking in Layered Materials”. *Advances in Applied Mechanics* 29, 63–191. [DOI](https://doi.org/10.1016/S0065-2156(08)70164-9). La revisión [2] lo fecha en 1992; OpenAlex registra 1991.
30. **[V-T]** Benzeggagh, M. L.; Kenane, M. (1996). “Measurement of mixed-mode delamination fracture toughness of unidirectional glass/epoxy composites with mixed-mode bending apparatus”. *Composites Science and Technology* 56, 439–449. [DOI](https://doi.org/10.1016/0266-3538(96)00005-X).
31. **[V-M]** Doitrand, A.; Martin, E.; Leguillon, D. (2020). “Numerical implementation of the coupled criterion: Matched asymptotic and full finite element approaches”. *Finite Elements in Analysis and Design* 168, 103344. [DOI](https://doi.org/10.1016/j.finel.2019.103344).
32. **[V-M]** Li, J.; Leguillon, D. (2018). “Finite element implementation of the coupled criterion for numerical simulations of crack initiation and propagation in brittle materials”. *Theoretical and Applied Fracture Mechanics* 93, 105–115. [DOI](https://doi.org/10.1016/j.tafmec.2017.07.010).
33. **[V-M]** Leite, A.; Mantič, V.; París, F. (2021). “Crack onset in stretched open hole PMMA plates considering linear and non-linear elastic behaviours”. *Theoretical and Applied Fracture Mechanics* 114, 102931. [DOI](https://doi.org/10.1016/j.tafmec.2021.102931).
34. **[V-T]** Costa de Sousa Leite, A. M. (2021). *Crack Onset in PMMA Plates with Circular Holes by Finite Fracture Mechanics*. Tesis doctoral, Universidad de Sevilla. [Repositorio](https://hdl.handle.net/11441/131441).
35. **[V-M]** Camanho, P.; Erçin, G.; Catalanotti, G.; Mahdi, S.; Linde, P. (2012). “A finite fracture mechanics model for the prediction of the open-hole strength of composite laminates”. *Composites Part A* 43, 1219–1225. [DOI](https://doi.org/10.1016/j.compositesa.2012.03.004). Contexto comparativo, no validación isotrópica.
36. **[V-M]** Martin, E.; Leguillon, D.; Carrère, N. (2012). “A coupled strength and toughness criterion for the prediction of the open hole tensile strength of a composite plate”. *International Journal of Solids and Structures* 49, 3915–3922. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.08.020). Contexto comparativo.
37. **[V-T]** García, I. G.; colaboradores. *FFMcracking*, repositorio público: [GitHub](https://github.com/israelgarcia86/FFMcracking); `israelgarcia86/FFMcracking:README.md:17-25`.
38. **[V-M]** Doitrand, A.; Estevez, R.; Leguillon, D. (2019). “Comparison between cohesive zone and coupled criterion modeling of crack initiation in rhombus hole specimens under quasi-static compression”. *Theoretical and Applied Fracture Mechanics* 99, 51–59. [DOI](https://doi.org/10.1016/j.tafmec.2018.11.007).
39. **[V-M]** Carpinteri, A.; Cornetti, P.; Pugno, N.; Sapora, A. (2011). “The problem of the critical angle for edge and center V-notched structures”. *European Journal of Mechanics A/Solids* 30, 281–285. [DOI](https://doi.org/10.1016/j.euromechsol.2010.12.017).
40. **[V-M]** Doitrand, A.; Leguillon, D. (2018). “3D application of the coupled criterion to crack initiation prediction in epoxy/aluminum specimens under four point bending”. *International Journal of Solids and Structures* 143, 175–182. [DOI](https://doi.org/10.1016/j.ijsolstr.2018.03.005).
41. **[V-M]** Torabi, A. R.; Etesam, S.; Sapora, A.; Cornetti, P. (2018). “Brazilian disk tests: Circular holes and size effects”. *Procedia Structural Integrity* 13, 596–600. [DOI](https://doi.org/10.1016/j.prostr.2018.12.098).
42. **[V-M]** Doitrand, A.; Leguillon, D. (2021). “Asymptotic analysis of pore crack initiation near a free edge”. *Theoretical and Applied Fracture Mechanics* 116, 103125. [DOI](https://doi.org/10.1016/j.tafmec.2021.103125).
