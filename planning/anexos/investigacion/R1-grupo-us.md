> **Dosier de investigación R1 — Grupo de investigación de Israel G. García (Universidad de Sevilla) y fuentes.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe bibliográfico: grupo de Israel García y fuentes para FFMcracking

## 1. Resumen ejecutivo

El grupo que actualmente dirige Israel García García es **Integridad Estructural, TEP-1007**, de la Universidad de Sevilla. Su trayectoria está estrechamente vinculada al Grupo de Elasticidad y Resistencia de Materiales, **GERM, TEP-131**, pero las fichas institucionales distinguen hoy ambos grupos.

La referencia inmediata para el TFM es García y Mantič (2025) [6]: describe la implementación del criterio acoplado en Abaqus mediante XFEM y optimización bayesiana. Un detalle importante es que **ya utiliza dos modelos sustitutos separados**, uno para el criterio tensional y otro para el energético; por tanto, esa separación no sería, por sí sola, una contribución nueva.

Para reducir el coste y estudiar alternativas de optimización destacan la comparación entre elementos finitos completos y desarrollos asintóticos [8], la revisión de Jiménez-Alfaro, García y Doitrand [5] y el procedimiento de tres cálculos FE de Martin y Carrère [9]. Para propagación existe una línea consolidada del entorno sevillano sobre **LEBIM y PMTE-SC**, con aplicaciones recientes a interfaces y delaminación 3D [11, 12, 30, 31].

En *phase field*, Reinoso y colaboradores [33] y Jiménez-Alfaro y colaboradores [32] **comparan** FFM y PF; no presentan un algoritmo general que emplee PF para generar automáticamente la geometría y CC para evaluar su iniciación. Esa combinación es una propuesta plausible de TFM, cuya novedad y consistencia energética habría que contrastar.

---

## 2. El grupo de investigación

| Aspecto | Información verificada |
|---|---|
| Grupo actual | **Integridad Estructural, TEP-1007**. Responsable: Israel García García. [SISIUS](https://investigacion.us.es/sisius/grupo/TEP1007); [web del equipo](https://grupo.us.es/integrestruct/equipo/). |
| Entorno académico | Departamento de Mecánica de Medios Continuos y Teoría de Estructuras; vinculación a la ETS de Ingeniería y la Escuela Politécnica Superior. [Directorio US](https://www.us.es/trabaja-en-la-us/directorio/israel-garcia-garcia). |
| Miembros mostrados por SISIUS | Luis Távara Mendoza, José Antonio Reinoso Cuevas, Marcos Núñez Tenorio, José Luis Guzmán López y Antonio Manuel Alonso Arias. SISIUS advierte que solo muestra a quienes autorizan la exportación de datos. |
| Líneas pertinentes | Integridad estructural, fractura, métodos computacionales y experimentación. La web del grupo destaca CC/FFM, *phase field*, interfaces, elementos finitos y de contorno. |
| GERM | El **Grupo de Elasticidad y Resistencia de Materiales, TEP-131** tiene como responsable a José Cañas Delgado. Su ficha incluye a Vladislav Mantič, Federico París, Enrique Graciani, Alberto Barroso, Antonio Blázquez, Jesús Justo y Sara Jiménez-Alfaro, entre otros. [SISIUS TEP-131](https://investigacion.us.es/sisius/grupo/TEP131). |

**Relación histórica y discrepancia de directorios.** García, Távara, Reinoso y Muñoz-Reja participaron en una ayuda del TEP-131 de 2017–2019. El [directorio general de la US](https://www.us.es/trabaja-en-la-us/directorio/israel-garcia-garcia) todavía vincula a García con GERM, mientras que [PRISMA](https://prisma.us.es/investigador/1501), SISIUS y la web del equipo lo identifican con TEP-1007. No se ha establecido la causa ni la fecha de esa discrepancia. [Proyecto TEP-131](https://investigacion.us.es/sisius/sis_proyecto.php?idproy=30213).

María del Mar Muñoz-Reja es responsable de **Ingeniería de Estructuras y Materiales, TEP-963**, y colaboradora del entorno; no se ha confirmado su pertenencia actual a TEP-1007. Sara Jiménez-Alfaro figura en GERM: sus trabajos de 2025 declaran afiliaciones en Imperial College y Oxford, mientras que una publicación posterior declara la US. Teresa Guillén-Hernández es doctora de la US y colaboradora, pero no se ha confirmado su grupo actual. [TEP-963](https://investigacion.us.es/sisius/grupo/TEP963); [afiliaciones de 2025](https://hal.science/hal-04935607).

---

## 3. Perfil y producción de Israel G. García

- **Identificadores:** [PRISMA](https://prisma.us.es/investigador/1501); [ORCID 0000-0002-3894-5304](https://orcid.org/0000-0002-3894-5304); Scopus **55212479600**; ResearcherID **T-4541-2017**; OpenAlex **A5057273476**.
- **Tesis:** *Crack initiation in composites at micro and meso scales. Development and applications of finite fracture mechanics*, Universidad de Sevilla, 2014; director Vladislav Mantič. Estudia, entre otros problemas, despegues fibra-matriz, partículas esféricas, laminados y esquinas multimaterial. [idUS](https://idus.us.es/items/ca1104c9-4bd1-4a07-a850-715dbf26b2e7).
- **Comunicación ECF21:** García y Mantič presentaron *Computational prediction of crack initiation by combining the coupled criterion of FFM and XFEM* en Catania, 2016 [7]. La comunicación consta en el directorio US; **no se ha confirmado** su publicación en *Procedia Structural Integrity*, ni se ha encontrado DOI.
- **Artículo de implementación:** *Implementación en un código comercial del criterio acoplado de la mecánica de la fractura finita*, *Revista española de mecánica de la fractura*, n.º 9, 9–14, 2025 [6]. El texto presenta Abaqus/Python, XFEM y la formulación como optimización; no se ha localizado DOI.
- **Trabajos FFM principales:** modo mixto y adhesivos [13], interfaces fibra-matriz [14, 15, 18], laminados 2D y 3D [16, 19–22], partículas [17, 23], tensiones residuales [20] y mecanismos secuenciales [47]. Hay además contribuciones de congreso pertinentes [48–50]. La selección no debe interpretarse como bibliografía exhaustiva.

### Qué hace ya la optimización publicada

El artículo de 2025 señala que la función objetivo es costosa, potencialmente no convexa y solo suave a trozos. Para tratar el máximo de los dos criterios emplea **modelos sustitutos separados** y muestra un ejemplo de placa con taladro circular y 15 evaluaciones [6, pp. 12–13].

En la versión pública consultada, el código ajusta dos procesos gaussianos y combina sus predicciones para una adquisición tipo *expected improvement*: `israelgarcia86/FFMcracking:src/modOptimization.py:26-57` ([código](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/modOptimization.py#L26-L57)). Usa cinco puntos iniciales por defecto y una malla de 100 candidatos para la adquisición: `israelgarcia86/FFMcracking:src/modOptimization.py:68-91` ([código](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/modOptimization.py#L68-L91)). La incertidumbre combinada es una aproximación, no necesariamente la distribución exacta del máximo.

El artículo y el código calculan el cambio energético mediante productos cruzados de fuerzas y desplazamientos de las configuraciones con y sin grieta [6, p. 12]; véase `israelgarcia86/FFMcracking:src/FFMcracking.py:288-291` ([código](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L288-L291)). Es coherente con la interpretación mediante reciprocidad indicada en el contexto del proyecto, aunque no se ha localizado en ese artículo una atribución explícita por nombre al teorema de Betti.

---

## 4. Publicaciones por punto de la hoja de ruta

Las referencias completas y sus DOI o enlaces están en §10. Las descripciones se apoyan en textos, resúmenes o registros consultados; no se atribuyen algoritmos concretos cuando no se pudieron comprobar.

### 4.1. Optimización y minimización del criterio acoplado

| Referencia | Aporte y relevancia |
|---|---|
| García y Mantič [6] | Formula la búsqueda de la geometría como minimización del máximo de los factores tensional y energético. Es la línea base directa para comparar cualquier sustitución del optimizador. |
| Doitrand, Martin y Leguillon [8] | Compara desarrollos asintóticos raccordados con cálculos FE completos en Abaqus/Standard. La aproximación asintótica reduce cálculos cuando la grieta iniciada es pequeña frente a las dimensiones características. |
| Jiménez-Alfaro, García y Doitrand [5] | Revisa la combinación de asintótica raccordada y CC. Puede orientar modelos reducidos, pero su dominio de validez debe verificarse caso por caso. |
| Martin y Carrère [9] | Propone una ley de efecto de tamaño identificada mediante tres cálculos FE para estimar la resistencia de estructuras entalladas. Es una alternativa específica de reducción de coste, no un optimizador universal. |
| Li y Leguillon [10] | Genera caminos potenciales y minimiza la energía respecto de ellos en problemas de iniciación y crecimiento. Es útil para estudiar búsquedas con más de una grieta o trayectoria. |
| Muñoz-Reja, Mantič y Távara [11] | Compara analíticamente el método de curvas del CC con PMTE-SC para una DCB con interfaz elástica. En ese problema obtiene las mismas predicciones bajo control de carga y desplazamiento. |
| Muñoz-Reja y colaboradores [12] | Implementa LEBIM combinado con CC en elementos de contorno 2D y proporciona una formulación trasladable a otros códigos. Es una referencia alternativa a XFEM, no la implementación de FFMcracking. |
| Muñoz-Reja, Mantič y Távara [45] | Identifica expresamente la minimización de la envolvente como problema no suave y no convexo. Presenta PMTE-SC en Abaqus para interfaces de tipo Winkler. |
| Jiménez-Alfaro y colaboradores [44] | Aplica el CC a la identificación inversa de propiedades de fractura de acero impreso con probetas entalladas. Su repositorio [AbaFracCC](https://github.com/sjimenezalfaro/AbaFracCC) construye y malla un modelo conforme por cada longitud, inserta una costura y ejecuta un análisis independiente. El posprocesado combina energías y tensiones. La segunda ronda documenta la lectura del script público en el [Anexo C](../C-revisiones-8-diciembre.md#c3-segunda-ronda). |
| Cruz-Reyes, Jiménez-Alfaro y Távara [46] | Usa datos generados mediante CC para entrenar redes que estiman propiedades de fractura. Es relevante como antecedente de modelos sustitutos, aunque su objetivo es identificación inversa, no directamente minimizar la longitud de grieta. |

### 4.2. Geometrías y tipos de grieta

| Referencia | Aporte y relevancia |
|---|---|
| García y Leguillon [13] | Estudia iniciación en modo mixto en una entalla en V con unión adhesiva. Es un caso para pasar de una trayectoria normal sencilla a esquinas e interfaces. |
| Mantič y García [14] | Analiza inicio y crecimiento del despegue fibra-matriz bajo carga transversal biaxial. Introduce geometría curva e interacción entre criterios de tensión y energía. |
| García, Paggi y Mantič [15] | Compara FFM y zona cohesiva para el efecto del tamaño de fibra en el despegue. Ayuda a identificar qué predicciones dependen de la familia de modelo. |
| García y colaboradores [16] | Aplica el CC a la iniciación y crecimiento de grietas transversales en laminados cruzados. Proporciona un referente mesoscópico ligado a la tesis del tutor. |
| García, Mantič y Graciani [17] | Modela el despegue alrededor de partículas esféricas. Es un caso de interfaz curva y geometría tridimensional distinta del taladro plano. |
| García, Mantič y Graciani [18] | Compara la aparición de un despegue frente a dos despegues simétricos. Señala la necesidad de admitir mecanismos candidatos competidores. |
| García, Carter, Ingraffea y Mantič [19] | Desarrolla un estudio numérico FFM 3D de fisuración transversal en laminados. Es un antecedente directo para valorar cuándo un modelo plano deja de ser representativo. |
| García, Mantič y Blázquez [20] | Incorpora tensiones térmicas residuales en laminados cruzados. Advierte que la generalización exige revisar el escalado energético, no solo añadir una geometría. |
| Kashtalyan, García y Mantič [21] | Estudia múltiples grietas de matriz en laminados cruzados. Es relevante para representar densidad de grietas y estados dañados sucesivos. |
| García, Justo, Simon y Mantič [22] | Compara experimentalmente el efecto de tamaño en laminados con modelos teóricos. Proporciona una referencia para validar cargas críticas, no solo convergencia numérica. |
| García, Justo, Zurita y Mantič [23] | Compara el efecto del tamaño de partículas con CC y observa el inicio mediante cámara rápida. Aporta validación experimental a escala microestructural. |
| García y Quintanas-Corominas [24] | Discute mediante simulaciones 3D la representatividad de modelos planos fibra-matriz. Es una comunicación reciente y pertinente para delimitar el alcance 2D del TFM. |
| Felger, Rosendahl, Leguillon y Becker [40] | Trata patrones de grieta en uniones bimateriales con un enfoque acoplado. Es útil para competencia entre caminos en esquinas e interfaces. |
| Weißgraeber y colaboradores [41] | Obtiene soluciones de FFM para grietas en taladros elípticos. Ofrece un escalón de complejidad natural después del taladro circular. |

### 4.3. Propagación después de la iniciación

| Referencia | Aporte y relevancia |
|---|---|
| Li y Leguillon [10] | Su implementación FE contempla iniciación y crecimiento de una o varias grietas. Los ejemplos numéricos contrastan con soluciones conocidas. |
| Mantič y García [14] | Estudia tanto el inicio como el crecimiento de despegues de interfaz. Permite distinguir el primer salto finito de estados posteriores. |
| Kashtalyan, García y Mantič [21] | Analiza la evolución de múltiples grietas de matriz. Es pertinente para daño progresivo, aunque no equivale a seguir una única grieta curvada. |
| Muñoz-Reja y colaboradores [25] | Combina LEBIM y FFM para inicio y propagación en la interfaz fibra-matriz bajo carga biaxial. Evalúa conjuntamente la condición tensional y la liberación energética incremental. |
| Muñoz-Reja y colaboradores [12] | Su implementación numérica de LEBIM+CC constituye una referencia para avance de despegues. La discretización y las incógnitas de interfaz difieren de las grietas XFEM del repositorio. |
| Muñoz-Reja y colaboradores [45] | Implementa PMTE-SC en Abaqus y lo compara con una DCB de referencia. Es especialmente útil para estudiar una formulación energética por pasos de carga. |
| Pimentel y colaboradores [30] | Usa Abaqus/Python y resortes de interfaz dañables para despegues simétricos y asimétricos. Compara los resultados con estudios analíticos anteriores. |
| Pimentel y colaboradores [31] | Extiende el análisis a una DCB 3D con interfaz tipo Winkler y subrutina Fortran. Compara con una referencia 2D y estudia la curvatura del frente. |
| Aranda y colaboradores [27] | Estudia experimental y numéricamente la desviación y parada de grietas en interfaces curvas. Es una fuente de validación de trayectorias, no debe confundirse con una implementación CC. |
| Herrera-Garrido, Mantič y Leguillon [28] | Trata crecimiento interfacial en modo II con fricción y disipación. Ilustra por qué el balance debe ampliarse cuando el contacto es no lineal. |
| Chao Correas y colaboradores [29] | Compara modelos dinámicos, PF cuasiestático y experimentos en propagación inestable. Muestra que ignorar la inercia puede alterar trayectorias y predicciones. |
| Aranda, Leguillon y García [47] | Estudia mecanismos secuenciales en laminados híbridos e incorpora máxima disipación al CC. Compara sus predicciones con resultados publicados experimentales y numéricos. |

### 4.4. Campo de fase y relación con FFM

| Referencia | Aporte y relevancia |
|---|---|
| Jiménez-Alfaro, Leguillon, Maurini y Reinoso [32] | Compara CC y PF al variar la relación entre longitud material y tamaño de probeta. En los casos estudiados las predicciones coinciden para razones pequeñas y difieren al aumentar. |
| Reinoso, Arteiro, Paggi y Camanho [33] | Compara FFM analítica y PF por elementos finitos para laminados delgados con taladro, frente a experimentos. Son **dos estrategias comparadas**, no un algoritmo híbrido FFM→PF. |
| Guillén-Hernández y colaboradores [34] | Combina PF en la matriz con zona cohesiva en la interfaz fibra-matriz. Es una referencia de acoplamiento entre mecanismos, pero no de PF+CC. |
| Guillén-Hernández y colaboradores [35] | Usa PF para estudiar efectos de resistencia *in situ* a microescala en compuestos de fibra larga. Es útil para seleccionar casos de validación microestructural. |
| Quintanas-Corominas y colaboradores [36] | Combina PF y zona cohesiva para delaminación inducida por fisuración de matriz. Aporta una referencia de interacción matriz-interfaz. |
| Molnár y colaboradores [37] | Relaciona la regularización de PF con el criterio acoplado. Es importante para interpretar la longitud de regularización y la resistencia efectiva sin equipararlas automáticamente a las de FFM. |
| Sangaletti y García [38] | Aplica PF a compuestos de fibra continua impresos en 3D. Aporta experiencia del tutor en trayectorias y diseño del material. |
| Chao Correas y colaboradores [29] | Señala límites de PF cuasiestático para propagación inestable. Es una advertencia para no validar trayectorias dinámicas únicamente con un modelo cuasiestático. |

---

## 5. Colaboradores y revisiones que conviene citar

- **Leguillon y Martin:** fundamento del criterio en entallas [1], implementación numérica con Doitrand [8] y procedimiento rápido [9].
- **Cornetti, Sapora y Carpinteri:** formulación acoplada de FFM [2] y modo mixto/efecto de tamaño en entallas [42].
- **Doitrand:** revisión general reciente [4], implementación FE/asintótica [8] y relación entre regularización PF y CC [37].
- **Weißgraeber, Becker, Felger y Rosendahl:** revisión general [3], taladros elípticos [41] y patrones en uniones bimateriales [40].
- **Yosibash:** criterio de iniciación 3D desde una entalla en V [39].
- **Camanho y Paggi:** resistencia de laminados con taladro [43], comparación FFM–PF [33] y comparación FFM–zona cohesiva [15].

**Orden de lectura recomendado:** [6], [3], [4], [8], [5], [11], [12], [19], [22], [28], [32] y [33], seguido de las tesis pertinentes de §8.

---

## 6. Notación y terminología

| Español | Inglés y uso |
|---|---|
| Mecánica de la fractura finita | *Finite Fracture Mechanics*, **FFM**; también MFF en español [1–3, 6]. |
| Criterio acoplado | *Coupled Criterion*, **CC**; también CC-FFM o CA-MFF [4, 6]. Combina condiciones tensional y energética. |
| Tasa de liberación de energía incremental | *Incremental energy release rate*. Para una convención con energía liberada positiva puede escribirse \(\bar G=-\Delta\Pi/\Delta A\), cuidando trabajo externo y signos [1, 25]. |
| Longitud característica | *Characteristic/material length*. En modo I isotrópico puede usarse la escala \(\ell_{\mathrm{ch}}=K_{Ic}^{2}/\sigma_c^{2}=E'G_c/\sigma_c^{2}\), con \(E'=E\) en tensión plana y \(E/(1-\nu^2)\) en deformación plana. Los factores numéricos dependen de la convención [3, 32]. |
| Índice o número de fragilidad | *Brittleness index/number*: parámetro adimensional que relaciona escalas materiales y geométricas. No hay una única definición universal; conviene dar siempre la fórmula empleada [3, 9]. |
| PMTE-SC | *Principle of Minimum Total Energy subjected to a Stress Condition*: minimización de energía total bajo condición tensional y para una carga dada [11, 45]. |
| LEBIM | *Linear Elastic Brittle Interface Model*: modelo de interfaz elástica lineal frágil, combinable con CC [12, 25]. |
| Zona cohesiva | *Cohesive Zone Model*, **CZM**. No es sinónimo de LEBIM+CC [15, 34]. |
| Campo de fase | *Phase Field*, **PF**. Su longitud de regularización debe calibrarse según la formulación; no debe identificarse sin demostración con la longitud crítica FFM [32, 37]. |

Para la formulación del caso actual, [6] usa factores \(k_{SC}\), \(k_{EC}\) y \(k_{CC}\); pueden renombrarse como \(t\), siempre manteniendo la convención explícita.

---

## 7. Problemas abiertos y propuestas para el TFM

**Lo que señalan las fuentes.** García y Mantič identifican extensiones de la geometría inicial a más parámetros y tratamiento de mixticidad [6]. La dificultad de una minimización no suave y no convexa está documentada por Muñoz-Reja y colaboradores [45]. Las comparaciones FFM–PF muestran tanto proximidad como diferencias dependientes de escala [32, 33].

**Propuestas propias para el plan:**

1. **Optimización 1D robusta.** Comparar la base bayesiana existente con búsqueda global acotada, métodos sin derivadas y estrategias híbridas. Examinar extremos, cruces y mínimos de las ramas: el primer cruce no garantiza el mínimo global. Medir error en carga y longitud, número de resoluciones FE y sensibilidad a malla y ruido.
2. **Generalización progresiva.** Pasar del taladro circular a geometrías elípticas y después a modo mixto e interfaces. En 3D la energía disipada depende de superficie; con mixticidad puede depender también del modo de fractura [13, 19, 40, 41].
3. **Tensiones residuales y fricción.** La expresión cuadrática simple de la energía presupone elasticidad lineal y carga proporcional sin términos incompatibles. Tensiones residuales y disipación por fricción obligan a revisar el balance y el trabajo externo [20, 28].
4. **Propagación.** Tras cada salto, actualizar geometría, estado tensional y energía; contrastar una estrategia de avances discretos con PMTE-SC y casos de interfaz publicados [10–12, 30, 31]. Para propagación inestable, declarar la limitación cuasiestática o incorporar dinámica [29].
5. **PF para proponer geometrías.** Explorar PF como generador de trayectorias candidatas y evaluar después el CC sobre una representación de grieta aguda. Esto es una **hipótesis de trabajo**, no un resultado de [33]; exigiría controlar calibración, extracción geométrica, doble cómputo de energía y convergencia de malla y regularización.

---

## 8. Tesis relacionadas

| Autor y año | Título; dirección; fuente |
|---|---|
| García, 2014 | *Crack initiation in composites at micro and meso scales. Development and applications of finite fracture mechanics*. Director: V. Mantič. [idUS](https://idus.us.es/items/ca1104c9-4bd1-4a07-a850-715dbf26b2e7). |
| Távara, 2010 | *Damage initiation and propagation in composite materials. Boundary element analysis using weak interface and cohesive zone models*. Directores: V. Mantič y E. Graciani. [idUS](https://idus.us.es/items/4cabe176-7274-4a98-81da-587947ea53b1). |
| Muñoz-Reja, 2021 | *Analytical and numerical predictions by LEBIM and FFM for interface cracks in composites and their joints*. Directores: L. Távara y V. Mantič. [idUS](https://idus.us.es/items/5b80ddbd-5a16-4eb9-b32b-23a74e91618c). |
| Guillén-Hernández, 2020 | *Computational Fracture Mechanics for Reliability of Composites at the Micro and Macro Scales*. Directores: M. Paggi y J. Reinoso. [idUS](https://idus.us.es/items/e52b12a5-4e35-4eb2-ab60-f9d9632eba13). |
| Jiménez-Alfaro, 2023 | *Fracture analysis of advanced ceramics*. Sorbonne Université; dirección de D. Leguillon y C. Maurini. Es una tesis relacionada, **no una tesis de la US**. [HAL](https://theses.hal.science/tel-04694320). |
| Aranda, 2022 | *Crack arrest by curved interfaces. Experimental and numerical analysis*. Directores: I. García y J. Reinoso. [idUS](https://idus.us.es/items/4bb8f40d-3a40-43d8-8ceb-e17528f8c7d4). |
| Sangaletti, 2024 | *Toughening mechanisms in 3D printing: a numerical and experimental study*. Director confirmado: I. García. [idUS](https://idus.us.es/items/7e21720f-f950-426e-9aed-7a77e591f87b); [Dialnet](https://dialnet.unirioja.es/servlet/tesis?codigo=331208). |

---

## 9. Afirmaciones clave y confianza

| Afirmación | Fuente | Confianza |
|---|---|---|
| García dirige actualmente TEP-1007; GERM es TEP-131. | SISIUS y PRISMA, §2 | Alta; existe discrepancia en otro directorio. |
| El trabajo de 2025 y el código consultado utilizan dos sustitutos separados. | [6]; código citado en §3 | Alta. |
| La comunicación ECF21 existió. | [7], directorio US | Alta; publicación en *Procedia*: no verificada. |
| PMTE-SC y el CC clásico coinciden en la DCB analítica estudiada. | [11] | Alta para ese caso; no implica equivalencia universal. |
| El trabajo de Reinoso de 2017 compara FFM y PF. | [33] | Alta; no demuestra un algoritmo híbrido general. |
| CC y PF coinciden para razones pequeñas de longitud material/tamaño en los casos estudiados. | [32] | Alta para esos casos; no extrapolar sin validación. |
| La inercia puede cambiar la predicción de propagación inestable. | [29] | Alta dentro del alcance experimental y numérico del estudio. |
| PF como generador de candidatos para CC sería novedoso para el TFM. | Propuesta de §7 | Baja hasta completar una búsqueda específica de antecedentes. |

---

## 10. Bibliografía verificada

**Estado:** `[V]` indica metadatos contrastados mediante DOI, Crossref, OpenAlex, editor o registro institucional. `[C]` identifica comunicación o contribución de congreso; no se ha comprobado en todos los casos su arbitraje. «Sin DOI localizado» no significa que se haya demostrado su inexistencia.

1. **[V]** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids*, 21(1), 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
2. **[V]** Cornetti, P.; Pugno, N.; Carpinteri, A.; Taylor, D. (2006). “Finite fracture mechanics: A coupled stress and energy failure criterion”. *Engineering Fracture Mechanics*, 73(14), 2021–2033. [DOI](https://doi.org/10.1016/j.engfracmech.2006.03.010).
3. **[V]** Weißgraeber, P.; Leguillon, D.; Becker, W. (2016). “A review of Finite Fracture Mechanics: crack initiation at singular and non-singular stress raisers”. *Archive of Applied Mechanics*, 86, 375–401. [DOI](https://doi.org/10.1007/s00419-015-1091-7).
4. **[V]** Doitrand, A.; Duminy, T.; Girard, H.; Chen, X. (2024). “A review of the coupled criterion”. *Journal of Theoretical, Computational and Applied Mechanics*. [DOI](https://doi.org/10.46298/jtcam.11072); [HAL](https://hal.science/hal-04023438).
5. **[V]** Jiménez-Alfaro, S.; García García, I.; Doitrand, A. (2025). “Review of the matched asymptotic approach of the coupled criterion”. *Comptes Rendus Mécanique*, 353(G1), 339–357. [DOI](https://doi.org/10.5802/crmeca.285).
6. **[V; C]** García, I. G.; Mantič, V. (2025). “Implementación en un código comercial del criterio acoplado de la mecánica de la fractura finita”. *Revista española de mecánica de la fractura*, 9, 9–14. Sin DOI localizado. [Editor, PDF](https://gef.es/wp-content/uploads/2026/03/revista-espanola-mecanica-fractura-vol9-2025-enlazado.pdf#page=19); [Dialnet](https://dialnet.unirioja.es/servlet/articulo?codigo=10655269).
7. **[V como comunicación; C]** García, I. G.; Mantič, V. (2016). “Computational prediction of crack initiation by combining the coupled criterion of FFM and XFEM”. ECF21, Catania. Sin DOI ni publicación en actas confirmados. [Directorio US](https://www.us.es/trabaja-en-la-us/directorio/israel-garcia-garcia).
8. **[V]** Doitrand, A.; Martin, E.; Leguillon, D. (2020). “Numerical implementation of the coupled criterion: Matched asymptotic and full finite element approaches”. *Finite Elements in Analysis and Design*, 168, 103344. [DOI](https://doi.org/10.1016/j.finel.2019.103344).
9. **[V]** Martin, E.; Carrère, N. (2023). “A fast procedure to predict the notch strength with the coupled criterion”. *Engineering Fracture Mechanics*, 284, 109257. [DOI](https://doi.org/10.1016/j.engfracmech.2023.109257).
10. **[V]** Li, J.; Leguillon, D. (2018). “Finite element implementation of the coupled criterion for numerical simulations of crack initiation and propagation in brittle materials”. *Theoretical and Applied Fracture Mechanics*, 93, 105–115. [DOI](https://doi.org/10.1016/j.tafmec.2017.07.010).
11. **[V]** Muñoz-Reja, M.; Mantič, V.; Távara, L. (2022). “Comparative analytical study of the coupled criterion and the principle of minimum total energy with stress condition applied to linear elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 119, 103274. [DOI](https://doi.org/10.1016/j.tafmec.2022.103274).
12. **[V]** Muñoz-Reja, M.; Távara, L.; Mantič, V.; Cornetti, P. (2020). “A numerical implementation of the Coupled Criterion of Finite Fracture Mechanics for elastic interfaces”. *Theoretical and Applied Fracture Mechanics*, 108, 102607. [DOI](https://doi.org/10.1016/j.tafmec.2020.102607).
13. **[V]** García, I. G.; Leguillon, D. (2012). “Mixed-mode crack initiation at a v-notch in presence of an adhesive joint”. *International Journal of Solids and Structures*, 49, 2138–2149. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.018).
14. **[V]** Mantič, V.; García, I. G. (2012). “Crack onset and growth at the fibre–matrix interface under a remote biaxial transverse load. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 49, 2273–2290. [DOI](https://doi.org/10.1016/j.ijsolstr.2012.04.023).
15. **[V]** García, I. G.; Paggi, M.; Mantič, V. (2014). “Fiber-size effects on the onset of fiber–matrix debonding under transverse tension: A comparison between cohesive zone and finite fracture mechanics models”. *Engineering Fracture Mechanics*, 115, 96–110. [DOI](https://doi.org/10.1016/j.engfracmech.2013.10.014).
16. **[V]** García, I. G.; Mantič, V.; Blázquez, A.; París, F. (2014). “Transverse crack onset and growth in cross-ply [0/90]s laminates under tension. Application of a coupled stress and energy criterion”. *International Journal of Solids and Structures*, 51, 3844–3856. [DOI](https://doi.org/10.1016/j.ijsolstr.2014.06.015).
17. **[V]** García, I. G.; Mantič, V.; Graciani, E. (2015). “A model for the prediction of debond onset in spherical-particle-reinforced composites under tension. Application of a coupled stress and energy criterion”. *Composites Science and Technology*, 106, 60–67. [DOI](https://doi.org/10.1016/j.compscitech.2014.10.010).
18. **[V]** García, I. G.; Mantič, V.; Graciani, E. (2015). “Debonding at the fibre–matrix interface under remote transverse tension. One debond or two symmetric debonds?”. *European Journal of Mechanics A/Solids*, 53, 75–88. [DOI](https://doi.org/10.1016/j.euromechsol.2015.02.007).
19. **[V]** García, I. G.; Carter, B. J.; Ingraffea, A. R.; Mantič, V. (2016). “A numerical study of transverse cracking in cross-ply laminates by 3D finite fracture mechanics”. *Composites Part B*, 95, 475–487. [DOI](https://doi.org/10.1016/j.compositesb.2016.03.023).
20. **[V]** García, I. G.; Mantič, V.; Blázquez, A. (2018). “The effect of residual thermal stresses on transverse cracking in cross-ply laminates: an application of the coupled criterion of the finite fracture mechanics”. *International Journal of Fracture*, 211, 61–74. [DOI](https://doi.org/10.1007/s10704-018-0276-9).
21. **[V]** Kashtalyan, M.; García, I. G.; Mantič, V. (2018). “Coupled stress and energy criterion for multiple matrix cracking in cross-ply composite laminates”. *International Journal of Solids and Structures*, 139–140, 189–199. [DOI](https://doi.org/10.1016/j.ijsolstr.2018.01.033).
22. **[V]** García, I. G.; Justo, J.; Simon, A.; Mantič, V. (2019). “Experimental study of the size effect on transverse cracking in cross-ply laminates and comparison with the main theoretical models”. *Mechanics of Materials*, 128, 24–37. [DOI](https://doi.org/10.1016/j.mechmat.2018.09.006).
23. **[V]** García García, I.; Justo, J.; Zurita Van-Dinter, A.; Mantič, V. (2025). “Particle size effect on the strength of particle-reinforced composites. Experimental analysis and comparison with the coupled criterion”. *Comptes Rendus Mécanique*, 353, 627–646. [DOI](https://doi.org/10.5802/crmeca.293).
24. **[V; C]** García, I. G.; Quintanas-Corominas, A. (2026). “Representatividad de los análisis planos en la iniciación del fallo en la interfaz fibra-matriz en materiales compuestos”. *Revista española de mecánica de la fractura*, 12, 71–76. Sin DOI localizado. [PRISMA](https://prisma.us.es/publicacion/291168).
25. **[V]** Muñoz-Reja, M.; Távara, L.; Mantič, V.; Cornetti, P. (2016). “Crack onset and propagation at fibre–matrix elastic interfaces under biaxial loading using finite fracture mechanics”. *Composites Part A*, 82, 267–278. [DOI](https://doi.org/10.1016/j.compositesa.2015.09.023).
26. **[V]** Távara, L.; Moreno, L.; Paloma, E.; Mantič, V. (2019). “Accurate modelling of instabilities caused by multi-site interface-crack onset and propagation in composites using the sequentially linear analysis and Abaqus”. *Composite Structures*, 225, 110993. [DOI](https://doi.org/10.1016/j.compstruct.2019.110993).
27. **[V]** Aranda, M. T.; García, I. G.; Reinoso, J.; Mantič, V.; Paggi, M. (2020). “Crack arrest through branching at curved weak interfaces: An experimental and numerical study”. *Theoretical and Applied Fracture Mechanics*, 105, 102389. [DOI](https://doi.org/10.1016/j.tafmec.2019.102389).
28. **[V]** Herrera-Garrido, M. A.; Mantič, V.; Leguillon, D. (2025). “Application of the coupled criterion to interface crack growth in the end-notched flexure test considering friction between the crack faces”. *International Journal of Fracture*, 249, artículo 53. [DOI](https://doi.org/10.1007/s10704-025-00866-y).
29. **[V]** Chao Correas, A.; Reinoso, J.; Cornetti, P.; Corrado, M. (2024). “On the (lack of) representativeness of quasi-static variational fracture models for unstable crack propagation”. *Journal of the Mechanics and Physics of Solids*, 186, 105573. [DOI](https://doi.org/10.1016/j.jmps.2024.105573).
30. **[V; C]** Pimentel, J.; Muñoz-Reja, M.; Távara, L.; Mantič, V. (2025). “Predicción de múltiples despegues en las interfases fibra-matriz bajo carga transversal usando el principio de minimización de la energía total sujeto a una condición en tensiones”. *Revista española de mecánica de la fractura*, 9, 39–44. Sin DOI localizado. [Dialnet](https://dialnet.unirioja.es/servlet/articulo?codigo=10657046).
31. **[V; C]** Pimentel, J.; Muñoz-Reja, M.; Távara, L.; Mantič, V. (2026). “El inicio y la propagación de la delaminación en un modelo 3D de DCB mediante la minimización de la energía total sujeta a una condición en tensiones”. *Revista española de mecánica de la fractura*, 11, 51–56. Sin DOI localizado. [Dialnet](https://dialnet.unirioja.es/servlet/articulo?codigo=10933266).
32. **[V]** Jiménez-Alfaro, S.; Leguillon, D.; Maurini, C.; Reinoso, J. (2025). “A dialogue between Finite Fracture Mechanics and Phase Field approaches to fracture for predicting crack nucleation at the microscale”. *International Journal of Fracture*, 249, artículo 13. [DOI](https://doi.org/10.1007/s10704-024-00819-x).
33. **[V]** Reinoso, J.; Arteiro, A.; Paggi, M.; Camanho, P. P. (2017). “Strength prediction of notched thin ply laminates using finite fracture mechanics and the phase field approach”. *Composites Science and Technology*, 150, 205–216. [DOI](https://doi.org/10.1016/j.compscitech.2017.07.020).
34. **[V]** Guillén-Hernández, T.; García, I. G.; Reinoso, J.; Paggi, M. (2019). “A micromechanical analysis of inter-fiber failure in long reinforced composites based on the phase field approach of fracture combined with the cohesive zone model”. *International Journal of Fracture*, 220, 181–203. [DOI](https://doi.org/10.1007/s10704-019-00384-8).
35. **[V]** Guillén-Hernández, T.; Quintana-Corominas, A.; García, I. G.; Reinoso, J.; Paggi, M.; Turón, A. (2020). “In-situ strength effects in long fibre reinforced composites: A micro-mechanical analysis using the phase field approach of fracture”. *Theoretical and Applied Fracture Mechanics*, 108, 102621. [DOI](https://doi.org/10.1016/j.tafmec.2020.102621).
36. **[V]** Quintanas-Corominas, A.; Turón, A.; Reinoso, J.; Casoni, E.; Paggi, M.; Mayugo, J. A. (2020). “A phase field approach enhanced with a cohesive zone model for modeling delamination induced by matrix cracking”. *Computer Methods in Applied Mechanics and Engineering*, 358, 112618. [DOI](https://doi.org/10.1016/j.cma.2019.112618).
37. **[V]** Molnár, G.; Doitrand, A.; Estevez, R.; Gravouil, A. (2020). “Toughness or strength? Regularization in phase-field fracture explained by the coupled criterion”. *Theoretical and Applied Fracture Mechanics*, 109, 102736. [DOI](https://doi.org/10.1016/j.tafmec.2020.102736).
38. **[V]** Sangaletti, S.; García, I. G. (2022). “Fracture tailoring in 3D printed continuous fibre composite materials using the Phase field approach for fracture”. *Composite Structures*, 300, 116127. [DOI](https://doi.org/10.1016/j.compstruct.2022.116127).
39. **[V]** Yosibash, Z.; Mittelman, B. (2016). “A 3-D failure initiation criterion from a sharp V-notch edge in elastic brittle structures”. *European Journal of Mechanics A/Solids*, 60, 70–94. [DOI](https://doi.org/10.1016/j.euromechsol.2016.06.003).
40. **[V]** Felger, J.; Rosendahl, P. L.; Leguillon, D.; Becker, W. (2019). “Predicting crack patterns at bi-material junctions: A coupled stress and energy approach”. *International Journal of Solids and Structures*, 164, 191–201. [DOI](https://doi.org/10.1016/j.ijsolstr.2019.01.015).
41. **[V]** Weißgraeber, P.; Felger, J.; Geipel, D.; Becker, W. (2016). “Cracks at elliptical holes: Stress intensity factor and Finite Fracture Mechanics solution”. *European Journal of Mechanics A/Solids*, 55, 192–198. [DOI](https://doi.org/10.1016/j.euromechsol.2015.09.002).
42. **[V]** Cornetti, P.; Sapora, A.; Carpinteri, A. (2013). “Mode mixity and size effect in V-notched structures”. *International Journal of Solids and Structures*, 50, 1562–1582. [DOI](https://doi.org/10.1016/j.ijsolstr.2013.01.026).
43. **[V]** Camanho, P. P.; Erçin, G. H.; Catalanotti, G.; Mahdi, S.; Linde, P. (2012). “A finite fracture mechanics model for the prediction of the open-hole strength of composite laminates”. *Composites Part A*, 43, 1219–1225. [DOI](https://doi.org/10.1016/j.compositesa.2012.03.004).
44. **[V]** Jiménez-Alfaro, S.; Ferreira, L. M.; Gani, Z.; Mantič, V.; Távara, L. (2026 en línea; volumen anunciado 2027). “Fracture toughness evaluation of extrusion-based additively manufactured 17-4PH stainless steel using U-notched specimens”. *Theoretical and Applied Fracture Mechanics*, 149, 106063. [DOI](https://doi.org/10.1016/j.tafmec.2026.106063).
45. **[V; C]** Muñoz-Reja, M.; Mantič, V.; Távara, L. (2022). “Implementación computacional del principio de mínima energía total sometido a una condición de tensión (PMTE-SC) del criterio acoplado de la mecánica de la fractura finita aplicado al LEBIM”. *Revista española de mecánica de la fractura*, 3, 167–172. Sin DOI localizado. [Dialnet](https://dialnet.unirioja.es/servlet/articulo?codigo=8694912).
46. **[V; C]** Cruz-Reyes, J.; Jiménez-Alfaro, S.; Távara, L. (2026). “Integración del criterio acoplado y el aprendizaje automático para la predicción del inicio de fractura en materiales frágiles”. *Revista española de mecánica de la fractura*, 11, 99–104. Sin DOI localizado. [Dialnet](https://dialnet.unirioja.es/servlet/articulo?codigo=10933847).
47. **[V; C]** Aranda, M. T.; Leguillon, D.; García, I. G. (2023). “Predicción de daño de compuestos híbridos con capas ultradelgadas de carbono/epoxi utilizando el criterio acoplado”. *Revista española de mecánica de la fractura*, 6, 233–238. Sin DOI localizado. [PRISMA](https://prisma.us.es/publicacion/230795).
48. **[V; C]** García, I. G.; Mantič, V.; Graciani, E. (2014). “Crack onset at the spherical-inclusion matrix interface. Application of a coupled stress and energy criterion”. *Procedia Materials Science*, 3, 1336–1341. [DOI](https://doi.org/10.1016/j.mspro.2014.06.216).
49. **[V; C]** Távara, L.; García, I. G.; Vodička, R.; Panagiotopoulos, C. G.; Mantič, V. (2016). “Revisiting the problem of debond initiation at fibre-matrix interface under transversal biaxial loads. A comparison of several non-classical fracture mechanics approaches”. *Key Engineering Materials*, 713, 232–235. [DOI](https://doi.org/10.4028/www.scientific.net/KEM.713.232).
50. **[V; C]** Kashtalyan, M.; García, I. G.; Mantič, V. (2016). “Evolution of crack density in cross-ply laminates. Application of a coupled stress and energy criterion”. *Key Engineering Materials*, 713, 262–265. [DOI](https://doi.org/10.4028/www.scientific.net/KEM.713.262).

**Límites de la consulta.** Algunas páginas editoriales devolvieron errores de acceso o límite de peticiones; por ello, en varios casos se verificaron metadatos y resumen sin disponer del texto completo. No se ejecutaron Abaqus ni pruebas.
