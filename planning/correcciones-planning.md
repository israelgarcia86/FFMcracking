# Correcciones y mejoras a incluir en `planning/` (enfoque TFM)

> **Propósito:** Lista de correcciones técnicas, ajustes de coherencia interna y contenidos de TFM que **deben incluirse** al actualizar la carpeta `planning/`.  
> **Fuera de alcance por decisión del autor:** gestión de licencias (Abaqus y terceros), estado de ramas/commits de git y planificación/estimación de tiempos o recorte de alcance por horas.
>
> **Estado de lectura:** los puntos 1–28 son el registro original, no 28 tareas aún abiertas. Antes de aplicarlos, consultar el [Anexo B](anexos/B-comprobaciones-7-diciembre.md) y el [balance de la tercera pasada](#pasada-gpt-6-astra).
>
> **Estado al 8 de diciembre:** los puntos 29–47 también están comprobados y aplicados al plan. El registro de cada uno, y el de las rondas de revisión posteriores, está en el [Anexo C](anexos/C-revisiones-8-diciembre.md).

---

## 1. Incoherencias internas entre documentos a corregir

1. **Eliminar duplicidad de `F0-T4` en `09-issues-propuestos.md` (borrador #3 vs. borrador #7):**
   - En `09-issues-propuestos.md:188–204` (borrador #3, Fase 2), retirar la identificación de nodos de contorno por instancia y etiqueta como tarea nueva de Fase 2 (o referenciarla como ya cubierta por el borrador #7 / `F0-T4` en `02b`).
2. **Resolver la contradicción Mínimo vs. Objetivo de `F2-T2` (`04` y `08`):**
   - `04-fase2-generalizacion.md:16` clasifica `F2-T2` (grietas de varios segmentos) como **Objetivo**, pero el grafo `04:315` hace que `F2-T4` (**Mínimo**) dependa de `F2-T3` ← `F2-T2`, y `08-cronograma-hitos-y-riesgos.md:110` mete `F2-T1 a T4` dentro de **H4 · Generalización mínima**.
   - **Incluir una decisión coherente:** o promocionar `F2-T2` y `F2-T3` a nivel **Mínimo** en `04:16`, o desacoplar `F2-T4` (grieta recta con inicio y ángulo) de las polilíneas para que H4 no dependa de `F2-T2`.
3. **Alinear la alternativa `P1` en el grafo de `08-cronograma-hitos-y-riesgos.md`:**
   - Si no se recuperan los arreglos en `F0-T1`, `02b:263` y `08:23, 181` indican que pasan a `F2-T1` y el criterio tensional a `F1-T4`, pero el grafo `08:30–80` marca `F0-T1` como bloqueo rígido de `F1-T2..T6`. **Incluir** la dependencia condicional en el diagrama/texto de `08`.
4. **Completar la matriz de cobertura de `07-validacion-y-pruebas.md` §9 (`07:226–260`):**
   - **Incluir** filas para las tareas técnicas omitidas: **`F4-T1`** (decisión de entorno), **`F3-T5`** (validación de Fase 3) y **`F3-T9`** (salida de resultados: traza y figuras como mínimo), o indicar explícitamente de qué tarea heredan sus niveles `N1`–`N5`.
5. **Precisar la redacción sobre los «294 DOI comprobados» (`README.md:151` y `10-referencias.md:264`):**
   - **Cambiar** la redacción a «294 DOI únicos verificados en Crossref/doi.org (metadatos, no contenido ni valores numéricos)», para que sea coherente con las advertencias de `10:15`, `R1` y `R5`.

---

## 2. Correcciones de arquitectura, algoritmos y anexos (`01`, `02`, `03`, `anexos/`)

### 2.1 Arquitectura y `modConfig.py` (`02-arquitectura-y-configuracion.md`)

6. **Definir cómo recibe `minimize_cc` la ruta de la traza JSON (`02:109, 238, 304`):**
   - `02:109` promete guardar `<outRoute>/ffm-trace.json`, pero `minimize_cc(objective, bounds, config=None, stress_factor=None)` no recibe `outRoute` ni `trace_path`.
   - **Incluir** un parámetro opcional `trace_path=None` en `minimize_cc` (o un campo explícito en `FFMConfig` suministrado desde el ejemplo).
7. **Corregir y completar el diseño de `FFMConfig` (`02:90–165, 217`):**
   - **Derivar `_NAMES` explícitamente** como unión de las claves de `_CHOICES`, `_NUMBERS` y `_BOOLEANS` (no con `[name for name in dir() if name.isupper() ...]`, que expondría sin validación cualquier constante auxiliar futura en mayúsculas).
   - **Tratar explícitamente el caso `OPTIMIZER == OPTIMIZER_FALLBACK`** (ambos arrancan en `'bayesian'`; aclarar que si coinciden no se re-ejecuta la misma estrategia como respaldo, en línea con `02:255`).
   - **Unificar el inventario de banderas frente a parámetros internos:** incluir `PATH_POINTS` en el esquema inicial de `modConfig.py` si es de Fase 1–2 y dejar explícito si los parámetros de `'crossing'` (`eta`, `n0`, `delta`) son banderas de `modConfig` o argumentos internos de estrategia.
   - **Validación compatible con NumPy en Python 2.7:** contemplar `(numbers.Integral, np.integer)` y `(numbers.Real, np.floating)` en `_check_number` para evitar rechazos con escalares de NumPy antiguo.
8. **Especificar el contrato entre `minimize_cc`, `CrackResults` (`src/modVisualization.py`) y `random` (`02` §3–4, `03` §2.2):**
   - En `example2.py:42`, `results.save_if_best` se invoca dentro de `objective(L)` y copia `-EC-with.odb`. **Incluir** cómo se sincroniza `CrackResults` con la mejor evaluación global cuando hay caché, poda por `stress_factor`, respaldo (`OPTIMIZER_FALLBACK`) o repetición de trazas (*replay*).
   - **Incluir** el aislamiento del estado global de `random` (`random.getstate()`/`setstate()`) en la estrategia `'bayesian'` al aplicar `RANDOM_SEED`, para no alterar el generador global de la sesión Abaqus/CAE.

### 2.2 Fundamentos, `'crossing'` y scripts del Anexo A (`01`, `03`, `anexos/`)

9. **Añadir dos salvedades matemáticas en `01-fundamentos-comunes.md` (`01:108, 118`):**
   - En §6 (`01:108`), aclarar que $\lambda\nabla t_{SC}+(1-\lambda)\nabla t_{EC}=\mathbf{0}$ es condición necesaria sólo para **óptimos interiores con ramas diferenciables** (en bordes interviene el cono normal y en quiebros de $t_{SC}$ el subdiferencial de Clarke).
   - En §7 (`01:118`, tensión uniforme), precisar que las longitudes mayores que el cruce cumplen ambos criterios con la misma carga **mientras $t_{EC}(l)\le t_{SC}$**, no necesariamente para todo $l > l_{\text{cruce}}$ si $t_{EC}$ vuelve a crecer.
10. **Unificar el modelo de «energía escalonada» entre `benchmark_semianalitico.py` y `prototipo_crossing.py`:**
    - `benchmark_semianalitico.py:370–371` (`escalonado-sintetico.png`) usa un **diente de sierra** $\sqrt{G_c\,l/RE(l_{ef})}$ (longitud nominal en `DE` y cuantizada en `RE`), mientras `prototipo_crossing.py:248` prueba una **escalera constante** $\sqrt{G_c\,l_{ef}/RE(l_{ef})}$.
    - Como `evaluate_DE` en `src/FFMcracking.py` usa longitud de ruta (casi nominal), el diente de sierra es más fiel al código actual. **Incluir ambos modelos** (diente de sierra y escalera) en `prototipo_crossing.py` y documentar la distinción en el Anexo A.
11. **Corregir la inconsistencia sobre detección de «no unimodalidad» en `03-fase1-optimizacion.md` §7.4 (`03:299`):**
    - La tabla de fallos promete activar respaldo ante «varios cambios de signo incompatibles con la poda», pero ni el diagrama (§7.1), ni el pseudocódigo (§7.2) ni el prototipo implementan tal detección (en el Caso D devuelve el 3.er cruce con 29 % de error y `estado='cruce'`).
    - **Incluir** o bien una regla explícita de sospecha/detección (p. ej., cota garantizada desde $a_0$ por encima de un umbral que dispare refinamiento del barrido o aviso de no unimodalidad), o bien ajustar §7.4 para no prometer una detección que el algoritmo no realiza.
12. **Incluir guardas y matices en el pseudocódigo de `'crossing'` (`03` §7.2–7.3 y `prototipo_crossing.py`):**
    - Validación previa de $l_{\min}>0$, $t_{SC}>0$, $t_{EC}>0$ y recorte explícito donde $t_{SC}=\infty$ antes de aplicar `math.log`.
    - Precisar que, con margen de ruido $\eta>0$, la cota superior $\min(t_{EC}(a), t_{SC}(b))$ hereda la incertidumbre de orden $\eta$ de $t_{EC}(a)$.
    - Proteger `m = max(a, b - tol_l)` en la rama `StopIteration` de Brent para evitar rebasar `a` por redondeo.
    - Distinguir si el presupuesto se agota durante el refinamiento del cruce o durante la comprobación de valle (`crece`) cuando el cruce ya había convergido.
    - En la implementación de `src/`, comprobar la monotonía de $t_{SC}$ directamente sobre el perfil discreto extraído del ODB (no sobre una malla fija arbitraria de 400 puntos).
13. **Afines del Anexo A y `'bayesian_composite'` (`03` §8, `A-benchmark-semianalitico.md`, `benchmark_semianalitico.py`):**
    - Añadir en `PlacaConTaladro.optimo()` (`benchmark_semianalitico.py:134–138`) la comprobación real de que $t'_{EC}(l_c) < 0$ prometida en su docstring.
    - Citar/usar la integral cerrada exacta del reescalado de Kirsch: $\int_R^b (1 + \frac{R^2}{2x^2} + \frac{3R^4}{2x^4})\,dx = b - \frac{R^2}{2b} - \frac{R^4}{2b^3} = 9.945 \Rightarrow c_w \approx 1.00553$.
    - Contrastar el ajuste de $F(s)$ (escrito de memoria) con las tablas exactas de Tada (2000) / Bowie (1956) (especialmente alrededor de $a/R \approx 0.5$) antes de citarlo en la memoria.
    - En `03` §8, aclarar que la EI cerrada maximiza la mejora esperada de **$\ln t_{CC}$** (mejora relativa a primer orden), no de $t_{CC}$ lineal.

---

## 3. Puntos ciegos respecto al código real (`src/` y `.inp`) a incluir en Fases 0–4

14. **Precisión y semántica de `NFORC1`/`NFORC2` en `src/FFMcracking.py:108–136` (incluir en `F0-T4` / `F2-T1`):**
    - Actualmente `U` y `RF` se leen con `n.dataDouble`, pero **`NFORC1` y `NFORC2` se leen con `n.data` (precisión simple)** y se acumulan elementalmente con `-= n.data`. Por tanto, la doble precisión para $RE$ **no está resuelta en modelos con cargas aplicadas**.
    - Además, mezclar `RF` y `-NFORC` en nodos compartidos o con presiones distribuidas puede dar resultados incorrectos frente a `CF`/trabajo externo. **Incluir** la migración de `NFORC` a doble precisión (si Abaqus la expone) y una validación explícita con cargas concentradas y presiones distribuidas en `F2-T1`.
15. **Rediseño explícito de `evaluate_DE` (`src/FFMcracking.py:293–328`, incluir en `F2-T2` y `F3-T1`):**
    - Hoy `evaluate_DE` no calcula longitudes geométricas: traza `Path-1` con 100 puntos sobre `odbECwith`, consulta `S11` con `XYDataFromPath(..., TRUE_DISTANCE)` y resta `data[-1,0] - data[0,0]` (recortando extremos fuera de la malla). Ante `VisError` devuelve `inf`, mientras que `extractStressesBetween2points` devuelve un array 2D de ceros (políticas de fallo incompatibles).
    - **Incluir** como requisito explícito en `F2-T2` y `F3-T1`: rediseñar `evaluate_DE` para (a) sumar únicamente los **tramos candidatos** (nunca los consolidados), (b) soportar polilíneas/curvas y **grietas con dos puntas** (p. ej. grieta central de Griffith en `05` §10), y (c) unificar el manejo de `VisError` entre `evaluate_DE` y la extracción de tensiones.
16. **Documentar los fallos reales del código en `origin/5-calculate-advancing-cracks` (`04:293, 340`, `05:35` y `P5`):**
    - Más allá de los argumentos por defecto mutables, `FFM_Crack.__init__` contiene `added_crack_type = ['straight']*len(added_crack_geom)` en su propia firma (**`NameError` en tiempo de importación**), tiene el typo `consolidade_crack_extension` y mantiene `import *` dentro de funciones (incompatible con Python 3 / Abaqus 2024).
    - **Incluir** este diagnóstico en `04`, `05` y `P5` para fundamentar la decisión de reimplementar el diseño limpio sobre `main`.
17. **Otras medidas de robustez sobre `src/FFMcracking.py` a añadir en `F2-T1`:**
    - Unificar `explicitPrecision` entre `-without` (`DOUBLE`) y `-with` (`SINGLE`) en `src/FFMcracking.py:415, 470`.
    - Abrir ODB de lectura con `openOdb(..., readOnly=True)` y cerrar siempre ODB/MDB dentro de bloques `try/finally` para evitar bloqueos `.lck` ante excepciones.
    - Limpiar `Path-1` y `CSYS-1` tras la extracción de tensiones en `extractStressesBetween2points`.
    - No inyectar `MaxpsDamageInitiation` + `DamageEvolution` indiscriminadamente en **todos** los materiales de `mdb.models[modelName].materials.keys()` (`src/FFMcracking.py:455–459`): filtrar por dominio/material enriquecido para soportar modelos multimaterial o con interfases.
    - Validar `tauc > 0` antes de aplicar el criterio combinado tensión–cortante (actualmente los ejemplos pasan `tauc = 0.0`, lo que causaría `ZeroDivisionError`).
    - Comprobar o solicitar explícitamente `ALLSE` en el historial cuando se active la comprobación cruzada de energía (`ENERGY_CHECK`), ya que `FFMcracking.py` hoy no la pide (sólo aparece en el ejemplo por `*Output, history, variable=PRESELECT` del `.inp`).
18. **Sustituir la estimación de malla uniforme en `06:142` por las medidas reales del `.inp`:**
    - En `OpenHoleLongDEF-fmesh-00.inp`, la malla no es uniforme ni tiene nodos sobre `y=0` salvo `(1,0)`. En la banda `|y|<0.025`, la arista horizontal mediana es **~0.021 mm** en `x∈[1, 1.5]`, **~0.025 mm** en `[1.5, 2]`, **~0.046 mm** en `[2, 3]` (zona del cruce), **~0.038 mm** en `[3, 6]` y **~0.027 mm** en `[6, 10]` (máximos ~0.068 mm).
    - **Incluir** estos datos reales en `06:142` (y en el Anexo A): confirman que `h ≈ 0.046 mm` en el cruce y que la malla cumple holgadamente `h ≤ l/5` para AT2 ($\ell = 0.6$ mm).

---

## 4. Ajustes técnicos a incluir en Fases 2, 3, 4 y Validación (`04`–`07`)

19. **Fase 2 — Carga no proporcional (`04` §6.3):**
    - **Incluir** la regla completa de selección de raíz física de $RE(t)=At^2+Bt+C=DE$: comprobación del signo de $A$ y del discriminante, selección de la menor raíz positiva admisible y tratamiento del caso $C \ge DE$ (iniciación espontánea con $t=0$ por tensiones residuales).
20. **Fase 3 — Campo de tensiones junto a la punta XFEM (`05` §4.2 y §6.2):**
    - **Incluir** el tratamiento explícito del ruido y la ausencia de singularidad $r^{-1/2}$ en los 1–2 elementos adyacentes a una punta XFEM sin enriquecimiento de punta (definir $\Delta a_{\min}$ respecto al tamaño de elemento $h$ y regla de muestreo/exclusión), ya que en la práctica puede impedir que $t_{SC}\to 0$ cuando $\Delta a\to 0$.
21. **Fase 3 — Corregir el criterio tautológico de `F3-T6` (`05:355`):**
    - Sustituir $t_c / \sqrt{G(l_c)\,t_c^2 / G_c}$ (donde $t_c$ se cancela) por **$\sqrt{G_c / G(l_c)}$**, indicando explícitamente que $G(l_c)$ debe proceder de una referencia independiente (p. ej., integral $J$ de §7.3 o `F3-T2`).
22. **Fase 3 — Ruido en la extrapolación de $G$ y acotación de PMTE-SC (`05` §6.2 pasos 4 y 5, §10):**
    - **Incluir** advertencia y validación frente a integral $J$ para $G \approx 2G_{inc}(\Delta a)-G_{inc}(2\Delta a)$, dado que amplifica el ruido de $G_{inc}$ por un factor $\sim\sqrt{5}\approx 2.24$ en los incrementos pequeños.
    - **Incluir** la definición del límite superior del intervalo de búsqueda en la regla PMTE-SC (todo el ligamento restante frente a ventana local) y cómo clasificar alcanzar el borde en tramos inestables sin parada.
    - **Aclarar** en `05` §10 la convención exacta de $\Delta a$ en la grieta central con dos puntas (avance $\delta$ por punta $\Rightarrow$ superficie nueva $2\delta$) y en la fórmula DCB ($h$ = canto de un brazo, $E$ vs. $E'$).
23. **Fase 4 — Precisión de fórmulas y vacíos del algoritmo (`06` §4.6, §4.9, §7):**
    - **Unificar** $E$ frente a $E'$ entre `01` y `06` §4.6, indicando que las fórmulas con $E$ corresponden al caso uniaxial/tensión plana y que en 2D la resistencia homogénea depende del estado multiaxial y de la separación de energía.
    - **Precisar** en `06` §4.9 la convención exacta de $\ell$ y el carácter aproximado (dependiente del tipo y orientación de elemento) de la amplificación de tenacidad $G_c(1+h/(c_w\ell))$.
    - **Completar el procedimiento de §7 (pasos 2, 3 y 5):**
      - Paso 2: definir cómo capturar la banda en propagación inestable (donde puede cruzar todo el ligamento en un único incremento: tamaño de incremento máximo o captura en el paso inmediatamente posterior a la nucleación).
      - Paso 3: añadir reglas algorítmicas explícitas en la extracción de cresta para ramas simétricas, bifurcaciones, umbral, conectividad e iniciación interior.
      - Paso 5: explicitar el tratamiento del modo mixto ($\sigma_{nt}\neq 0$) al evaluar prefijos $\Gamma(s)$ de trayectorias curvas y la verificación de no decrecimiento de $t_{SC}(s)$ antes de aplicar `'crossing'`.
24. **Validación — Grid Convergence Index de Roache (`07` §7.2):**
    - **Incluir** el cálculo del **GCI** de Roache (1994) con factor de seguridad $F_s = 1.25$ (para tres mallas) y la fórmula generalizada para razones de refinamiento $r_{21}\neq r_{32}$ en mallas no estructuradas.

---

## 5. Contenidos académicos de TFM a incluir en `planning/`

25. **Encuadre académico formal en `00-contexto-y-alcance.md`:**
    - **Incluir** una sección específica de planteamiento del TFM con:
      - Problema de investigación y preguntas de investigación concretas.
      - Hipótesis contrastables asociadas a cada fase (p. ej., reducción de evaluaciones FE con determinismo y cota de error mediante `'crossing'`; validez del acoplamiento secuencial *phase field* + Criterio Acoplado para predecir forma y carga).
      - Objetivo general y objetivos específicos en formato académico.
      - Declaración explícita de **aportaciones originales** frente a García y Mantič (2025) y el estado del arte (distinguiendo ingeniería de software, validación numérica/experimental y contribución metodológica).
26. **Desarrollar el hito `H10 · Memoria` en `08-cronograma-hitos-y-riesgos.md` (o en un documento `11-memoria-y-defensa.md`):**
    - Sustituir la línea vacía actual por:
      - **Estructura tentativa de capítulos** (Introducción y objetivos, Estado del arte, Marco teórico y numérico, Arquitectura e implementación en FFMcracking, Validación y resultados por fase, Conclusiones y líneas futuras, y anexos).
      - **Mapeo entregable → capítulo / tabla / figura**, fijando desde el inicio convenciones homogéneas de estilo, unidades y nomenclatura para las gráficas.
      - **Plan de defensa:** guion de la presentación y lista de preguntas críticas previsibles del tribunal (XFEM sin enriquecimiento de punta, hipótesis cuasiestática en tramos inestables, sensibilidad a $\ell$ en *phase field*, cota superior en optimización sobre familias propuestas).
27. **Incluir tarea explícita de cotejo de fuentes primarias (Estado del Arte y validación):**
    - Añadir una tarea formal (antes de citar o validar en `N5`) que verifique en los artículos originales los valores numéricos y fórmulas procedentes de los dosieres (`Tada 2000`, `Bowie 1956`, `Leite 2021`, `Yosibash 2006`, `Ambikakumari 2023`, `Cavuoto 2022`, etc.), dejando trazabilidad de qué fuentes se han leído completas.
28. **Incluir un plan de paquete de reproducibilidad para el tribunal (`07` y `08`):**
    - Definir el entregable reproducible final del TFM: versión congelada del código citada en la memoria, archivos `.inp`, trazas `ffm-trace.json`, especificación del entorno (versión de Abaqus, Python y `numpy`) y scripts para regenerar automáticamente todas las tablas y figuras de la memoria.

---

## 6. Hallazgos adicionales a incluir (segunda revisión)

### 6.1 Arquitectura de extremo a extremo e interfaces (`02`, `03`, `04`, `05`, `06`)

29. **Falta el arranque limpio (*bootstrap*) de `-without.odb` para `stress_factor` (`02` §3, `03` F1-T4 y §7.2):**
    - En una carpeta `compFiles/` limpia, `-without.odb` hoy sólo se genera dentro de `Compute_crit_factor_FFM` (que además lanza un análisis con grieta), pero `'crossing'` y el recorte previo del intervalo necesitan el perfil de tensiones $t_{SC}(l)$ **antes** de la primera evaluación con grieta.
    - **Incluir** en `02` y `03` una función pública separada en `FFMcracking.py` (p. ej., `ensure_uncracked_job(OriginalModel)`) que ejecute o valide `-without.odb` antes de extraer el perfil de `F1-T4` y entrar en `minimize_cc`.
30. **Garantizar coherencia entre `stress_factor(l)` (`F1-T4`) y el `t_SC` de `Compute_crit_factor_FFM` (`03` F1-T4 y §7.2):**
    - `F1-T4` calcula $t_{SC}(l)$ mediante mínimo acumulado sobre un perfil único (monótono), pero `objective(l)` sigue llamando a `Compute_crit_factor_FFM`, que re-muestrea 100 puntos en cada longitud y devuelve `[t_CC, t_SC_viejo, t_EC]`. Ambos $t_{SC}$ pueden discrepar ligeramente y provocar incoherencias entre las cotas de `'crossing'`, el `t_CC` devuelto y `CrackResults.save_if_best`.
    - **Incluir** una fuente única de verdad en `03` (permitir que `Compute_crit_factor_FFM` reciba o reutilice el perfil de tensiones precalculado —evitando además reabrir `-without.odb` en cada llamada— o recomponer `t_CC` de forma coherente y documentada).
31. **Propagar `FFMConfig` hasta `Compute_crit_factor_FFM` (`02` §1, §2 y §6):**
    - `FFMConfig` contiene opciones que afectan directamente al núcleo (`PATH_POINTS`, `STRESS_CRITERION`, `ENERGY_CHECK`, `CRACKS_PER_MODEL`), pero el diagrama de `02` no conecta `modConfig` con `FFMcracking.py`, los ejemplos no pasan `config` a `Compute_crit_factor_FFM` y el mapa de impacto (`02` §6) no contempla cambiar su firma.
    - **Incluir** `config=None` en `Compute_crit_factor_FFM` (o en `FFM_InputModel`), la flecha correspondiente en el diagrama de `02` y su entrada en el mapa de impacto (`02` §6).
32. **Ampliar el contrato de `modVisualization.py` (`CrackResults`) para Fases 2, 3 y 4 (`02` §1 y §4, `04`, `05` §8, `06`):**
    - `02` §4 afirma que «la visualización no cambia», pero `src/modVisualization.py` tiene fijos la componente global **`S22`** (`:92`), la escala deformada **`150.0`** (`:98`), el nombre `<stem>-EC-with.odb` (`:21`) y una gráfica XY exclusivamente 1D `(length, factor)` (`:115–133`).
    - Eso no cubre grietas inclinadas/curvas ni búsqueda multiparámetro de Fase 2, ni la historia carga–longitud y trayectoria de Fases 3 y 4. **Incluir** explícitamente en `02`, `04`, `05` y `06` las ampliaciones necesarias de `modVisualization.py` (componente/transformación y escala configurables, gráficas multiparámetro, curva carga–longitud y trayectoria).
33. **Evitar colisiones de jobs (`remove_files(outRoute, 'with.')`), fugas de `os.chdir` y re-importaciones repetidas del `.inp` (`src/FFMcracking.py:376, 398, 440, 466`, `02`, `05` §8):**
    - `remove_files(outRoute, 'with.')` borra todo archivo que contenga `'with.'` antes de cada cálculo candidato: en **Fase 3** (donde el estado de referencia ya tiene grieta consolidada) o en **paralelización** de Fase 1 puede eliminar o sobrescribir el ODB de referencia u otros análisis concurrentes.
    - Además, `Compute_crit_factor_FFM` llama a `os.chdir(outRoute)` sin restaurar el directorio original del llamante, y re-importa el `.inp` completo en cada evaluación.
    - **Incluir** en `02` y `05` (`F3-T1`): espacios de nombres separados para job de referencia consolidado vs. candidato, borrado por prefijo exacto de job, restauración del directorio de trabajo con `try/finally`, y valorar cachear el modelo base para evitar re-leer el `.inp` en cada candidata.
34. **Completar contratos de configuración y caché (`02:102–104, 327`, `05:247, 294`, `06` §8.5):**
    - **Clave de caché:** unificar la discrepancia entre *12 cifras significativas* (`02:327`, p. ej. `'%.12g'`) y `round(float(l), 12)` (*12 decimales fijos*, `prototipo_crossing.py:43`); usar cifras significativas para soportar tanto $l_c$ muy pequeñas (entallas de Fase 2) como vectores mixtos `(s, θ, l)`.
    - **`MAX_EVALUATIONS` y `bounds`:** aclarar cómo se relaciona `MAX_EVALUATIONS` con `BAYESIAN_INITIAL_POINTS + BAYESIAN_ITERATIONS` cuando `OPTIMIZER='bayesian'`, y fijar la convención de `bounds` en 1D `(lo, hi)` frente a nD `[(lo1, hi1), ...]`.
    - **Opciones faltantes de Fases 3 y 4:** añadir `GROWTH_MAX_LOAD` y el contrato geométrico de parada en contorno/ligamento (citados en `05:247` pero ausentes de las banderas de `02`/`05:294`), y definir cómo se configuran los parámetros de `modPhaseField.py` ($\ell$, umbral de cresta, tolerancia de simplificación RDP y ruta del campo externo).

### 6.2 Detalles técnicos de Abaqus, subrutinas de *phase field* y geometría (`04`, `05`, `06`, `R4`, `R9`)

35. **Limitación de `PSILSM` al reconstruir el frente propagado en Abaqus (`05:270`, `F1-T1` vs. `R4:66, 319`):**
    - `05:270` plantea reconstruir la longitud de grieta en cada incremento con `PHILSM`, `PSILSM` y `STATUSXFEM`, pero Abaqus documenta `PSILSM` como distancia al **frente inicial**, no al frente propagado actual (y un `STATUSXFEM` intermedio no garantiza un porcentaje exacto de corte).
    - **Incluir** en `05` §7.1 (y `F1-T1`) la comprobación empírica de qué variables evolucionan al propagar y la regla de informar un **intervalo de longitud** cuando la punta quede dentro de un elemento parcialmente agrietado.
36. **Incorporar en `06` las advertencias concretas de `R9` sobre Navidtehrani y la analogía térmica (`06:330–340` vs. `R9:50, 55–68, 96, 278`):**
    - Precisar en `06` §8.2 y `F4-T3` los tres problemas concretos detectados en `R9` (en lugar de una advertencia genérica):
      1. `UMATs.f` trata las tres componentes como normales y **no es válida tal cual para `CPS4T`** (donde la tercera es cortante).
      2. La rama anisótropa de `UMATg.f` parece omitir la componente cortante `12` en tensión plana (`NTENS=3`) al copiar `1:NTENS`; requiere revisión y corrección previa.
      3. La rama PF-CZM de `UMATg.f` eleva al cuadrado la tensión principal máxima sin parte positiva explícita (posible fuerza motriz espuria bajo compresión triaxial).
    - Aclarar además que la PDE del campo de fase contiene un término de reacción ($G_c/\ell + 2H$), por lo que no equivale a una simple conducción térmica estacionaria con fuente fija.
37. **Robustez geométrica en `src/FFMcracking.py` (`extractStressesBetween2points:163`, `generate_crack:230`):**
    - **Incluir** protección ante segmentos de longitud nula (`point1 == point2`, que hoy divide por cero al normalizar el vector tangente) y dimensionamiento de `ConstrainedSketch(sheetSize=...)` a partir del *bounding box* de todos los segmentos (evitando `sheetSize=1.0` fijo o valores extremos en polilíneas y micro-entallas de Fase 2).

---

<a id="pasada-gpt-6-astra"></a>

## 7. Tercera pasada — GPT-6 Astra

**Nota de revisión (GPT-6.2 Astra, 7 de diciembre de 2026).** Revisión documental del plan actualizado, el código y las salidas ya archivadas. No se han ejecutado ejemplos, pruebas ni análisis nuevos. La estructura en cuatro fases es coherente; los puntos siguientes corrigen sobre todo **qué conclusión permite sacar cada comprobación**, no la hoja de ruta.

**Balance de lo anterior.** El [Anexo B, §B.6](anexos/B-comprobaciones-7-diciembre.md) documenta la incorporación **al plan** de los puntos 1–28: 22 con ajustes menores o sin cambios y seis con cambios de fondo. Prevalece lo comprobado allí: por ejemplo, en el punto 13 la integral vale **9.9495**, no 9.945; en el 14 el `NFORC` observado **ya es doble**, y el fallo es leerlo con `.data`. Los puntos 29–37 están identificados en §6 de esta lista, pero no tienen un registro de cierre equivalente en B.6. No darlos por aplicados ni repetirlos como hallazgos nuevos: al incorporarlos, anotar para cada uno la decisión y el apartado de destino.

### 7.1 Qué se puede afirmar sobre el optimizador

38. **No usar el cruce como si fuese el mínimo global medido** (`00` §10.3, HI1; `07` §3; `09` §2). El borrador distingue la cota a la derecha del intervalo del terreno explorado a la izquierda; la hipótesis, en cambio, juzga el «error real» frente al cruce de F1-T1. Basta que $t_{SC}(l)=l$, que las ramas se crucen en $(2,2)$ y que $t_{EC}(1.5)=1.6$: la candidata de 1.5 da **1.6**, mejor que el cruce. **Incluir** en F1-T1/F1-T10 tres resultados separados: cruce, menor $t_{CC}$ observado en *todo* el barrido y tramo cubierto por la cota. El mínimo del barrido también es sólo una cota superior del mínimo continuo. Si la izquierda no está certificada, informar «mejor observado», no «error global garantizado».

39. **Separar el ahorro del algoritmo del ahorro de la caché** (`00` §10.3, HI1; `07` §6; `AGENTS.md` §12). El umbral de 15 es correcto para la bayesiana histórica sin caché, pero la ejecución de referencia hizo **15 peticiones en 11 longitudes distintas**. Un `'crossing'` que necesitase 12 análisis mejoraría el 15 histórico sin superar necesariamente a `'bayesian'` bajo las mismas condiciones. **Incluir** la comparación histórica y, por separado, la comparación de estrategias a igual precisión, intervalo y política de caché. Registrar por ejecución peticiones, aciertos de caché, análisis con grieta realmente lanzados (incluidos fallos y respaldo) y si se alcanzó la tolerancia; para la bayesiana, fijar de antemano las semillas e informar la dispersión.

### 7.2 Física y extracción de resultados en Abaqus

40. **El factor no es invariante al espesor bajo cualquier tipo de carga** (`07` §7.1, filas «Espesor» y «Cargas aplicadas»; F2-T1). En elasticidad plana, al pasar de $B$ a $2B$ con el mismo desplazamiento impuesto o la misma presión, $RE$ y $DE$ se duplican y $t_c$ no cambia. Con una **fuerza total de referencia fija** y apoyos homogéneos, en cambio, la tensión de referencia y $RE$ se reducen a la mitad, $DE$ se duplica y **$t_c$ se duplica**. **Incluir los dos controles** y declarar si la entrada es fuerza total o carga por unidad de espesor, también cuando se normalicen resultados para comparar FFM y *phase field*.

41. **Condicionar la referencia de energía `ALLSE` al balance numérico** (`07` §3 y §7.1; [dosier R4, §2](anexos/investigacion/R4-abaqus-capacidades.md); Anexo B, resultados 1d y §B.8). El ejemplo usa elementos de integración reducida `CPS4R`. La diferencia archivada de `ALLSE` en $L=3.5$ es **0.130498**; no mide por sí sola el trabajo de Betti ni descarta energía artificial de control de los modos de deformación (*hourglass*). **Incluir** ambos valores por separado y comprobar el **cambio entre estados** de `ALLAE` frente a la pequeña energía liberada, además de estabilización o disipación si están activas. Un porcentaje pequeño respecto a la energía total no basta. Si esas contribuciones no son despreciables o no están disponibles, etiquetar la comparación como condicionada, no como fallo de Betti ni como validación exacta.

42. **Atar las tensiones y la energía al mismo paso y frame** (F1-T4, F2-T1, `07` §7.1). En `src/FFMcracking.py`, Betti lee `steps[nameStep].frames[-1]`, pero `extractStressesBetween2points` y el `evaluate_DE` actual usan `XYDataFromPath` sin fijar paso ni frame. Además, la petición `EC0` no incluye `S`; el ejemplo la obtiene mediante `PRESELECT`. Un modelo de un solo paso no discrimina estos fallos. **Incluir** selección explícita del estado en cada ODB (hay precedente en `CrackResults._show_crack`), solicitud o comprobación de `S` y error identificable si falta. Caso de aceptación: dos pasos lineales con distinta amplitud, seleccionando el primero aunque el visor muestre el segundo; el factor debe corresponder al primero e independizarse del visor.

43. **No confundir un indicador XFEM con una longitud mecánica medida** (F1-T1, `05` §7.1; Anexo B, resultado 3e). La salida del modelo mínimo muestra `STATUSXFEM=1` en el elemento que contiene **una sola posición de punta ensayada**, $x=3.2$; no compara dos longitudes dentro de ese elemento ni demuestra que su energía sea idéntica. Además, en [`resultado23.txt`, §3c](anexos/comprobaciones_abaqus/resultado23.txt), `PSILSM` pasa de `0.800` en $x=4$ a un valor sin dato de aproximadamente $-3.4\cdot10^{38}$ en $x=5$: **es finito** y una interpolación sin máscara inventa otro cruce por cero. El [ODB archivado del ejemplo](anexos/comprobaciones_abaqus/resultado1.txt) ni siquiera incluye `PSILSM` ni `STATUSXFEM`. **Incluir** una máscara de datos válidos antes de interpolar, declarar qué campos se solicitaron y mantener el redondeo energético como hipótesis hasta comparar $RE$ y apertura para varias puntas dentro de un elemento y a ambos lados de su borde. Esto complementa el punto 35, que trata del frente inicial frente al propagado.

44. **Delimitar el trabajo admisible en un punto de referencia** (`02b` §§5.4 y 5.6; `07` §7.1). Identificar correctamente el nodo de ensamblaje no basta: `evaluate_RE` sólo suma $U_x F_x+U_y F_y$. Si el modelo 2D se acciona por un momento en un punto de referencia acoplado, falta el trabajo conjugado de la rotación. Con un mismo momento $M$ en los dos estados, su contribución es $M(\theta_2-\theta_1)/2$, que puede ser no nula aunque las traslaciones del punto sean cero. **Incluir** una frontera explícita de soporte: o recoger momentos y rotaciones sin duplicar el trabajo de los nodos acoplados, o detectar y rechazar ese caso. Una prueba sólo con fuerzas sobre nodos de sólido no basta para anunciar compatibilidad con momentos.

### 7.3 Verificación numérica y conclusiones de la memoria

45. **No publicar un GCI para una secuencia monótona cuyas diferencias crecen** (`07` §7.2; precisión adicional al punto 24). Con $r=2$ y valores fina/media/gruesa de **11, 9 y 8**, los cambios al refinar pasan de 1 a 2. La fórmula de razón constante da $p=-1$; la que lleva valor absoluto, con $q=0$, devuelve $+1$. Aplicarla sin otra guarda produciría una aparente banda de incertidumbre precisamente donde los datos no sustentan convergencia asintótica. **Incluir** este contraejemplo en el protocolo: con razón constante exigir diferencias decrecientes y orden positivo; con razones distintas comprobar que un orden positivo explica las diferencias observadas. Si no, mostrar la secuencia y no atribuirle un GCI fiable.

46. **Separar verificación numérica de validación física independiente** (`07` §§2 y 8; `11` §§2 y 5, M-T1). N5 agrupa el cruce medido con el propio solver, soluciones analíticas, otros cálculos y ensayos. Sirven para preguntas distintas: reproducir el cruce verifica la búsqueda sobre ese modelo, pero no demuestra que la carga predicha sea la de una probeta real. **Incluir** en cada tabla de la memoria el tipo de referencia, el observable comparable (por ejemplo, carga de iniciación frente a carga máxima) y si esos datos se usaron para ajustar parámetros o para contrastar la predicción. Para ensayos, registrar la dispersión disponible; si faltan datos independientes o el observable no coincide, declararlo y no presentar la comparación como validación experimental.

47. **Distinguir «rechazada» de «no contrastada» en H10** (`00` §§10.3–10.4; `08` §3; `11` §§2 y 5). `00` dice que el nivel Mínimo cumple el objetivo de cada fase, pero **H6** no incluye las comparaciones de OE4 con Abaqus y con mínima energía (son de **H7**); **H8** tampoco incluye la trayectoria curva y la sensibilidad de OE5/HI6 (son de **H9**). No realizar F4-T6/T7 no refuta HI6, y mostrar la dirección inicial no demuestra la trayectoria completa. **Incluir** una matriz breve objetivo/hipótesis → hito → evidencia → conclusión permitida, con la opción «no contrastada» o «parcialmente cubierto». Para Q5 informar por separado el cambio de **forma** y el de **carga**: una carga estable no demuestra que la trayectoria lo sea.


