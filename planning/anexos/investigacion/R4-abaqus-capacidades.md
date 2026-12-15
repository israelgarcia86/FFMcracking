> **Dosier de investigación R4 — Capacidades y limitaciones de Abaqus: XFEM, energías, propagación, Python embebido y phase field.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe: capacidades de Abaqus para FFMcracking

**Alcance.** Se ha consultado principalmente la documentación pública de Abaqus **2025**. Las diferencias cuya aplicación exacta a Abaqus 2024 no se ha podido confirmar se señalan expresamente. No se ha ejecutado Abaqus ni pruebas, ni se ha modificado el repositorio. El informe no se ha guardado en la ruta solicitada: se entrega íntegro a continuación.

El código del proyecto se contrastó con el commit [`610f1cace7647a35baa22a367957d0f1aff88082`](https://github.com/israelgarcia86/FFMcracking/tree/610f1cace7647a35baa22a367957d0f1aff88082). Su ruta local es `src/FFMcracking.py`.

## Resumen ejecutivo: diez conclusiones

1. **El XFEM estacionario con enriquecimiento asintótico no está documentado para elementos 2D en Abaqus 2025.** Sí admite sólidos 3D seleccionados. Las integrales de contorno XFEM documentadas tampoco admiten elementos 2D; para obtener \(J\) o \(K\) en 2D conviene usar una grieta convencional con malla conforme. [D1–D3]

2. **FFMcracking usa la formulación XFEM propagante**, aunque el daño se inhiba mediante umbrales enormes: `allowCrackGrowth` no se especifica y su valor predeterminado es `ON`. Impedir el avance no convierte la formulación de nodos fantasma en una grieta estacionaria asintótica. [D4; `israelgarcia86/FFMcracking:src/FFMcracking.py:269-283`](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L269-L283)

3. **La longitud efectiva de una punta inicial situada dentro de un elemento sigue siendo una incógnita crítica.** La documentación establece que una grieta propagante avanza atravesando elementos completos, pero no permite concluir, para todos los casos, si Abaqus prolonga o recorta una geometría *inicial* subelemental. No debe suponerse una función escalonada sin medirla. [D1, D2]

4. **Existe un problema de generalización multiinstancia en el código consultado:** se acumulan elementos en `elements1`, pero `crackDomain` se construye con `e1`, correspondiente a la última instancia recorrida. [Código: `israelgarcia86/FFMcracking:src/FFMcracking.py:269-283`](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L269-L283)

5. **La diferencia de energía potencial puede comprobar Betti, pero su signo y expresión dependen del control de carga.** `ETOTAL` es un balance energético, no la energía potencial; `ALLWK` es trabajo acumulado, no necesariamente el potencial de la fuerza final. [D16]

6. **Antes de adoptar optimización por gradiente debe caracterizarse la regularidad numérica de la función objetivo.** Hay que comparar longitud nominal y representada, variación subelemental, refinamiento de malla, precisión de salida y energía de control de *hourglass*. Esto es una recomendación metodológica, no una discontinuidad ya demostrada.

7. Para crecimiento posterior en un sólido frágil lineal, **XFEM-LEFM/VCCT es un candidato natural**; los segmentos cohesivos permiten introducir resistencia y zona de proceso. Ninguno reproduce automáticamente el criterio acoplado FFM: la grieta predicha debe transferirse y las leyes de propagación calibrarse por separado. [D7, D8, P0]

8. `PHILSM`, `PSILSM` y `STATUSXFEM` aportan información distinta. La documentación llama a `PSILSM` distancia al **frente inicial**; no debe tratarse sin comprobación como coordenada exacta del frente propagado. [D1, D30]

9. Abaqus 2024 GA cambió de Python 2.7.15 a **3.10.5**. El proyecto tiene una incompatibilidad documentada por `import *` dentro de funciones o clases. Las versiones de NumPy y SciPy deben comprobarse en cada instalación. [D23; issue #12]

10. Para *phase field*, la opción inicial más accesible parece la implementación **UMAT mediante analogía térmica** de Navidtehrani y colaboradores, con código público y modelos AT1, AT2 y PF-CZM. Sus autores advierten que Abaqus anterior a 2020 requiere una alternativa con `HETVAL`. La disponibilidad de compilador y licencia debe confirmarse antes de comprometer esta línea. [P9, P10]

---

# 1. XFEM en Abaqus/Standard

## 1.1. Formulaciones y elementos

En Abaqus/Standard hay dos opciones de enriquecimiento mutuamente excluyentes en un mismo modelo:

- **Grieta estacionaria:** salto de desplazamiento tipo Heaviside en las caras y funciones asintóticas elásticas alrededor del frente. Las funciones singulares implementadas corresponden a elasticidad isótropa.
- **Grieta propagante:** nodos fantasma y salto de desplazamiento, sin funciones asintóticas de punta; el avance se combina con segmentos cohesivos o con LEFM/VCCT. La formulación considera el avance a través de un elemento completo cada vez. [D1, D2, D34]

Según la lista de elementos de Abaqus 2025, la grieta propagante admite cuadriláteros bilineales de tensión/deformación plana, elementos axisimétricos bilineales y determinados sólidos 3D, incluidos tetraedros de segundo orden. El benchmark oficial incluye **CPS4R**, **CPE4R** y **C3D10**. La opción estacionaria se limita a ladrillos y tetraedros 3D de primer orden y tetraedros 3D de segundo orden: **no se enumeran elementos 2D**. [D1, D14]

Hay que distinguir el *solver* de la interfaz: la guía general del solver menciona elementos axisimétricos propagantes, mientras que la descripción de CAE habla de modelos planos 2D y sólidos 3D. La construcción axisimétrica y su soporte concreto en CAE 2024 necesitan confirmación local. [D1, D27]

Una cara geométrica fina utilizada para localizar una grieta en un sólido 3D no equivale a usar elementos estructurales de lámina: la guía de CAE excluye modelos estructurales 3D de tipo *shell* de XFEM. [D27]

**Versiones.** Las notas de Abaqus 6.9 EF describían la incorporación en CAE de solicitudes de contorno para grietas XFEM estacionarias; también indican que versiones anteriores de CAE asumían un radio de enriquecimiento de \(3h\). Abaqus 2025 documenta \(6h\). No se ha identificado cuándo cambió el valor ni se han comprobado individualmente las restricciones de 6.14, 2017 y 2020–2024. [D1, D35]

## 1.2. Punta inicial y longitud efectiva

El manual de teoría dice que una grieta **en movimiento** atraviesa un elemento completo por avance para evitar representar su singularidad de punta. Esto **no responde inequívocamente** qué ocurre cuando la geometría inicial suministrada termina dentro de un elemento: extensión al borde, recorte o tratamiento interno dependiente de los campos de nivel. [D2]

En consecuencia, las afirmaciones siguientes son **[NO VERIFICADAS]**:

- que toda longitud inicial quede redondeada al borde del elemento;
- que la longitud inicial sea exactamente la longitud nominal del wire;
- que la función de energía sea necesariamente escalonada con paso \(h\).

Las salidas relevantes son: [D1, D30]

| Variable | Posición | Significado documentado |
|---|---|---|
| `PHILSM` | Nodal | Distancia con signo que describe la superficie de grieta. |
| `PSILSM` | Nodal | Distancia con signo que describe el **frente inicial**. |
| `STATUSXFEM` | Elemento completo | 0: sin grieta; 1: completamente agrietado; valor intermedio: parcialmente agrietado. |
| `CSDMG`, `CRKDISP`, `CRKSTRESS` | Superficie | Daño, apertura/deslizamiento y tracciones residuales; disponibilidad restringida a grietas propagantes con elementos sólidos de primer orden. |

La geometría teórica del frente se relaciona con la intersección \(\phi=0\), \(\psi=0\), pero `PHILSM=0` por sí sola puede incluir la prolongación de la superficie y **no determina qué parte está físicamente fracturada**. Tampoco se ha verificado que `STATUSXFEM=0.4` signifique que el 40 % de la longitud del corte esté agrietado. [D1, D2]

**Procedimiento propuesto para trabajos posteriores, no ejecutado aquí:**

1. Pedir ambos campos de nivel, `STATUSXFEM` y, cuando proceda, las variables de caras en cada incremento.
2. Leer coordenadas, conectividad y valores por instancia; interpolar las isolíneas por elemento y unir segmentos sin duplicar intersecciones.
3. Identificar con el estado de los elementos qué segmentos pertenecen a la grieta física. Para el frente propagado, comprobar empíricamente qué campos cambian entre frames.
4. Si el ODB no permite localizar inequívocamente la punta dentro de un elemento parcialmente agrietado, **informar un intervalo de posición**, no una longitud exacta ficticia.
5. Barrer la punta nominal dentro de un elemento, cruzar su borde y repetir con varias mallas. Contrastar energía y apertura frente a una grieta *seam* conforme.

Este estudio debe preceder a una elección definitiva del optimizador.

## 1.3. Integrales de contorno \(J\), \(K\) y tensión T

La ruta documentada para integrales XFEM es la de una grieta superficial **estacionaria**, con frente determinado por los campos de nivel y enriquecimiento de punta. En Abaqus 2025, las integrales XFEM requieren material elástico isótropo y los elementos 3D indicados: ladrillos de primer orden y tetraedros de primer o segundo orden. La solicitud directa durante crecimiento con nodos fantasma queda **[NO VERIFICADA]**; no conviene basar el plan en ella sin validación específica. [D1, D3]

Las integrales convencionales con malla conforme sí admiten cuadriláteros 2D, ladrillos 3D y tetraedros 3D de segundo orden. Para el caso 2D actual, una malla focalizada con *seam* es, por tanto, una referencia más directa que intentar solicitar `CONTOUR INTEGRAL, XFEM` sobre CPS4R. [D3]

En XFEM el radio de enriquecimiento predeterminado de Abaqus 2025 es \(6h\); el radio para construir anillos en ciertos tetraedros es otro parámetro, con valor predeterminado \(2h\). El dominio enriquecido debe contener los elementos comprendidos por el radio elegido. Solicitar varios contornos y comprobar una meseta; en problemas elásticos, la guía indica que los dos primeros suelen ser inexactos. [D1, D3]

Ejemplo **esquemático** para un modelo 3D estacionario ya definido: [D6]

```python
from abaqus import mdb
from abaqusConstants import J_INTEGRAL

modelo = mdb.models['Modelo']
modelo.HistoryOutputRequest(
    name='J_hist', createStepName='Carga',
    contourIntegral='Grieta', numberOfContours=5,
    contourType=J_INTEGRAL)
```

También se documentan `K_FACTORS` y `T_STRESS`; para factores \(K\), `kFactorDirection` admite `MTS`, `MERR` y `K110`. El keyword admite `XFEM=LINE` —predeterminado— y `XFEM=DOMAIN`. Los resultados son salidas: solicitarlos **no hace crecer** la grieta. Pueden consultarse en las regiones de historia del ODB o en el `.dat`; deben inspeccionarse las claves generadas en lugar de suponer sus nombres. [D3, D6, D33]

**Precisión observada en ejemplos, no garantía general.** En el benchmark oficial de entalla, el \(K_I\) normalizado de referencia es 2,826; los resultados XFEM 3D con C3D8 para los contornos 2–5 son 2,8537–3,0027, aproximadamente un 1–6,3 % por encima. Aunque el título del benchmark menciona un caso bidimensional, sus casos **XFEM** son 3D. En la placa con taladro, la comparación de propagación es mejor del 10 % salvo grietas cortas, para las que se señala la ausencia de singularidad de punta. [D13, D15]

Barkaoui y colaboradores comparan además \(K_I\) obtenido con XFEM de Abaqus con soluciones analíticas para una tubería fisurada y comunican buen acuerdo; esto valida ese problema concreto, no un error universal. [P1]

## 1.4. API, geometrías y múltiples grietas

La API documentada es `assembly.engineeringFeatures.XFEMCrack(name, crackDomain, ...)`. Entre sus argumentos están `crackLocation`, `allowCrackGrowth`, `singularityCalcRadius`, `autoDetectValue` e `interactionProperty`. **`enrichmentRadius` no aparece como argumento de este constructor**: el radio se llama `singularityCalcRadius` en scripting y `ENRICHMENT RADIUS` en el keyword. [D4, D34]

`XFEMCrackGrowth` controla la activación del crecimiento por paso mediante `allowGrowth`. Ponerlo a `OFF` detiene el crecimiento en ese paso, pero no cambia la formulación seleccionada por `allowCrackGrowth` al crear la grieta. [D4, D5]

CAE permite localizar la grieta mediante aristas geométricas o un *wire* sin mallar en 2D, y mediante caras geométricas o una instancia plana sin mallar en 3D. Esto da una vía para explorar polilíneas, grietas interiores con dos extremos y grietas que alcancen un contorno; la aceptación de cada geometría compleja y el tratamiento de sus extremos en Abaqus 2024 requieren comprobación. La superficie geométrica debe quedar dentro del dominio enriquecido. [D27]

Para múltiples grietas:

- Un elemento enriquecido no puede ser atravesado por más de una grieta.
- En una misma característica enriquecida, grietas en elementos adyacentes que comparten un nodo pueden producir conflicto de funciones de nivel.
- La implementación predeterminada no admite ramificación ni interacción general entre grietas; la guía indica que XFEM no modela coalescencia durante la simulación.
- Hay opciones no predeterminadas para permitir **varias nucleaciones separadas** en una característica, pero ello no elimina la restricción de coalescencia.
- El giro no puede superar 90° por incremento; en los criterios citados el límite predeterminado configurable es 85°. [D1, D7, D9]

Al calcular integrales de contorno XFEM, cada característica enriquecida utilizada debe contener una sola grieta. Para FFMcracking, además, debe corregirse el uso de la última instancia antes de generalizar dominios: [`israelgarcia86/FFMcracking:src/FFMcracking.py:269-283`](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L269-L283).

## 1.5. Contacto y fuentes de error

Para cierre bajo compresión puede asociarse una propiedad de contacto mediante `interactionProperty` o `*ENRICHMENT, INTERACTION=...`, con interacción de superficies y comportamiento normal. La formulación de pequeño deslizamiento cubre grietas estacionarias y propagantes. El contacto general con deslizamiento finito requiere una superficie XFEM y, según la guía 2025, se aplica a análisis de propagación; los *contact pairs* no admiten superficies XFEM. En segmentos cohesivos, la cohesión y la fricción interactúan de forma dependiente del daño. [D12]

Un umbral enorme de daño no demuestra por sí solo que la grieta inicial sea equivalente a caras libres de tracción. Conviene inspeccionar apertura, tracciones y daño de las caras, así como la formulación efectivamente generada. [D7, D12]

Errores relevantes para el TFM: ausencia de singularidad en nodos fantasma, grietas cortas respecto a \(h\), orientación y distorsión de elementos, extrapolación de tensiones a la trayectoria, energía artificial de CPS4R, contacto/cierre no previsto y cancelación al restar energías próximas. La comparación debe mantener geometría, espesor, cargas, condiciones de contorno y tolerancias equivalentes. [D1–D3, D13, D16]

**Optimización.** Una vez medidos los efectos anteriores, pueden compararse diferencias finitas con búsqueda sin derivadas y estrategias de exploración por intervalos. Un método tipo Brent sólo tiene las garantías correspondientes a un intervalo apropiado; una derivada numérica casi nula no debe interpretarse como óptimo físico hasta descartar resolución o ruido de malla.

---

# 2. Energías globales y comprobación de Betti

| Historia | Significado en Abaqus/Standard |
|---|---|
| `ALLSE` | Energía de deformación recuperable. |
| `ALLIE` | Energía interna total; incluye `ALLSE` y otras contribuciones, entre ellas disipación y energía artificial. |
| `ALLWK` | Trabajo externo acumulado. |
| `ETOTAL` | Balance total de energía; no es la energía potencial mecánica. |
| `ALLKL` | Pérdida de energía cinética por impacto; **no** es la energía cinética total. |
| `ALLKE` | Energía cinética. |
| `ALLAE`, `ALLVD`, `ALLSD`, `ALLDMD` | Vigilar energía artificial y disipaciones relevantes. |

Definiciones: Abaqus 2025 Output Variables, *Whole and Partial Model Variables* [D16]. En particular, `ALLAE` incluye energía artificial asociada al control de modos singulares, como *hourglass*.

Para dos estados elásticos lineales equivalentes, con las contribuciones artificiales y disipativas despreciables, sea \(\Pi\) la energía potencial y \(U=\texttt{ALLSE}\):

- **Desplazamiento impuesto, sin cargas externas de potencial:** energía liberada \(=\ U_{\text{sin grieta}}-U_{\text{con grieta}}\).
- **Fuerza conservativa impuesta, con apoyos homogéneos:** energía liberada \(=\ U_{\text{con grieta}}-U_{\text{sin grieta}}\).
- **Carga mixta:** calcular \(\Pi=U-\mathbf P_f\!\cdot\!\mathbf u_f\), incorporando las fuerzas y tracciones conservativas pertinentes; después usar \(\Pi_{\text{sin}}-\Pi_{\text{con}}\).

Estas expresiones son deducciones de elasticidad lineal bajo las hipótesis indicadas. No debe sustituirse automáticamente \(\Pi\) por `ALLSE-ALLWK`: `ALLWK` es el trabajo **acumulado** durante la carga. Si `ALLAE`, contacto o daño son apreciables, hay que contabilizar las contribuciones correspondientes antes de comparar.

Para una extensión total \(\ell\) que atraviesa espesor \(b\), la liberación energética media es \((\Pi_0-\Pi_\ell)/(b\ell)\). Es una cantidad **finita**, relacionada con el criterio FFM; no debe confundirse sin más con el valor local de \(J\) en una punta. [P0]

La lectura de historia se hace desde `odb.steps[...].historyRegions[...].historyOutputs[...].data`, que contiene pares de tiempo de paso y valor. Es preferible enumerar primero las regiones y claves disponibles. [D19]

**Precisión.** Abaqus indica que, por defecto, los datos de coma flotante se escriben en precisión simple en el ODB. `nodalOutputPrecision=FULL` controla la salida nodal; en 2025 la opción de ejecución `output_precision=full` también permite controlar la salida de elementos de Standard. No se ha confirmado que esta opción cambie la precisión de historias globales como `ALLSE`: **[NO VERIFICADA]**. Convertir después un número a `float` de Python no recupera dígitos perdidos al escribir. La resta de dos energías grandes y próximas exige, por ello, un estudio de sensibilidad de precisión. [D17, D18]

El código actual lee `U` y `RF` mediante `dataDouble` y `NFORC` mediante `data`; al generalizar, deben conservarse identidad de instancia y posición de cada dato, y agregarse correctamente las contribuciones elementales. `TF` es la suma de reacción y cargas concentradas. [D30; `israelgarcia86/FFMcracking:src/FFMcracking.py:116-143`](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L116-L143)

---

# 3. Propagación posterior a la iniciación

## 3.1. XFEM con segmentos cohesivos

La iniciación puede basarse en `MAXPS`, `MAXPE`, `MAXS`, `MAXE`, `QUADS`, `QUADE` o una definición de usuario `UDMGINI`. La evolución por energía se define con `*DAMAGE EVOLUTION, TYPE=ENERGY`; existen leyes de modo mixto BK y potencia. La API ofrece objetos de iniciación y `DamageEvolution`. [D7, D10, D11]

Para el criterio de iniciación, la tolerancia predeterminada es 0,05: si el índice excede \(1+0,05\), Abaqus reduce el incremento para localizar el evento. Puede especificarse una tolerancia distinta para crecimiento. Las posiciones documentadas son: [D7]

- `POSITION=CENTROID`, predeterminado: campos en el centroide.
- `POSITION=CRACKTIP`: extrapolación a la punta.
- `POSITION=COMBINED`: punta para iniciación y centroide para dirección.
- `POSITION=NONLOCAL`: promediado/suavizado no local; su radio predeterminado es aproximadamente \(3h\). Esta opción y algunos parámetros asociados no están soportados directamente por CAE 2025.

`*DAMAGE STABILIZATION` introduce regularización viscosa; `*CONTROLS, ANALYSIS=DISCONTINUOUS` puede mejorar la eficiencia de convergencia. Ninguno garantiza exactitud física: comparar con estabilización decreciente y vigilar `ALLVD` y otras energías. [D7, D11, D31]

## 3.2. XFEM-LEFM y VCCT

La técnica calcula una tasa de liberación de energía mediante VCCT modificada y compara con tenacidades críticas. Requiere una grieta para actuar: puede ser preexistente o nuclearse previamente mediante un criterio de iniciación separado. Para XFEM, `*FRACTURE CRITERION` debe seguir a `*SURFACE BEHAVIOR`; admite `TYPE=VCCT`, leyes BK, potencia y Reeder, y tolerancia predeterminada 0,2. `NORMAL DIRECTION=MTS` es la dirección predeterminada documentada; también se permiten direcciones locales especificadas. [D8, D9]

`TYPE=ENHANCED VCCT` permite tenacidades distintas para inicio y propagación. La guía de análisis indica que su especificación no está soportada en CAE, aunque la referencia de la API documenta el tipo en `FractureCriterion`; debe comprobarse la vía válida en la versión instalada, sin inferir que el diálogo de CAE lo admite. [D8, D32]

La opción es atractiva para iniciar el análisis de crecimiento a partir de una grieta FFM, pero \(G_c\), mezcla modal, dirección y condición inicial deben definirse de forma compatible. El criterio de nucleación FFM —tensión y energía durante una extensión finita— no es equivalente a MAXPS ni a VCCT convencional. [P0, D8]

## 3.3. Fatiga

Abaqus documenta crecimiento XFEM por fatiga basado en ley de Paris y `*FRACTURE CRITERION, TYPE=FATIGUE`. Hay una **discrepancia de alcance a resolver**: la sección LEFM 2025 restringe el criterio al procedimiento general de crecimiento por fatiga, mientras que el benchmark de placa con taladro incluye un archivo histórico con `*DIRECT CYCLIC, FATIGUE`. El ejemplo demuestra la formulación del archivo, no que todas las combinaciones funcionen en Abaqus 2024. [D8, D13, D37]

## 3.4. Grieta convencional, interfaces y estabilidad

Una alternativa de referencia es una grieta *seam* con nodos duplicados y malla focalizada; se solicitan \(J\), \(K\), tensión T y direcciones calculadas mediante MTS, MERR o \(K_{II}=0\). Las integrales estiman dirección, pero no ejecutan por sí mismas el remallado ni el crecimiento. Puede automatizarse un ciclo **resolver → evaluar → prolongar geometría → remallar → resolver**, con control de transferencia de estado. [D3, D6]

Existen herramientas especializadas:

- [Zencrack](https://zentech.co.uk/software/zencrack/f-e-interfaces/abaqus) genera la malla fisurada, ejecuta Abaqus, lee resultados y genera la siguiente geometría.
- [FRANC3D](https://fracanalysis.com/) acopla inserción y remallado de grietas 3D con Abaqus.
- Morfeo/Crack se ha descrito como complemento de propagación por XFEM para Abaqus; no debe confundirse con un remallador *seam* convencional. [T1]
- Un ejemplo público de automatización con Abaqus y Zcracks ejecuta inserción, generación del `.inp`, resolución y posprocesado: [`damin225/short-crack-propagation-3d:source/driver.py:158-183`](https://github.com/damin225/short-crack-propagation-3d/blob/834a300d1bb43beedd97b8620676f02612008613/source/driver.py#L158-L183), [`:200-233`](https://github.com/damin225/short-crack-propagation-3d/blob/834a300d1bb43beedd97b8620676f02612008613/source/driver.py#L200-L233). Depende de Zcracks y de herramientas de un entorno Linux/HPC; no es una solución Windows directa.

Para una interfaz conocida, superficies o elementos cohesivos y `*DEBOND`/VCCT son opciones más sencillas, pero limitan la trayectoria a la interfaz definida. [D8, D9]

**Inestabilidad.** El crecimiento frágil puede producir pérdida brusca de rigidez, recortes y *snap-back*. El control por desplazamiento ayuda en algunos casos, pero no garantiza seguir toda la rama. Son alternativas a estudiar dinámica implícita, estabilización controlada y métodos de continuación adecuados. La compatibilidad concreta de Riks con la combinación XFEM elegida queda **[NO VERIFICADA]**; no se ha encontrado base suficiente para prohibirla o garantizarla de forma general. [D29]

Para construir una curva carga–longitud, almacenar `U` y `RF` junto con los campos de grieta en incrementos suficientes, reconstruir o acotar la posición del frente como se indicó en §1.2 y alinear cada resultado con el tiempo del paso. `ENRRTXFEM` proporciona componentes de liberación energética en la opción LEFM. [D1, D19]

---

# 4. Python embebido y ejecución sin interfaz

| Versión | Python | NumPy / SciPy | Evidencia |
|---|---|---|---|
| 2019 | 2.7.3, comunicado para una instalación | NumPy 1.6; SciPy no incluido en esa comparación | Fuente secundaria [T2]; no universal. |
| 2020 | 2.7.15, comunicado | NumPy 1.15; SciPy 1.2 | Fuente secundaria [T2]. |
| 2021–2022 | Familia 2.7 según el contexto | Versiones exactas **[NO VERIFICADAS]** | Comprobar instalación. |
| 2023 | 2.7 | NumPy 1.15 y SciPy 1.2 comunicados | Fuente secundaria [T2]. |
| 2024 GA | **3.10.5**, oficial | Ejemplo Learning Edition: NumPy 1.22.4 y SciPy 1.11.1 | [D23, T2]; paquetes pueden variar. |
| 2025 | Python 3 esperado | Parche y paquetes concretos **[NO VERIFICADOS]** | Comprobar instalación. |

Para código común: mover `from ... import *` al nivel de módulo, revisar `print`, división entera, `bytes`/Unicode, vistas de diccionarios y dependencias binarias. El [issue #12](https://github.com/israelgarcia86/FFMcracking/issues/12) documenta el fallo concreto de `import *`. Dassault proporciona `abaqus python -m abqPy2to3`; debe usarse posteriormente **sobre una copia**, porque modifica archivos y genera registros. [D23]

Comandos para futura inspección —no ejecutados aquí—:

```text
abaqus python -c "import sys; print(sys.version)"
abaqus python -c "import numpy; print(numpy.__version__)"
abaqus python -c "import scipy; print(scipy.__version__)"
abaqus cae noGUI=script.py -- argumento
```

`abaqus cae noGUI` carga CAE sin interfaz y no permite interacción con el usuario; `abaqus python` es apropiado para acceso independiente al ODB. La documentación de `XYDataFromPath` utiliza un *viewport* explícito o el actual. No se ha verificado que el `Viewport: 1` supuesto por el proyecto y dicha extracción funcionen en todas las configuraciones `noGUI`: deben comprobarse en la instalación objetivo, sin asumir ni éxito ni fallo. [D21, D22; `israelgarcia86/FFMcracking:src/FFMcracking.py:185-207`](https://github.com/israelgarcia86/FFMcracking/blob/610f1cace7647a35baa22a367957d0f1aff88082/src/FFMcracking.py#L185-L207)

---

# 5. Phase field en Abaqus

No se ha encontrado documentación que demuestre un módulo nativo general de fractura por *phase field* en Abaqus hasta 2025. **No encontrarlo no prueba su inexistencia**: confirmar en la instalación y licencia. Las implementaciones verificadas usan subrutinas, frecuentemente UEL o analogía térmica. [P2–P13]

Para el TFM se recomienda empezar por **Navidtehrani et al.**: UMAT, elementos acoplados desplazamiento–temperatura estándar, visualización del campo mediante la variable térmica y modelos AT1, AT2 y PF-CZM. Los autores indican que la generación de calor volumétrica desde UMAT no funcionaba correctamente antes de 2020; para 2019 o anterior proponen combinar UMAT y `HETVAL`. [P9, P10]

La longitud de regularización del *phase field* no es automáticamente la longitud de salto finito de FFM. Deben calibrarse \(G_c\), resistencia, longitud interna y resolución \(h/\ell\), y decidir si la grieta FFM se introduce como condición inicial difusa o se utiliza como referencia para una simulación independiente. Evitar contar dos veces energía de creación de grieta.

## Compilador y licencia

En Windows se necesita un compilador Fortran y el enlazador de Visual Studio compatibles con la versión instalada. Una guía de Manchester para Abaqus 2024–2025 recomienda configuraciones Intel oneAPI con `ifort`; la combinación exacta debe contrastarse con el **Program Directory** de la versión y sus actualizaciones. [D26, T3]

Como comprobación futura, `abaqus verify -user_std` verifica Standard con subrutinas; **no se ha ejecutado**. La licencia `cae_teaching` no demuestra por sí sola qué capacidad de solver o subrutinas está disponible. La página oficial de **Learning Edition** limita los modelos estructurales a **1000 nodos**; no se ha encontrado una fuente concluyente sobre permiso o prohibición de UMAT/UEL en esa edición. [D26, D28]

---

# 6. Reinicio, paralelismo y ODB

- **Restart:** solicitar `*RESTART, WRITE` antes de necesitarlo. En CAE, la frecuencia predeterminada de restart de Standard es 0. No confundir reinicio con importación de estado: la guía XFEM indica que *import analysis* no está soportado para esta capacidad. Tampoco es lo mismo importar la malla desde `.inp`. [D1, D24]
- **Paralelismo:** ejecutar jobs independientes con nombres y directorios de trabajo distintos, limitando CPU, memoria y licencias. Una fórmula institucional para licencias clásicas es `INT(5*Ncpu^0.422)`, pero **no es una regla universal** para la licencia docente de Sevilla ni permite deducir tokens de solver desde `cae_teaching`. [T4]
- **Lectura eficiente:** `bulkDataBlocks` agrupa datos por instancia, posición y tipo. La documentación de `FieldBulkData.data` advierte que lanza excepción si el dato subyacente es doble; para esos datos puede utilizarse `FieldValue.dataDouble`, comprobando `precision`. No suponer que un bloque dispone de un miembro `dataDouble` no documentado. [D20]
- **ODB propio:** la API permite crear `FieldOutput` y añadir datos con `addData`, preservando instancia, etiquetas, posición y componentes. Para el [issue #6](https://github.com/israelgarcia86/FFMcracking/issues/6), registrar los candidatos como estados o frames claramente identificados como **iteraciones del algoritmo**, no como tiempo físico. No sobrescribir los ODB originales. [D25]

---

# 7. Tablas de síntesis

## 7.1. Capacidades

| Capacidad | 2D | 3D | Requisitos y limitaciones | Fuente |
|---|---|---|---|---|
| XFEM propagante | Sí, plano; axisimétrico en solver | Sí | Elementos sólidos admitidos; una grieta por elemento | [D1, D14] |
| XFEM estacionario asintótico | No documentado | Sí | Material elástico isótropo; tipos 3D indicados | [D1, D2] |
| \(J/K/T\) con XFEM | No documentado para elementos 2D | Sí, ruta estacionaria | Material isótropo, malla y radio adecuados | [D1, D3] |
| \(J/K/T\) convencional | Sí | Sí | Malla conforme y elementos admitidos | [D3] |
| Contacto de caras XFEM | Sí, según formulación | Sí | Pequeño deslizamiento o contacto general con restricciones | [D12] |
| Phase field mediante UMAT | Según implementación | Según implementación | Elementos acoplados y compilador; no es capacidad nativa demostrada | [P9] |
| Propagación de interfaz VCCT/cohesiva | Sí | Sí | Trayectoria de interfaz predefinida | [D8, D9] |

## 7.2. Comparativa de propagación

| Técnica | Trayectoria | Ventaja | Limitación principal |
|---|---|---|---|
| XFEM cohesivo | Libre, dependiente de solución | Resistencia y zona cohesiva explícitas | Calibración y convergencia; no singularidad de punta. [D7] |
| XFEM LEFM/VCCT | Libre, dependiente de solución | Adecuado para sólido frágil con grieta inicial | Resolución ligada a malla y criterio modal. [D8] |
| *Seam* y remallado | Libre mediante reconstrucción | Referencia \(J/K\), también 2D | Automatización y transferencia de estado costosas. [D3, T1] |
| Cohesivo/VCCT de interfaz | Predefinida | Útil para adhesión y delaminación | No descubre una trayectoria arbitraria. [D8, D9] |
| Phase field | Difusa, emergente | Trayectorias complejas sin seguimiento explícito | Longitud interna, malla fina y subrutinas. [P9] |

## 7.3. Implementaciones públicas de phase field

“Código no localizado” no significa que no exista.

| Autores | Subrutina, esquema y elementos | Código / visualización |
|---|---|---|
| Msekh et al. 2015 [P2] | UEL monolítico, fractura frágil; variantes AT concretas **[NO VERIFICADAS]**. | [SourceForge](https://sourceforge.net/projects/abaqusphasefieldmodel/); pre/posprocesado UEL requiere adaptación. |
| Liu et al. 2016 [P3] | UEL monolítico y UMAT/VUMAT escalonado; 2D/3D y casos cuasiestáticos/dinámicos. | Código público específico **no localizado**. |
| Molnár y Gravouil 2017 [P4] | UEL escalonado; 2D/3D. | [Tutoriales y archivos](https://www.molnar-research.com/tutorials_PH.html); incluye tutorial independiente AT1. |
| Molnár et al. 2020 [P5] | UEL para fractura dinámica con plasticidad. | [Archivos del tutorial dinámico](https://www.molnar-research.com/tutorials/7_Dynamic/Tutorial_7_Dynamic.zip). |
| Seleš et al. 2019 [P6] | UEL+UMAT, tres capas, escalonado con control de residuo; Q4/H8 de integración completa. | [Código y plantillas](https://data.mendeley.com/datasets/p77tsyrbx2/3); mallas auxiliares para visualización. |
| Fang et al. 2019 [P7] | UEL+UMAT, dos capas, escalonado; 2D/3D elastoplástico. | [Código y ejemplos](https://data.mendeley.com/datasets/9n6rhvmjjn/2). |
| Azinpour et al. 2018 [P8] | UMAT+HETVAL, analogía térmica y actualización escalonada; daño gradiente y phase field. | [Artículo y apéndice](https://doi.org/10.1186/s40323-018-0106-7); el apéndice contiene rutinas abreviadas de daño gradiente; paquete completo de phase field **no localizado**. |
| Navidtehrani et al. 2021 [P9, P10] | UMAT; AT1, AT2 y PF-CZM; monolítico o escalonado; 2D/3D. Para <2020, alternativa UMAT+HETVAL. | [Código UMAT](https://www.empaneda.com/wp-content/uploads/2021/07/PhaseFieldUMAT.zip); elementos estándar, salida `NT`/variables de estado. |
| Wu y Huang 2020 [P11] | UMAT monolítico, UEL escalonado y UEL monolítico BFGS; teoría unificada, incluida PF-CZM. | Código público específico **no localizado**. |
| Bhowmick y Liu 2018 [P12, P13] | El artículo 3D verificado usa **UEL+UMAT, Newton implícito escalonado**, H8/CS-FEM. | Código público específico **no localizado**; la atribución solicitada a Explicit no corresponde al artículo 3D comprobado. |

La facilidad de Navidtehrani procede de evitar la malla UEL y aprovechar elementos y visualización estándar; los enfoques UEL ofrecen mayor control, pero requieren preparación y posprocesado específicos. [P4, P6, P9]

## 7.4. Afirmaciones clave y confianza

| Afirmación | Confianza |
|---|---|
| XFEM estacionario y contornos XFEM 2025 no enumeran elementos 2D | **Alta**, documentación oficial 2025. |
| El proyecto crea por defecto XFEM propagante | **Alta**, código y API. |
| `crackDomain` usa la última instancia en el commit consultado | **Alta**, código. |
| Una punta inicial dentro de un elemento se redondea al borde | **No verificada**. |
| `PSILSM` representa siempre el frente propagado actual | **No verificada**; el manual dice frente inicial. |
| `ALLSE-ALLWK` es siempre energía potencial | **Falsa** bajo las definiciones indicadas. |
| `noGUI` garantiza el viewport y la extracción por trayectoria actuales | **No verificada**. |
| Riks es siempre incompatible con XFEM | **No verificada**. |
| Learning Edition permite o prohíbe subrutinas de usuario | **No verificada**. |
| La implementación UMAT de 2021 necesita alternativa para versiones anteriores a 2020 | **Alta**, advertencia de sus autores. |

---

# Referencias

## Documentación oficial de Abaqus

Salvo [D35], las referencias siguientes son de **Abaqus 2025**; los títulos indican la sección exacta.

- **[D1]** Analysis User’s Guide, [*Modeling Discontinuities as an Enriched Feature Using XFEM*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment.htm), especialmente *Elements*, *Output*, *Contour Integral* y *Limitations*.
- **[D2]** Theory Guide, [*Extended finite element method*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAETHERefMap/simathe-c-xfem.htm).
- **[D3]** Analysis User’s Guide, [*Contour Integral Evaluation*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-contintegral.htm).
- **[D4]** Scripting Reference, [`XFEMCrack`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-xfemcrackpyc.htm).
- **[D5]** Scripting Reference, [`XFEMCrackGrowth`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-xfemcrackgrowthpyc.htm).
- **[D6]** Scripting Reference, [`HistoryOutputRequest`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-historyoutputrequestpyc.htm).
- **[D7]** Analysis User’s Guide, [*XFEM-Based Cohesive Behavior*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment-xfem-based-cohesive-behavior.htm).
- **[D8]** Analysis User’s Guide, [*Applying the VCCT Technique to the XFEM-Based LEFM Approach*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment-xfem-based-lefm.htm).
- **[D9]** Keywords Reference, [`*FRACTURE CRITERION`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-fracturecriterion.htm).
- **[D10]** Keywords Reference, [`*DAMAGE INITIATION`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-damageinitiation.htm).
- **[D11]** Keywords Reference, [`*DAMAGE STABILIZATION`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-damagestabilization.htm); Scripting Reference, [`DamageEvolution`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-damageevolutionpyc.htm).
- **[D12]** Analysis User’s Guide, [*Contact Interaction of Cracked Element Surfaces*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-enrichment-contact-interaction.htm).
- **[D13]** Benchmarks Guide, [*Crack propagation in a plate with a hole simulated using XFEM*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-xfemplatewithhole.htm).
- **[D14]** Benchmarks Guide, [*Crack propagation in a single-edge-notched specimen using XFEM*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-xfemsingleedgenotch.htm).
- **[D15]** Benchmarks Guide, [*J-integral and stress intensity factor evaluation: two-dimensional case*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-jintegral2d.htm), tabla 7 para XFEM 3D.
- **[D16]** Output Variables, [*Whole and Partial Model Variables*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-wholeandpartialmodelvariables.htm).
- **[D17]** Output, [*About Output*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-output.htm) y [*Controlling the Precision of Element and Nodal Output*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-dboutput-precision.htm).
- **[D18]** Scripting Reference, [`Job`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-jobpyc.htm).
- **[D19]** Scripting User’s Guide, [*Reading history output data*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECMDRefMap/simacmd-c-odbintroreadhistpyc.htm).
- **[D20]** Scripting Reference, [`FieldBulkData`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-fieldbulkdatapyc.htm) y [`FieldValue`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-fieldvaluepyc.htm).
- **[D21]** Scripting Reference, [`XYDataFromPath`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-xydatapyc.htm).
- **[D22]** Execution, [*Abaqus/CAE execution*, opción `noGUI`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEEXCRefMap/simaexc-c-caeproc.htm).
- **[D23]** Scripting User’s Guide, [*What’s New*, 2024 GA: Python 3.10.5](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECMDRefMap/simacmd-r-wn.htm).
- **[D24]** Analysis User’s Guide, [*Restarting an Analysis*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-restart.htm).
- **[D25]** Scripting User’s Guide, [*Writing field output data*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECMDRefMap/simacmd-c-odbintrowritefieldpyc.htm).
- **[D26]** Installation Guide, [*Verification procedure*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEILGRefMap/simailg-c-verify.htm).
- **[D27]** CAE User’s Guide, [*The extended finite element method*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAECAERefMap/simacae-c-engconcxfemoverview.htm).
- **[D28]** Dassault Systèmes, [*Abaqus Learning Edition*](https://www.3ds.com/edu/education/students/solutions/abaqus-le).
- **[D29]** Analysis User’s Guide, [*Unstable Collapse and Postbuckling Analysis*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEANLRefMap/simaanl-c-postbuckling.htm).
- **[D30]** Output Variables, [*Nodal Variables*](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEOUTRefMap/simaout-c-std-nodalvariables.htm).
- **[D31]** Keywords Reference, [`*CONTROLS`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-controls.htm).
- **[D32]** Scripting Reference, [`FractureCriterion`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKERRefMap/simaker-c-fracturecriterionpyc.htm).
- **[D33]** Keywords Reference, [`*CONTOUR INTEGRAL`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-contourintegral.htm).
- **[D34]** Keywords Reference, [`*ENRICHMENT`](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEKEYRefMap/simakey-r-enrichment.htm).
- **[D35]** Abaqus **6.9 EF**, Release Notes, [§4.10, *Enhancements to XFEM*](http://abaqusdocs.eait.uq.edu.au/v6.9ef/books/rnb/abc04aqs10.html).
- **[D37]** Benchmark oficial, [archivo de entrada de fatiga XFEM](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/crackprop_hole_fatigue_xfem_cpe4.inp).

## Artículos

Metadatos contrastados en Crossref o en la editorial.

- **[P0]** Leguillon, D. (2002). “Strength or toughness? A criterion for crack onset at a notch”. *European Journal of Mechanics A/Solids* **21**, 61–72. [DOI](https://doi.org/10.1016/S0997-7538(01)01184-6).
- **[P1]** Barkaoui, A., El Moussaid, M., Moustabchir, H. (2025). “Numerical modelling and comparison of SIF in pipelines exposed to internal pressure with longitudinal crack using XFEM method”. *Applied Computer Science* **21**, 31–43. [DOI](https://doi.org/10.35784/acs_6902).
- **[P2]** Msekh, M. A., Sargado, J. M., Jamshidian, M., Areias, P. M. A., Rabczuk, T. (2015). “Abaqus implementation of phase-field model for brittle fracture”. *Computational Materials Science* **96**, 472–484. [DOI](https://doi.org/10.1016/j.commatsci.2014.05.071).
- **[P3]** Liu, G., Li, Q., Msekh, M., Zuo, Z. (2016). “Abaqus implementation of monolithic and staggered schemes for quasi-static and dynamic fracture phase-field model”. *Computational Materials Science* **121**, 35–47. [DOI](https://doi.org/10.1016/j.commatsci.2016.04.009).
- **[P4]** Molnár, G., Gravouil, A. (2017). “2D and 3D Abaqus implementation of a robust staggered phase-field solution for modeling brittle fracture”. *Finite Elements in Analysis and Design* **130**, 27–38. [DOI](https://doi.org/10.1016/j.finel.2017.03.002).
- **[P5]** Molnár, G., Gravouil, A., Seghir, R., Réthoré, J. (2020). “An open-source Abaqus implementation of the phase-field method to study the effect of plasticity on the instantaneous fracture toughness in dynamic crack propagation”. *Computer Methods in Applied Mechanics and Engineering* **365**, 113004. [DOI](https://doi.org/10.1016/j.cma.2020.113004).
- **[P6]** Seleš, K., Lesičar, T., Tonković, Z., Sorić, J. (2019). “A residual control staggered solution scheme for the phase-field modeling of brittle fracture”. *Engineering Fracture Mechanics* **205**, 370–386. [DOI](https://doi.org/10.1016/j.engfracmech.2018.09.027).
- **[P7]** Fang, J., Wu, C., Rabczuk, T., Wu, S., Ma, J., Sun, G., Li, Q. (2019). “Phase field fracture in elasto-plastic solids: Abaqus implementation and case studies”. *Theoretical and Applied Fracture Mechanics* **103**, 102252. [DOI](https://doi.org/10.1016/j.tafmec.2019.102252).
- **[P8]** Azinpour, E., Ferreira, J. P. S., Parente, M. P. L., de Sá, J. C. (2018). “A simple and unified implementation of phase field and gradient damage models”. *Advanced Modeling and Simulation in Engineering Sciences* **5**, artículo 15. [DOI](https://doi.org/10.1186/s40323-018-0106-7).
- **[P9]** Navidtehrani, Y., Betegón, C., Martínez-Pañeda, E. (2021). “A Unified Abaqus Implementation of the Phase Field Fracture Method Using Only a User Material Subroutine”. *Materials* **14**, 1913. [DOI](https://doi.org/10.3390/ma14081913); [texto de los autores](https://ar5iv.labs.arxiv.org/html/2104.04152).
- **[P10]** Navidtehrani, Y., Betegón, C., Martínez-Pañeda, E. (2021). “A simple and robust Abaqus implementation of the phase field fracture method”. *Applications in Engineering Science* **6**, 100050. [DOI](https://doi.org/10.1016/j.apples.2021.100050).
- **[P11]** Wu, J.-Y., Huang, Y. (2020). “Comprehensive implementations of phase-field damage models in Abaqus”. *Theoretical and Applied Fracture Mechanics* **106**, 102440. [DOI](https://doi.org/10.1016/j.tafmec.2019.102440).
- **[P12]** Bhowmick, S., Liu, G. R. (2018). “Three Dimensional CS-FEM Phase-Field Modeling Technique for Brittle Fracture in Elastic Solids”. *Applied Sciences* **8**, 2488. [DOI](https://doi.org/10.3390/app8122488).
- **[P13]** Bhowmick, S., Liu, G. R. (2018). “A phase-field modeling for brittle fracture and crack propagation based on the cell-based smoothed finite element method”. *Engineering Fracture Mechanics* **204**, 369–387. [DOI](https://doi.org/10.1016/j.engfracmech.2018.10.026).

## Otras fuentes

- **[T1]** [Zencrack–Abaqus](https://zentech.co.uk/software/zencrack/f-e-interfaces/abaqus); [FRANC3D](https://fracanalysis.com/); [presentación sobre Morfeo/Crack](https://research.dial.uclouvain.be/bitstreams/dcc75c86-daca-443a-993a-e8ab6015817e/download).
- **[T2]** TecnoDigital School: [comparación 2019–2020](https://tecnodigitalschool.com/possibilities-multiply-with-abaqus-2020-r/) y [comparación 2023–2024](https://tecnodigitalschool.com/how-to-install-python-packages-in-abaqus/). Fuentes secundarias; comprobar localmente.
- **[T3]** Universidad de Manchester, [enlace de subrutinas Abaqus 2025, Visual Studio e Intel oneAPI](https://www.applications.itservices.manchester.ac.uk/medialibrary/images/Abaqus/Abaqus-2025-Subroutines-Linking.pdf).
- **[T4]** Universidad de Hong Kong, [ejemplo institucional de tokens de análisis](https://hpc.hku.hk/hpc/software/abaqus/).
