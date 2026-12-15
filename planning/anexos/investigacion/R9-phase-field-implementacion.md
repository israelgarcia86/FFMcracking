> **Dosier de investigación R9 — Phase field: implementaciones en Abaqus y Python, extracción de trayectorias y estrategias de acoplamiento con FFM.**
> Generado el 4 de diciembre de 2026 por un subagente de investigación como material de apoyo del plan. Es material de consulta: la síntesis está en los documentos numerados de `planning/` y las referencias citadas allí se han contrastado con Crossref en [10 Referencias](../../10-referencias.md).

# Informe: phase field como generador de trayectorias para FFMcracking

No se han ejecutado Abaqus ni pruebas.

## Resumen ejecutivo

La estrategia más proporcionada para el TFM es **secuencial**: utilizar phase field para proponer una o varias trayectorias y aplicar después el Criterio Acoplado de FFMcracking sobre sus prefijos, parametrizados por longitud de arco. La carga y la longitud de salto finales serían las de FFM, no las del cálculo phase field. El resultado sería óptimo **dentro de la familia de trayectorias explorada**, no necesariamente el óptimo global.

- **Mínimo viable:** extraer del phase field una dirección inicial y generar automáticamente el segmento recto que ya admite FFMcracking. Esto elimina la orientación como entrada manual, pero aún no predice curvatura.
- **Objetivo:** extraer una polilínea y adaptar el criterio tensional, la energía de fractura y la inserción XFEM para evaluar sus prefijos.
- **Ampliación:** comparar trayectorias de tensión principal, estudiar phase field local o transferir la iniciación FFM a un cálculo phase field posterior.

Si hay Fortran enlazado, la vía más directa dentro de Abaqus es la implementación térmica **UMAT general** de Navidtehrani y colaboradores [1]. Sin embargo, la lectura estática del código descargado revela advertencias importantes para tensión plana y PF-CZM: **no conviene tratarlo como una caja negra**. Sin Fortran, la alternativa más razonable es phase field externo con FEniCSx —por ejemplo NewFrac o PhaseFieldX— y transferencia de una polilínea mediante CSV. La tensión plana y la irreversibilidad deben configurarse y verificarse expresamente.

Una implementación NumPy pura con matrices densas no es viable para la malla de unas 163 000 celdas. Permitir SciPy o PETSc **sólo en el módulo externo** respeta la restricción del núcleo Abaqus y reduce mucho el riesgo.

Las referencias se verificaron mediante editoriales, Crossref, archivos institucionales y código público. Las capacidades no comprobadas se señalan como tales. Las fechas de actividad del software corresponden a consultas del **4 de diciembre de 2026**.

---

## 1. Implementaciones en Abaqus

### 1.1 Tabla comparativa

| Implementación | Subrutina, esquema y alcance comprobado | Preparación y limitación práctica |
|---|---|---|
| Msekh et al. [3] | **UEL + UMAT**, sistema resuelto simultáneamente mediante Newton. La publicación menciona una subrutina adicional de visualización. | UEL y posprocesado aumentan el esfuerzo de adaptación. No se localizó un enlace verificable al código original. |
| Liu et al. [4] | **UEL** monolítico y **UMAT/VUMAT** escalonado; problemas cuasiestáticos y dinámicos, 2D y 3D. | La implementación concreta y su licencia no se localizaron. No debe suponerse compatibilidad con Abaqus 2024. |
| Molnár y Gravouil [5] | **UEL**, escalonado con variable histórica, 2D y 3D. | Requiere malla y definición de elemento de usuario. El sitio de tutoriales del autor devolvió error de acceso; código y licencia concretos **[NO VERIFICADOS]**. |
| Molnár et al. [6] | **UEL** implícito escalonado para fractura dinámica elastoplástica, 2D y 3D. | El artículo presenta el código como abierto y menciona CeCILL-B; no se pudo inspeccionar la descarga. Es más complejo de lo necesario para elasticidad lineal. |
| Molnár et al. [7] | Daño de gradiente lineal con restricciones mediante multiplicadores de Lagrange y grados de libertad adicionales. | Interesante para irreversibilidad termodinámica; tipo exacto de subrutina y descarga **[NO VERIFICADOS]**. |
| Seleš et al. [8] | **UEL + UMAT**, tres capas y escalonado con control de residuo; cuadriláteros 2D de cuatro nodos y hexaedros 3D de ocho nodos, integración completa. | [Datos y código, versión 4](https://data.mendeley.com/datasets/p77tsyrbx2/4). Incluye plantillas, pero hay que actualizar los números de elementos en las capas. Licencia de esta versión no visible en la página consultada. |
| Fang et al. [9] | **UEL + UMAT**, dos capas, elastoplasticidad, escalonado, 2D y 3D. | [Código y ejemplos, versión 2](https://data.mendeley.com/datasets/9n6rhvmjjn/2). Es más general que el problema FFM actual; licencia no visible en la página consultada. |
| Azinpour et al. [10] | Analogía térmica en Abaqus/Standard; **UMAT + HETVAL** para el modelo de daño de gradiente descrito y tratamiento análogo de phase field. | Evita formular un UEL. El artículo incluye una versión resumida de las subrutinas, pero no se verificó un paquete completo reutilizable. |
| Navidtehrani et al. [1, 2] | **UMAT** únicamente o variante **UMAT + HETVAL**; AT1, AT2 y PF-CZM; formulaciones sin split, híbrida y anisótropa; 2D/3D. | [Descarga original](https://www.empaneda.com/wp-content/uploads/2021/07/PhaseFieldUMAT.zip), **BSD-3-Clause**. Es la opción Abaqus más sencilla, con las advertencias de §1.2. |
| Wu y Huang [11, 12] | **UEL** con minimización alternada o BFGS; también **UMAT + HETVAL**. El repositorio incluye AT1, AT2 y PF-CZM. | [pfczm-abaqus](https://github.com/jianyingwu/pfczm-abaqus). Ejemplos `CPS4T` y UEL con elementos ficticios de salida. Los UEL se anuncian sólo para ejecución serial; README restringe el uso a investigación y no se detectó licencia SPDX. Último push: 2019. |
| Kristensen y Martínez-Pañeda [13] | **UEL**, solución cuasi-Newton y estrategia adaptativa de incremento. | [Código de los autores](https://www.empaneda.com/wp-content/uploads/2020/03/QuasiNewtonFatigue.zip). BFGS y UEL exigen más trabajo de preparación que la analogía UMAT. |
| Ge et al. [14] | Abaqus/Explicit mediante una **VUMAT**, analogía térmica y ejemplos 3D. | Código descargable y licencia **[NO VERIFICADOS]**. Explicit requiere controlar inercia, paso estable y posible escalado de masa. |
| Navidtehrani et al. [15] | **UMAT + UMATHT** para problemas multifísicos, incluidos fractura térmica e hidráulica. | [Código de los autores](https://www.empaneda.com/wp-content/uploads/2025/07/MultiPhysicsCode.zip); licencia y compatibilidad concreta no inspeccionadas. Es innecesariamente amplio para el mínimo viable. |

Existe además una implementación pública **VUMAT–VUMATHT** para Explicit: [lalit550/Phase-field-frictional-heating-vumat-vumatht](https://github.com/lalit550/Phase-field-frictional-heating-vumat-vumatht), MIT, último push 17-11-2026. Usa capas mecánica y térmica y memoria compartida Fortran. Su README anuncia una variante híbrida que no se encontró como archivo suelto; el archivo comprimido incluido no se inspeccionó. No se ha comprobado su funcionamiento.

El trabajo de Bhowmick y Liu [16] trata elementos suavizados; **no se verificó que sea una implementación Abaqus/Explicit**.

### 1.2 Opción recomendada: analogía térmica con UMAT

En [1], la temperatura ficticia representa el daño \(d\): cero es material intacto y uno, material roto. El problema se prepara como análisis acoplado temperatura–desplazamiento estacionario; la salida nodal de temperatura `NT11` permite visualizar el campo en Abaqus/CAE. El ejemplo distribuido usa `CPE4T`, conductividad, `*DEPVAR`, `*USER MATERIAL`, temperatura inicial y `*COUPLED TEMPERATURE-DISPLACEMENT` (`PhaseFieldUMAT.zip:UMATg.inp:17228-17280`).

Para reutilizar la malla huérfana no basta cambiar una etiqueta:

1. Conservar nodos, conectividad, conjuntos, geometría, unidades y condiciones mecánicas.
2. Sustituir `CPS4R` por un elemento acoplado apropiado, por ejemplo `CPS4T`.
3. Definir los parámetros de fase, historia y salidas.
4. Comparar primero la respuesta **sin daño** con el modelo intacto de referencia.

`CPS4R` y `CPS4T` no tienen necesariamente la misma integración ni respuesta frente a modos espurios. Reutilizar la geometría no garantiza equivalencia numérica.

La versión general identifica AT2, AT1 y dos PF-CZM mediante parámetros de material (`PhaseFieldUMAT.zip:UMATg.f:33-41`). La opción llamada *staggered* congela la historia previa: es **single-pass**, no una minimización alternada convergida. El supuesto monolítico no tiene todos los bloques de acoplamiento de una tangente Newton plenamente consistente. Deben estudiarse los incrementos de carga [1, 2].

#### Advertencias detectadas por lectura estática

Son observaciones sobre el archivo descargado, **no resultados de ejecución**:

- `UMATs.f` construye la matriz de tres componentes como si fueran componentes normales (`PhaseFieldUMAT.zip:UMATs.f:37-48`). No debe usarse sin revisión para `CPS4T`, donde la tercera componente es cortante.
- En `UMATg.f`, la rama anisótropa construye una matriz de seis componentes, asigna \(12\) al índice 4 y copia después el bloque `1:NTENS`; con `NTENS=3` esto parece omitir la componente \(12\) de tensión plana (`PhaseFieldUMAT.zip:UMATg.f:170-200,249-256`). **Comprobar y corregir antes de usar esa rama en tensión plana.**
- La rama PF-CZM eleva al cuadrado la mayor tensión principal sin aplicar explícitamente una parte positiva (`PhaseFieldUMAT.zip:UMATg.f:304-310`). En compresión triaxial podría producir una fuerza motriz espuria; requiere revisión.
- La historia no equivale automáticamente a una restricción numérica exacta \(d_{\mathrm{old}}\le d\le1\). Deben comprobarse las cotas.

Para una primera comparación bajo tracción, elegiría **`UMATg.f`, AT2 y respuesta híbrida/sin split**, después de validar la tensión plana. Los casos con compresión o modo mixto requieren validar una formulación con split antes de extraer conclusiones.

### 1.3 Compilador y licencia

Hay que verificar la combinación concreta de **Abaqus 2024, Windows, Visual Studio e Intel Fortran** en la matriz de compatibilidad de Dassault y en la instalación universitaria. Una guía de Manchester documenta una combinación para su instalación de 2024; no demuestra que todas las versiones de oneAPI funcionen igual. También debe comprobarse que la licencia institucional habilita Standard, XFEM y subrutinas de usuario.

Cuando se permita realizar pruebas, una comprobación habitual del enlace es:

```text
abaqus verify -user_std
```

No se ha ejecutado. Debe lanzarse desde una sesión de Windows con el entorno del compilador correctamente inicializado. Conviene conservar un intercambio mediante CSV/JSON y código compatible con Python 2.7 para Abaqus 2020–2023; Python externo puede ser 3.12.

### 1.4 ¿Sin subrutinas de usuario?

No se encontró una publicación que verifique exactamente un bucle **Abaqus mecánico + Abaqus térmico, ambos nativos, orquestados desde Python**. Azinpour [10] utiliza subrutinas.

Para AT2, con historia \(H\) congelada y \(g(d)=(1-d)^2+\kappa\), el problema idealizado de daño es:

\[
-G_c\ell\Delta d+\left(G_c/\ell+2H\right)d=2H.
\]

Una difusión estacionaria con fuente fija no incorpora por sí sola el término de reacción. **Propuesta propia, no validada:** hacer una etapa térmica transitoria ficticia de Euler implícito, reiniciada en \(T=0\), con conductividad \(G_c\ell\), fuente \(2H\) y capacidad volumétrica elegida para que \(\rho c/\Delta\tau=G_c/\ell+2H\). La mecánica podría usar `*ELASTIC, DEPENDENCIES=1` con \(E(d)=E_0g(d)\), actualizando el campo desde Python.

Los riesgos son sustanciales: integración temporal y eventuales *cutbacks*, transferencia de \(H\) entre puntos de integración y nodos, irreversibilidad, coste de lanzar muchos trabajos y ausencia de split anisótropo en una simple tabla de módulo. \(H\) debe calcularse con la **rigidez intacta**, no con la energía ya degradada. Como alternativa sin Fortran, es preferible resolver la ecuación de daño fuera de Abaqus con SciPy, o ejecutar el phase field completo en FEniCSx.

---

## 2. Python y código abierto externo

Las fechas indican el último `pushed_at` consultado, no una garantía de funcionamiento.

| Software y licencia | Modelo y utilidad | Windows e importación |
|---|---|---|
| [PhaseFieldX](https://github.com/CastillonMiguel/phasefieldx), MIT; 15-10-2026 | FEniCSx; solver de historia AT2, splits y fatiga [18]. | Docker o WSL2/conda son opciones prácticas. Requiere reconstruir condiciones de contorno. |
| [NewFrac FEniCSx fracture](https://github.com/newfrac/fenicsx-fracture), MIT; 05-10-2026 | Ejemplo de minimización alternada con cotas de daño mediante PETSc. | Docker/WSL2; es un tutorial adaptable, no un importador automático del modelo Abaqus. |
| [GRADAM](https://github.com/jeanmichelscherer/gradam), MIT; 31-12-2023 | FEniCS; modelos anisótropos de fractura [19]. | Dependencias FEniCS de la generación usada por el proyecto; WSL/Docker recomendable. |
| [Irrevolutions](https://github.com/kumiori/irrevolutions), GPL-3; 22-06-2026 | DOLFINx, evolución irreversible y estabilidad. | Requiere DOLFINx/MPI; preferible WSL/conda. |
| [Hirshikesh/FEniCS](https://github.com/Hirshikesh/FEniCS-PhaseField-brittle-fracture), sin licencia detectada; 14-11-2017 | Ejemplo docente FEniCS antiguo [17]. | Dependencias heredadas; no se verificó una restricción explícita de irreversibilidad en el ejemplo inspeccionado. |
| [mef90/vDef](https://github.com/bourdin/mef90), BSD-2; versión 0.6.0 en [Zenodo](https://zenodo.org/records/22286448) | Implementación variacional Fortran/PETSc de Bourdin. | Necesita compilación y PETSc externos; no requiere enlazar Fortran con Abaqus. Importación `.inp` no verificada. |
| [Firedrake, ejemplo poroelástico](https://github.com/Masoud16ahm/poroelastic_phase-field_fracture), MIT; 24-11-2026 | AT2 en deformación plana, acoplado a flujo; dos pasadas escalonadas por paso. | Linux/WSL. Es un ejemplo multifísico, no una plantilla mínima de fractura seca. |
| [MOOSE](https://github.com/idaholab/moose) y [RACCOON](https://github.com/hugary1995/raccoon), LGPL-2.1; activos en 2026 | Framework C++ y aplicación específica de fractura phase-field. | Potentes, pero instalación y curva de aprendizaje superiores; recomendable Linux/WSL. Importación `.inp` no verificada. |
| [pfm-cracks/deal.II](https://github.com/tjhei/cracks), GPL-2; 07-05-2025 | C++, fractura 2D/3D, adaptatividad y conjuntos activos. | Linux/WSL; mayor esfuerzo de compilación. |
| [Akantu](https://gitlab.com/akantu/akantu), LGPL-3; activo en 2026 | Ejemplos Python de fractura estática escalonada y dinámica. | Usa mallas Gmsh; requiere dependencias compiladas. |
| [Gridap.jl](https://github.com/gridap/Gridap.jl), MIT, y [ejemplo de Rahaman](https://github.com/MdMasiurRahaman/PhaseFieldModelForMechanicalFracture), sin licencia detectada | Julia; ejemplos de placa perforada, panel en L y viga con tres agujeros [38]. | Gridap usa Gmsh; el código de ejemplo es público, pero no se debe inferir permiso de reutilización sin licencia. |
| [JAX-FEM](https://github.com/deepmodeling/jax-fem), GPL-3; activo en 2026 | Incluye un ejemplo AT2 con split espectral, historia y alternancia. | GPU no es obligatoria. El ejemplo leído usa coeficientes de Lamé 3D; verificar tensión plana antes de aplicarlo. |
| [MatPFF](https://github.com/PM-Hu/MatPFF), MIT; 02-01-2025 | MATLAB 2D, AT1, AT2 y PF-CZM. | Lee tablas exportadas de ANSYS, no `.inp` directamente; compatibilidad Octave no verificada. |
| [meshio](https://github.com/nschloe/meshio), MIT; 23-07-2024 | Conversión de mallas, no solver. | Su lector reconoce `CPS4R` como `quad`; hay que reconstruir materiales, cargas y significado FE. |
| COMSOL [20] | Implementación comercial publicada para fractura estática y dinámica. | Requiere licencia adicional; no es una solución abierta. |

### Precauciones concretas

**PhaseFieldX.** `Input.py` establece por defecto `irreversibility="no"`; el solver de historia usa el máximo histórico cuando se selecciona `"miehe"` (`CastillonMiguel/phasefieldx:src/phasefieldx/Element/Phase_Field_Fracture/Input.py:67-98`; `CastillonMiguel/phasefieldx:src/phasefieldx/Element/Phase_Field_Fracture/solver/solver_history.py:358-364,404-406`). Hay que verificar también las cotas y la monotonía de \(d\).

Además, la clase calcula el coeficiente de Lamé tridimensional y la ley 2D lo utiliza (`CastillonMiguel/phasefieldx:src/phasefieldx/Materials/conversion.py:10-30`; `CastillonMiguel/phasefieldx:src/phasefieldx/Materials/elastic_isotropic.py:49-70`). **No debe suponerse tensión plana.** Para elasticidad isotrópica sin split, el coeficiente plano es \(\lambda_{\rm ps}=E\nu/(1-\nu^2)\); con split anisótropo puede ser necesario imponer \(\sigma_{zz}=0\) mediante una reducción constitutiva específica.

**NewFrac.** El ejemplo declara tensión plana y usa la reducción anterior, con cotas de daño mediante PETSc (`newfrac/fenicsx-fracture:notebooks/phase-field/phase-field.py:223-245,395-404`). El `.py` inspeccionado contiene un `try` vacío y las condiciones activas mostradas sólo restringen desplazamiento horizontal; debe fijarse también un grado vertical para eliminar el movimiento rígido y verificarse la versión elegida antes de usarla.

**MatPFF.** Aunque contiene un bucle, el ejemplo de panel en L fija el residuo al valor de tolerancia y realiza una sola pasada (`PM-Hu/MatPFF:mainLPlate.m:51-70`). Es útil para aprender, no evidencia de alternancia convergida.

**Importación.** `meshio` transforma `CPS4R` en conectividad cuadrilateral (`nschloe/meshio:src/meshio/abaqus/_abaqus.py:38-40`). Eso no conserva automáticamente integración reducida, plano de tensiones, materiales, cargas ni todas las transformaciones de instancia. Deben conservarse los identificadores originales y comprobarse orientación y conjuntos.

---

## 3. Coste y requisitos prácticos

Con los datos facilitados:

\[
\frac{EG_c}{\sigma_c^2}=5{,}714\ {\rm mm}.
\]

Para las convenciones usuales de tracción homogénea:

| Modelo | Longitud calibrada | Rango inicial de malla \(h\approx\ell/2\) a \(\ell/5\) |
|---|---:|---:|
| AT1 | \(\ell=(3/8)EG_c/\sigma_c^2\approx2{,}14\) mm | 1,07–0,43 mm |
| AT2 | \(\ell=(27/256)EG_c/\sigma_c^2\approx0{,}603\) mm | 0,30–0,12 mm |

En AT2 esa expresión relaciona \(\ell\) con el **pico de tensión homogéneo**; existe daño anterior al pico. Las fórmulas dependen de la normalización.

El tamaño medio equivalente de una malla uniforme sobre el área de la placa sería aproximadamente 0,070 mm, pero **no es una medida del tamaño local** de la malla huérfana. Además, \(\ell_{\rm AT1}\) supera el radio del taladro \(R=1\) mm: podría suavizar considerablemente el concentrador. Si sólo interesa la trayectoria, puede probarse una \(\ell\) mayor por economía, pero debe demostrarse que la forma permanece suficientemente estable al reducirla.

El criterio \(h\le\ell/2\) a \(\ell/5\) es un punto de partida, no una garantía. Hay que estudiar \(h\), \(\ell\), incremento, tolerancia y umbral de extracción. En ejemplos publicados se usan desde decenas hasta miles de incrementos; un caso de cortante se compara con 10 000 incrementos single-pass [2]. El refinamiento local o un submodelo puede reducir el coste, siempre que no fuerce artificialmente la trayectoria.

El control por desplazamiento ayuda con el ablandamiento, pero no resuelve necesariamente un *snap-back*. Pueden requerirse control de arco, disipación o una regularización viscosa comprobada. Para un generador de trayectoria es razonable detenerse al obtener una cresta conectada y suficientemente larga, antes de simular toda la rotura.

NumPy denso no es una opción realista: 100 000 nodos implican aproximadamente 200 000 grados mecánicos; una sola matriz densa `float64` requeriría unos **320 GB**. Un solver matricial propio es posible, pero la degradación produce sistemas mal condicionados y exige precondicionamiento. **SciPy disperso o PETSc externo** es la alternativa práctica.

---

## 4. Extracción de la trayectoria

Ziaei-Rad et al. [21] emplean supresión de no máximos y ajuste posterior para identificar crestas, incluidas grietas curvas y ramificadas. La siguiente adaptación es una **propuesta de implementación**:

1. Exportar nodos, conectividad, \(d\), instante, \(\ell\), unidades y condiciones de borde. Confirmar la convención: en el ejemplo Gridap de Rahaman el campo intacto es \(s=1\), por lo que debe convertirse como \(d=1-s\) (`MdMasiurRahaman/PhaseFieldModelForMechanicalFracture:AsymmetricNotchedThree-pointBendingTest/AsymmetricThreePointBendingCase1Final.ipynb:719-721`).
2. Interpolar sobre una rejilla auxiliar enmascarada por el dominio material. Un isocontorno de daño suele proporcionar **dos bordes de la banda**, no su eje.
3. Detectar crestas transversales mediante curvatura/Hessiano y supresión de no máximos. No normalizar ciegamente \(\nabla d\) en la cresta: puede ser cero. Resolver mesetas con una regla explícita.
4. Conservar componentes conectadas a orígenes admisibles. Construir un grafo de vecindad, ordenar desde el concentrador y separar ramificaciones como candidatas distintas. Rechazar conexiones que atraviesen agujeros o salgan del sólido.
5. Simplificar cada curva con Ramer–Douglas–Peucker, preservando extremos y esquinas. Verificar que las cuerdas simplificadas no cruzan vacíos.
6. Parametrizar por longitud de arco y repetir con varios umbrales, instantes, \(h\) y \(\ell\).

El umbral no debe considerarse universal: una trayectoria temprana puede no haber alcanzado todavía \(d=0{,}8\), mientras que una trayectoria tardía puede reflejar redistribución posterior a la iniciación. Deben compararse varios estados.

La **apertura** de grieta no es la distancia entre isocontornos ni el eje de la banda. Yoshioka et al. [22] y Lee et al. [23] estudian procedimientos específicos de apertura y *level sets*; son útiles para una ampliación, pero no imprescindibles para generar la polilínea FFM.

---

## 5. Acoplamiento con FFMcracking

El archivo local inspeccionado es `src/FFMcracking.py`. La versión observada representa una grieta mediante dos extremos y genera una línea XFEM (`israelgarcia86/FFMcracking:src/FFMcracking.py:34-41,229-246,343-352`). La rama del tutor con polilíneas no se ha verificado.

El criterio tensional actual usa la tensión normal mínima y devuelve infinito si alguna parte está en compresión (`israelgarcia86/FFMcracking:src/FFMcracking.py:212-226`). Aunque se extrae cortante, no se emplea en ese criterio. Por tanto, una comparación cuantitativa en modo mixto necesita una extensión y validación adicionales.

### 5.1 Estrategias

| Estrategia | Flujo y respaldo | Ventaja | Riesgo y esfuerzo |
|---|---|---|---|
| **A. Secuencial, recomendada** | PF → crestas → polilíneas → prefijos → CC/XFEM. Propuesta propia, inspirada por [21, 28]. | Separa forma difusa de carga y salto discretos. | No garantiza óptimo global; requiere adaptar XFEM y normales. **Medio–alto**. |
| **B. Calibrar \(\ell\) con CC** | Comparar resistencia y regularización PF con FFM [24, 25]. | Estudio físico útil y publicable. | Una \(\ell\) ajustada a carga no garantiza trayectoria convergida. **Medio**. |
| **C. Híbrido simultáneo XFEM–PF** | PF cerca de punta y discontinuidad en la estela [26–29]. | Representación nítida y propagación sin remallado. | Transferencia, energía y enriquecimiento complicados. **Muy alto**. |
| **D. Phase field local** | Campo global intacto → condiciones en subdominio → trayectoria local → CC global. | Reduce grados de libertad. | La frontera artificial puede sesgar la trayectoria; estudiar tamaño y condiciones. **Medio–alto**. |
| **E. Generador de tensiones principales** | Trayectoria ortogonal a la dirección principal máxima del sólido intacto → CC. | Control barato sin solver PF. | Ignora redistribución tras daño y es ambiguo con autovalores próximos. **Bajo**. |
| **F. FFM inicia, PF propaga** | FFM obtiene carga y salto → inicializar grieta difusa → continuar PF. | Separa iniciación y propagación. | Transferencia de estado y doble contabilización de energía. **Alto**. |

Geelen et al. [28] identifican una superficie nítida mediante optimización y la insertan con XFEM en la estela de una punta difusa. Muixí et al. [27] combinan ambas descripciones durante la propagación. No son equivalentes al flujo secuencial propuesto. Wang y Waisman [31] acoplan **daño no local integral**, no phase field, con una grieta cohesiva XFEM; su tratamiento energético es una idea transferible. Paggi, Corrado y Reinoso [33] combinan phase field intragranular y zonas cohesivas intergranulares.

Como comparación barata, Doitrand y Leguillon [32] emplean isocontornos de tensión normal para definir una topología de iniciación en una **interfaz 3D**. No debe presentarse como una regla ya validada para cualquier trayectoria 2D. Un criterio MTS incremental presupone una grieta o punta definidas y no sustituye sin más al problema de iniciación.

### 5.2 Adaptaciones necesarias

Para una polilínea \(\Gamma(s)\), con \(s\) longitud de arco:

- Evaluar \(\sigma_{nn}\) usando la **normal local de cada segmento**, incluidos los límites a ambos lados de los vértices.
- Calcular la longitud realmente situada en material y comprobar la coherencia del espesor.
- Confirmar que Abaqus/XFEM acepta la geometría y que no se produce propagación adicional.
- Reutilizar el análisis intacto y lanzar un análisis fisurado por candidata, como hace actualmente el flujo del código (`israelgarcia86/FFMcracking:src/FFMcracking.py:440-476,488-520`).
- Revisar el signo de la energía liberada: el código actual usa `sqrt(abs(DE/RE))`, ocultando un `RE` negativo (`israelgarcia86/FFMcracking:src/FFMcracking.py:535-555`). Bajo la convención esperada, un valor significativamente negativo debe investigarse y rechazarse, no hacerse positivo.
- Aclarar la convención de espesor: actualmente se calcula `DE = Gc*cracklength` (`israelgarcia86/FFMcracking:src/FFMcracking.py:330-340`).

Para cargas proporcionales lineales, la energía liberada escala con el **cuadrado** del factor de carga. El comentario del código que habla de escala lineal no debe interpretarse literalmente.

### 5.3 Pseudocódigo propuesto

```text
resolver una vez el modelo intacto
candidatas = []

para cada longitud ℓ y estado phase-field seleccionado:
    campo = resolver_phase_field_y_comprobar_convergencia()
    candidatas += extraer_y_validar_polilineas(campo)

para cada trayectoria Γ:
    para cada longitud de arco s admisible:
        prefijo = Γ[0:s]
        normales = normales_locales(prefijo)
        λσ = criterio_tensional(modelo_intacto, prefijo, normales)

        RE = energía_liberada_XFEM(prefijo)
        si RE <= tolerancia:
            marcar candidata inválida
            continuar

        Γfractura = Gc * longitud_material(prefijo) * espesor
        λG = sqrt(Γfractura / RE)
        guardar max(λσ, λG)

elegir el mínimo válido y conservar las alternativas próximas
estudiar sensibilidad en ℓ, h, incremento, umbral y simplificación
```

El factor de espesor se omite si todas las energías están formuladas coherentemente por unidad de espesor. La búsqueda en \(s\) debe ser robusta frente a funciones no suaves; una malla inicial seguida de refinamiento local es una opción.

### 5.4 Hoja de ruta

1. **Mínimo:** validar un solver PF en tensión plana; extraer la dirección inicial y alimentar automáticamente el segmento actual de FFMcracking. Comparar con dirección de tensión principal.
2. **Objetivo:** polilínea, prefijos por arco, normales locales y XFEM multisegmento; validar carga y salto frente al segmento recto y frente a sensibilidad geométrica.
3. **Ampliación:** submodelo local, calibración CC–\(\ell\) o propagación PF posterior a la iniciación FFM.

Como criterios iniciales de aceptación —**propuestos, no universales**—: cambio de carga inferior al 2–5 % y de longitud inferior al 5 % al refinar; comparar además distancia entre trayectorias, ángulo inicial, balance energético y convergencia de las iteraciones.

---

## 6. Casos de prueba

| Caso | Datos y resultado de referencia | Utilidad y cautela |
|---|---|---|
| **Placa actual con taladro** | \(20\times40\) mm, \(R=1\) mm, \(E=70\,000\) MPa, \(\nu=0{,}33\), \(\sigma_c=70\) MPa y \(G_c=0{,}4\) N/mm; salto FFM facilitado: 2,03 mm. | Control inicial. La simetría no demuestra por sí sola capacidad de predecir curvas. |
| **Entalla y agujero excéntrico** | Entalla 10 mm, radio 10 mm, \(E=5982\) MPa, \(\nu=0{,}22\), \(G_c=2{,}28\) N/mm, \(\ell=0{,}25\) mm, \(h\approx0{,}05\) mm; 56 252 `CPS4T`. La grieta se curva desde la entalla hacia el agujero [1, 35]. | Buen caso de forma no trivial. Consultar la figura original para las demás cotas. La entalla representa un defecto preexistente. |
| **Placa entallada a cortante** | \(E=210\) GPa, \(\nu=0{,}3\), \(G_c=2{,}7\) N/mm, \(\ell=0{,}024\) mm; 73 714 cuadriláteros con \(h\approx\ell/10\). La grieta se desvía abajo y a la derecha [2, 34]. | Exigente para convergencia y modo mixto; el CC actual no incorpora cortante. |
| **Viga de Schalangen** | Hormigón: \(E=35\) GPa, \(\nu=0{,}2\), \(G_c=0{,}1\) N/mm, \(\ell=2\) mm, \(h=0{,}5\) mm; 28 265 cuadriláteros de deformación plana. La grieta sale de la esquina de la entalla hacia el apoyo derecho [1, 40]. | El ensayo emplea vigas y cuatro puntos de transferencia de carga, no una simple flexión de tres puntos. |
| **Viga con tres agujeros** | Un ejemplo Gridap usa \(L=20\), \(H=8\), entalla de altura 1, agujeros de radio 0,25 y centros \((6,2{,}75)\), \((6,4{,}75)\), \((6,6{,}75)\); \(E=475\,000\), \(\nu=0{,}35\), \(G_c=1{,}8\), \(\ell=0{,}01\), deformación plana. | Valores del notebook, cuyas unidades deben confirmarse en el artículo antes de interpretarlos como mm–MPa. Código: `MdMasiurRahaman/PhaseFieldModelForMechanicalFracture:AsymmetricNotchedThree-pointBendingTest/AsymmetricThreePointBendingCase1Final.ipynb:60-75,341-373`. Relación exacta con una geometría experimental concreta de Bittencourt [36] **[NO VERIFICADA]**. |
| **Panel en L** | El ejemplo Gridap usa dimensiones exteriores 500×500, espesor 100, \(E=25\,842{,}3\), \(\nu=0{,}18\), \(G_c=0{,}089\), \(\ell=1{,}1875\), deformación plana. La referencia experimental de Winkler presenta una grieta curva desde la esquina entrante [37, 38]. | Confirmar unidades y correspondencia exacta con el ensayo. Código: `MdMasiurRahaman/PhaseFieldModelForMechanicalFracture:L-shapedPanel/LshapedPanelCyclicLoadingFinal.ipynb:25-45,145`. |
| **Taladro bajo compresión** | En la solución de Kirsch para placa infinita, la compresión uniaxial puede producir tracción circunferencial en los polos sobre el eje de carga. | Control analítico, no ensayo experimental; exige tratamiento correcto de compresión y posible bifurcación. |

Los casos de dos taladros y entalla en V atribuidos a Yosibash son candidatos adicionales, pero no se verificaron aquí geometría y propiedades suficientes para reproducirlos.

---

## Confianza y lagunas

| Afirmación | Confianza |
|---|---|
| La UMAT térmica evita UEL y proporciona `NT` para visualizar fase [1]. | Alta |
| La adaptación anisótropa a tensión plana del `UMATg.f` descargado necesita revisión. | Alta como observación estática; ejecución no comprobada |
| PhaseFieldX necesita configurar historia y verificar tensión plana. | Alta para el código inspeccionado |
| PF → polilínea → CC es viable como diseño. | Media: falta validar XFEM multisegmento y convergencia |
| La trayectoria PF permite identificar el salto inicial FFM sin sensibilidad temporal. | Baja; debe comprobarse |
| El bucle nativo Abaqus sin subrutinas propuesto funciona y es eficiente. | Baja; propuesta no probada |
| Una \(\ell\) mayor conserva la trayectoria alrededor del taladro de \(R=1\) mm. | Baja; requiere estudio |
| Compatibilidad de los códigos citados con la instalación concreta Abaqus 2024/Windows. | No verificada |

---

## Bibliografía verificada

1. Navidtehrani, Y.; Betegón, C.; Martínez-Pañeda, E. (2021). “A Unified Abaqus Implementation of the Phase Field Fracture Method Using Only a User Material Subroutine”. *Materials* 14, 1913. [10.3390/ma14081913](https://doi.org/10.3390/ma14081913).
2. Navidtehrani, Y.; Betegón, C.; Martínez-Pañeda, E. (2021). “A simple and robust Abaqus implementation of the phase field fracture method”. *Applications in Engineering Science* 6, 100050. [10.1016/j.apples.2021.100050](https://doi.org/10.1016/j.apples.2021.100050).
3. Msekh, M. A.; Sargado, J. M.; Jamshidian, M.; Areias, P. M.; Rabczuk, T. (2015). “Abaqus implementation of phase-field model for brittle fracture”. *Computational Materials Science* 96, 472–484. [10.1016/j.commatsci.2014.05.071](https://doi.org/10.1016/j.commatsci.2014.05.071).
4. Liu, H.; Li, M.; Msekh, M. A.; Zuo, Z. (2016). “Abaqus implementation of monolithic and staggered schemes for quasi-static and dynamic fracture phase-field model”. *Computational Materials Science* 121, 35–47. [10.1016/j.commatsci.2016.04.009](https://doi.org/10.1016/j.commatsci.2016.04.009).
5. Molnár, G.; Gravouil, A. (2017). “2D and 3D Abaqus implementation of a robust staggered phase-field solution for modeling brittle fracture”. *Finite Elements in Analysis and Design* 130, 27–38. [10.1016/j.finel.2017.03.002](https://doi.org/10.1016/j.finel.2017.03.002).
6. Molnár, G.; Gravouil, A.; Seghir, R.; Réthoré, J. (2020). “An open-source Abaqus implementation of the phase-field method to study the effect of plasticity on the instantaneous fracture toughness in dynamic crack propagation”. *CMAME* 365, 113004. [10.1016/j.cma.2020.113004](https://doi.org/10.1016/j.cma.2020.113004).
7. Molnár, G.; Doitrand, A.; Jaccon, A.; Prabel, B.; Gravouil, A. (2022). “Thermodynamically consistent linear-gradient damage model in Abaqus”. *Engineering Fracture Mechanics* 266, 108390. [10.1016/j.engfracmech.2022.108390](https://doi.org/10.1016/j.engfracmech.2022.108390).
8. Seleš, K.; Lesičar, T.; Tonković, Z.; Sorić, J. (2019). “A residual control staggered solution scheme for the phase-field modeling of brittle fracture”. *Engineering Fracture Mechanics* 205, 370–386. [10.1016/j.engfracmech.2018.09.027](https://doi.org/10.1016/j.engfracmech.2018.09.027).
9. Fang, J.; Wu, C.; Rabczuk, T.; Wu, C.; Ma, C.; Sun, G.; Li, Q. (2019). “Phase field fracture in elasto-plastic solids: Abaqus implementation and case studies”. *TAFM* 103, 102252. [10.1016/j.tafmec.2019.102252](https://doi.org/10.1016/j.tafmec.2019.102252).
10. Azinpour, E.; Ferreira, J. P. S.; Parente, M. P. L.; Cesar de Sa, J. (2018). “A simple and unified implementation of phase field and gradient damage models”. *Advanced Modeling and Simulation in Engineering Sciences* 5, 15. [10.1186/s40323-018-0106-7](https://doi.org/10.1186/s40323-018-0106-7).
11. Wu, J.-Y.; Huang, Y. (2020). “Comprehensive implementations of phase-field damage models in Abaqus”. *TAFM* 106, 102440. [10.1016/j.tafmec.2019.102440](https://doi.org/10.1016/j.tafmec.2019.102440).
12. Wu, J.-Y.; Huang, Y.; Nguyen, V. P. (2020). “On the BFGS monolithic algorithm for the unified phase field damage theory”. *CMAME* 360, 112704. [10.1016/j.cma.2019.112704](https://doi.org/10.1016/j.cma.2019.112704).
13. Kristensen, P. K.; Martínez-Pañeda, E. (2020). “Phase field fracture modelling using quasi-Newton methods and a new adaptive step scheme”. *TAFM* 107, 102446. [10.1016/j.tafmec.2019.102446](https://doi.org/10.1016/j.tafmec.2019.102446).
14. Ge, X.; Zhou, L.; Bagherifard, S.; Guagliano, M. (2025). “A simple and efficient implementation of explicit phase field method in ABAQUS to address complex three-dimensional fracture problems”. *Engineering Fracture Mechanics* 323, 111222. [10.1016/j.engfracmech.2025.111222](https://doi.org/10.1016/j.engfracmech.2025.111222).
15. Navidtehrani, Y.; Betegón, C.; Martínez-Pañeda, E. (2025). “A generalised framework for phase field-based modelling of coupled problems: Application to thermo-mechanical fracture, hydraulic fracture, hydrogen embrittlement and corrosion”. *Engineering Fracture Mechanics* 326, 111363. [10.1016/j.engfracmech.2025.111363](https://doi.org/10.1016/j.engfracmech.2025.111363).
16. Bhowmick, S.; Liu, G. R. (2018). “A phase-field modeling for brittle fracture and crack propagation based on the cell-based smoothed finite element method”. *Engineering Fracture Mechanics* 204, 369–387. [10.1016/j.engfracmech.2018.10.026](https://doi.org/10.1016/j.engfracmech.2018.10.026).
17. Hirshikesh; Natarajan, S.; Annabattula, R. K. (2019; online 2018). “A FEniCS implementation of the phase field method for quasi-static brittle fracture”. *Frontiers of Structural and Civil Engineering* 13, 380–396. [10.1007/s11709-018-0471-9](https://doi.org/10.1007/s11709-018-0471-9).
18. Castillón, M. (2025). “PhaseFieldX: An Open-Source Framework for Advanced Phase-Field Simulations”. *Journal of Open Source Software* 10, 7307. [10.21105/joss.07307](https://doi.org/10.21105/joss.07307).
19. Scherer, J.-M.; Brach, S.; Bleyer, J. (2022). “An assessment of anisotropic phase-field models of brittle fracture”. *CMAME* 395, 115036. [10.1016/j.cma.2022.115036](https://doi.org/10.1016/j.cma.2022.115036).
20. Zhou, S.; Rabczuk, T.; Zhuang, X. (2018). “Phase field modeling of quasi-static and dynamic crack propagation: COMSOL implementation and case studies”. *Advances in Engineering Software* 122, 31–49. [10.1016/j.advengsoft.2018.03.012](https://doi.org/10.1016/j.advengsoft.2018.03.012).
21. Ziaei-Rad, V.; Shen, L.; Jiang, J.; Shen, Y. (2016). “Identifying the crack path for the phase field approach to fracture with non-maximum suppression”. *CMAME* 312, 304–321. [10.1016/j.cma.2016.08.025](https://doi.org/10.1016/j.cma.2016.08.025).
22. Yoshioka, K.; Naumov, D.; Kolditz, O. (2020). “On crack opening computation in variational phase-field models for fracture”. *CMAME* 369, 113210. [10.1016/j.cma.2020.113210](https://doi.org/10.1016/j.cma.2020.113210).
23. Lee, S.; Wheeler, M. F.; Wick, T. (2017). “Iterative coupling of flow, geomechanics and adaptive phase-field fracture including level-set crack width approaches”. *Journal of Computational and Applied Mathematics* 314, 40–60. [10.1016/j.cam.2016.10.022](https://doi.org/10.1016/j.cam.2016.10.022).
24. Molnár, G.; Doitrand, A.; Estevez, R.; Gravouil, A. (2020). “Toughness or strength? Regularization in phase-field fracture explained by the coupled criterion”. *TAFM* 109, 102736. [10.1016/j.tafmec.2020.102736](https://doi.org/10.1016/j.tafmec.2020.102736).
25. Doitrand, A.; Molnár, G.; Estevez, R.; Gravouil, A. (2023). “Strength-based regularization length in phase field fracture”. *TAFM* 124, 103728. [10.1016/j.tafmec.2022.103728](https://doi.org/10.1016/j.tafmec.2022.103728).
26. Giovanardi, B.; Scotti, A.; Formaggia, L. (2017). “A hybrid XFEM–Phase field (Xfield) method for crack propagation in brittle elastic materials”. *CMAME* 320, 396–420. [10.1016/j.cma.2017.03.039](https://doi.org/10.1016/j.cma.2017.03.039).
27. Muixí, A.; Marco, O.; Rodríguez-Ferran, A.; Fernández-Méndez, S. (2021; online 2020). “A combined XFEM phase-field computational model for crack growth without remeshing”. *Computational Mechanics* 67, 231–249. [10.1007/s00466-020-01929-8](https://doi.org/10.1007/s00466-020-01929-8).
28. Geelen, R. J. M.; Liu, Y.; Dolbow, J. E.; Rodríguez-Ferran, A. (2018). “An optimization-based phase-field method for continuous-discontinuous crack propagation”. *IJNME* 116, 1–20. [10.1002/nme.5911](https://doi.org/10.1002/nme.5911).
29. Patil, R. U.; Mishra, B. K.; Singh, I. V. (2019). “A multiscale framework based on phase field method and XFEM to simulate fracture in highly heterogeneous materials”. *TAFM* 100, 390–415. [10.1016/j.tafmec.2019.02.002](https://doi.org/10.1016/j.tafmec.2019.02.002).
30. Patil, R. U.; Mishra, B. K.; Singh, I. V. (2018). “An adaptive multiscale phase field method for brittle fracture”. *CMAME* 329, 254–288. [10.1016/j.cma.2017.09.021](https://doi.org/10.1016/j.cma.2017.09.021).
31. Wang, Y.; Waisman, H. (2016). “From diffuse damage to sharp cohesive cracks: A coupled XFEM framework for failure analysis of quasi-brittle materials”. *CMAME* 299, 57–89. [10.1016/j.cma.2015.10.019](https://doi.org/10.1016/j.cma.2015.10.019).
32. Doitrand, A.; Leguillon, D. (2018). “3D application of the coupled criterion to crack initiation prediction in epoxy/aluminum specimens under four point bending”. *International Journal of Solids and Structures* 143, 175–182. [10.1016/j.ijsolstr.2018.03.005](https://doi.org/10.1016/j.ijsolstr.2018.03.005).
33. Paggi, M.; Corrado, M.; Reinoso, J. (2018). “Fracture of solar-grade anisotropic polycrystalline Silicon: A combined phase field–cohesive zone model approach”. *CMAME* 330, 123–148. [10.1016/j.cma.2017.10.021](https://doi.org/10.1016/j.cma.2017.10.021).
34. Miehe, C.; Hofacker, M.; Welschinger, F. (2010). “A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits”. *CMAME* 199, 2765–2778. [10.1016/j.cma.2010.04.011](https://doi.org/10.1016/j.cma.2010.04.011).
35. Ambati, M.; Gerasimov, T.; De Lorenzis, L. (2015). “A review on phase-field models of brittle fracture and a new fast hybrid formulation”. *Computational Mechanics* 55, 383–405. [10.1007/s00466-014-1109-y](https://doi.org/10.1007/s00466-014-1109-y).
36. Bittencourt, T. N.; Wawrzynek, P. A.; Ingraffea, A. R.; Sousa, J. L. (1996). “Quasi-automatic simulation of crack propagation for 2D LEFM problems”. *Engineering Fracture Mechanics* 55, 321–334. [10.1016/0013-7944(95)00247-2](https://doi.org/10.1016/0013-7944(95)00247-2).
37. Winkler, B.; Hofstetter, G.; Niederwanger, G. (2001). “Experimental verification of a constitutive model for concrete cracking”. *Proceedings of the Institution of Mechanical Engineers, Part L* 215, 75–86. [10.1177/146442070121500202](https://doi.org/10.1177/146442070121500202).
38. Rahaman, M. M. (2022). “An open-source implementation of a phase-field model for brittle fracture using Gridap in Julia”. *Mathematics and Mechanics of Solids* 27, 2404–2427. [10.1177/10812865211071088](https://doi.org/10.1177/10812865211071088).
39. Asur Vijaya Kumar, P. K.; Dean, A.; Reinoso, J.; Lenarda, P.; Paggi, M. (2021). “Phase field modeling of fracture in Functionally Graded Materials: Γ-convergence and mechanical insight on the effect of grading”. *Thin-Walled Structures* 159, 107234. [10.1016/j.tws.2020.107234](https://doi.org/10.1016/j.tws.2020.107234).
40. Schalangen, E. (1993). “Experimental and numerical analysis of fracture process in concrete”. *Heron* 38, 1–17; referencia reproducida en [1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8070186/).
