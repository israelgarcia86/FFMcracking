# 11. Memoria y defensa

[← Índice del plan](README.md) · Anterior: [10 Referencias](10-referencias.md)

Desarrolla el hito H10 de [08](08-cronograma-hitos-y-riesgos.md), que hasta ahora era una línea vacía. Parte del planteamiento académico del apartado 10 de [00](00-contexto-y-alcance.md) y lo lleva hasta la memoria y la defensa.

**Todo este documento es una propuesta.** La normativa del máster sobre formato, extensión, idioma y plazos no se ha consultado: hay que leerla y acordar el resto con Israel. El documento no fija fechas ni extensión.

## 1. Qué contiene

| Apartado | Para qué |
|---|---|
| 2. Estructura de la memoria | Saber desde el principio a qué capítulo va cada resultado |
| 3. De cada entregable a su capítulo | Que ninguna tarea termine sin su tabla o su figura |
| 4. Convenciones | Que todas las figuras y tablas se parezcan aunque se hagan con meses de diferencia |
| 5. Tareas M-T1 a M-T4 | Cotejo de fuentes, paquete de reproducibilidad, redacción y defensa |
| 6. Preguntas previsibles del tribunal | Preparar las respuestas mientras se hace el trabajo, no después |

## 2. Estructura tentativa de la memoria

| Cap. | Título | Contenido | De dónde sale |
|---|---|---|---|
| 1 | Introducción y objetivos | Problema, preguntas, hipótesis, objetivos, aportaciones y estructura del documento | [00](00-contexto-y-alcance.md), apartado 10 |
| 2 | Estado del arte | Mecánica de la Fractura Finita y criterio acoplado. Implementaciones numéricas. Optimización de funciones no suaves. Crecimiento de grieta. *Phase field* | Dosieres R1 a R9 y los apartados de teoría de [03](03-fase1-optimizacion.md) a [06](06-fase4-phase-field.md), tras el cotejo de M-T1 |
| 3 | Marco teórico y numérico | Criterio acoplado. Energía liberada por reciprocidad. XFEM como corte sin cohesión. Dónde cae el mínimo. Modelo semianalítico | [01](01-fundamentos-comunes.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 4 | Arquitectura e implementación en FFMcracking | Punto de partida. Correcciones. Configuración y despachador. Grieta de varios tramos. Módulos nuevos. Pruebas | [02](02-arquitectura-y-configuracion.md), [02b](02b-fase0-correcciones.md) y los apartados de diseño de cada fase |
| 5 | Validación y resultados | Una sección por fase: 5.1 optimización, 5.2 generalización, 5.3 crecimiento, 5.4 trayectoria | Tareas de validación de cada fase y [07](07-validacion-y-pruebas.md) |
| 6 | Conclusiones y líneas futuras | Respuesta a cada pregunta. Hipótesis aceptadas, rechazadas, contrastadas sin resolución suficiente y no contrastadas, y objetivos cubiertos, cubiertos en parte y no abordados, con la matriz del apartado 10.6 de [00](00-contexto-y-alcance.md). Limitaciones. Trabajo futuro | Las cuatro fases |
| — | Anexos | A. Modelo semianalítico. B. Verificación numérica y convergencia de malla. C. Guía de uso y banderas. D. Valores de referencia y paquete de reproducibilidad | [Anexo A](anexos/A-benchmark-semianalitico.md), [07](07-validacion-y-pruebas.md), wiki |

Cada sección del capítulo 5 sigue el mismo orden: pregunta e hipótesis, método, verificación numérica, validación frente a referencias externas, discusión y límites.

Alternativa: un capítulo por fase en lugar de un capítulo 5 con cuatro secciones. Conviene si las cuatro fases llegan a su nivel Mínimo con resultados de peso parecido. Se decide con Israel al cerrar la Fase 2.

## 3. De cada entregable a su capítulo

| Entregable | Tarea | Sección | Figura o tabla prevista |
|---|---|---|---|
| Defectos corregidos y sus pruebas | F0-T1, F0-T4 | 4 | Tabla: defecto, efecto, corrección y prueba que lo cubre |
| Módulos, banderas y contratos | F1-T2, F1-T3 | 4 | Diagrama de módulos. Tabla de banderas |
| Perfil de tensiones, estrategia `'crossing'` y respaldo | F1-T4, F1-T5, F1-T6 | 4 | Diagrama de flujo de `'crossing'`. Tabla de los estados con los que termina una búsqueda |
| Núcleo robusto, grieta de varios tramos y tensiones sobre caminos generales | F2-T1, F2-T2, F2-T3 | 4 | Esquema de tramos consolidados y candidatos. Tabla de comprobaciones del núcleo |
| Estado de referencia con grieta | F3-T1 | 4 y 5.3 | Tabla de la prueba de aditividad. Figura del campo de tensiones junto a la punta |
| Entorno y vía de *phase field* | F4-T1 | 4 | Tabla de la vía elegida y de sus comprobaciones previas |
| Curvas $t_{SC}$ y $t_{EC}$ medidas en Abaqus, con el modelo semianalítico | F1-T1 | 5.1 | Figura de las curvas. Tabla de ruido, escalonado y resolución |
| Comparación de estrategias (`'crossing'` frente a `'bayesian'`): análisis, error y repetibilidad | F1-T7, F1-T10 | 5.1 | Tabla comparativa. Figura de convergencia |
| Estudio del gradiente | F1-T8 | 5.1 | Figura: $G$ estimada frente a la pendiente medida |
| Entalla en V e inicio con ángulo libre | F2-T4, F2-T7 | 5.2 | Tabla: predicción frente a lo publicado. Figura: carga frente al ángulo |
| Variantes del criterio tensional | F2-T5 | 5.2 | Tabla comparativa |
| Una grieta o dos | F2-T6 | 5.2 | Tabla de cargas por topología |
| Diagnóstico de estabilidad e historia carga–longitud | F3-T2, F3-T3, F3-T9 | 5.3 | Figura carga–longitud con la clase de cada avance |
| Límite de Griffith y viga doble en voladizo | F3-T5 | 5.3 | Figura con la referencia analítica |
| Regla de mínima energía y dirección de crecimiento | F3-T4, F3-T8 | 5.3 | Figura con las dos reglas de salto. Figura de la trayectoria |
| Comparación con XFEM-VCCT de Abaqus | F3-T6 | 5.3 | Figura con las dos curvas |
| Trayectorias: tensiones principales y *phase field* | F4-T2 a F4-T6 | 5.4 | Figura de trayectorias. Tabla de cargas por candidata |
| Sensibilidad a la longitud de regularización | F4-T7 | 5.4 | Figura y tabla de sensibilidad |
| Convergencia de malla con su índice (GCI) | F2-T7 (casos 2 y 3) ([07](07-validacion-y-pruebas.md), apartado 7.2) | Anexo B de la memoria | Tabla por magnitud: tres mallas, orden, extrapolación e índice (sólo si la incertidumbre de búsqueda es pequeña y hay régimen asintótico; si no, los tres valores sin GCI) |
| Modelo semianalítico | [Anexo A](anexos/A-benchmark-semianalitico.md) | 3 y anexo A de la memoria | Las cuatro figuras que ya existen |

La tabla cubre los entregables técnicos principales (34 de los 52 identificadores del plan). Los restantes se reparten así: `F0-T2` y `F0-T6` alimentan los anexos B y D; `F0-T3` (decisiones) va a metodología; las tareas de documentación (`F0-T5`, `F1-T11`, `F2-T12`, `F3-T10`, `F4-T9`) se recogen en el anexo C; las ampliaciones (`F2-T8` a `F2-T11`, `F3-T7`, `F4-T8`) sólo entran si se ejecutan; y `M-T1` a `M-T4` producen bibliografía, paquete de reproducibilidad, texto de la memoria y defensa. Las tareas de nivel Objetivo tienen su fila aunque puedan recortarse: F1-T8, F1-T9, F2-T5, F2-T6, F3-T4, F3-T6, F3-T8, F4-T6 y F4-T7. Si una se recorta, su fila pasa a la lista de limitaciones declaradas.

Regla: una tarea con resultado no se da por terminada sin su figura o su tabla y sin el script que la regenera. Está en la definición de terminado de [08](08-cronograma-hitos-y-riesgos.md).

## 4. Convenciones para figuras y tablas

Se fijan ahora y se aplican en los scripts, no a mano.

| Qué | Convención |
|---|---|
| Notación | La de [01](01-fundamentos-comunes.md): $t$, $l$, $RE$, $DE$, $G$, $G_{inc}$. Una tabla de equivalencias con la del artículo de [García y Mantič (2025)](10-referencias.md#garcia2025) al principio de la memoria |
| Unidades | Las del modelo bajo la convención consistente adoptada en [00](00-contexto-y-alcance.md) para el `.inp` sin unidades: mm, MPa, N ($G_c$ en N/mm). El factor de carga es adimensional: cada caso dice qué carga es $t=1$ |
| Separador decimal | Coma o punto: se decide una vez, con la normativa, y lo aplican los scripts |
| Cifras | Factores de carga con cuatro cifras significativas. Diferencias en porcentaje con una o dos |
| Colores y símbolos | Uno fijo para la tensión, otro para la energía y otro para el criterio acoplado. Líneas para modelos y puntos para Abaqus. Los mismos que ya usan las figuras de este plan |
| Origen de cada número | Toda cifra dice si viene de Abaqus, y de qué traza, del modelo semianalítico o de la literatura, y de qué página |
| Tipo de referencia | Cada tabla de comparación dice el tipo de referencia, el observable que se compara y si los datos sirvieron para ajustar parámetros o para contrastar la predicción. Con ensayos, la dispersión disponible ([07](07-validacion-y-pruebas.md), apartado 8) |
| Resultados no deterministas | Con semilla, y con la dispersión de varias ejecuciones si se comparan |
| Formato | Vectorial para la memoria. PNG para la wiki |
| Regeneración | Cada figura y cada tabla sale de un script que parte de una traza. No se retoca a mano |

## 5. Tareas

```mermaid
flowchart LR
    T3["M-T3<br/>Esqueleto y redacción continua"] --> T4["M-T4<br/>Defensa"]
    T1["M-T1<br/>Cotejo de fuentes"] --> T3
    T2["M-T2<br/>Paquete de reproducibilidad"] --> T3
    F["Cada hito H1 a H9"] -->|"resultado, traza y script"| T2
    F -->|"sección del capítulo 5"| T3
```

### M-T1. Cotejo de fuentes primarias

| | |
|---|---|
| **Para qué** | Que ningún valor ni fórmula de la memoria venga sólo de un dosier o de memoria. Ya ha pasado dos veces en el Anexo A: la fórmula del factor de intensidad de tensiones se apartaba hasta un 2.1 % de la tabla original, y a la corrección de ancho finito le faltaba un factor |
| **Pasos** | 1. Listar los valores y fórmulas de la literatura que el plan usa como referencia. La lista inicial está abajo. 2. Leer cada uno en la fuente original. 3. Anotar en el registro: fuente, qué se leyó, página o ecuación, valor y si coincide. En los ensayos, anotar además qué carga se mide, de iniciación o máxima, y cómo obtuvo la fuente las propiedades del material: medidas aparte o ajustadas a la misma serie. 4. Si no coincide, corregir el plan y los scripts. 5. Marcar en [10](10-referencias.md) las fuentes leídas completas |
| **Entregable** | Registro de cotejo y lista de referencias actualizada |
| **Aceptación** | Ninguna referencia de nivel N5 y ninguna cifra de la memoria sin su fila en el registro |
| **Cuándo** | Antes de usar cada valor: al preparar cada caso de validación, no al final |
| **Abaqus** | No |

Lista inicial. El estado es el del 8 de diciembre ([Anexo B](anexos/B-comprobaciones-7-diciembre.md) y [Anexo C](anexos/C-revisiones-8-diciembre.md)). Cada fila distingue la **lectura previa** (dosier, asistente o revisión de código) del **cotejo por el autor del TFM**, que es el que cierra la tarea antes de citar en la memoria.

| Fuente | Qué usa el plan | Dónde | Lectura previa / Cotejo por el autor |
|---|---|---|---|
| [Newman (1971)](10-referencias.md#newman1971) | Tablas I y VII: factor de intensidad de tensiones en placa infinita y en placa de ancho finito | [Anexo A](anexos/A-benchmark-semianalitico.md) | Lectura previa: ambas tablas leídas en el informe original (7 y 8 dic). Cotejo por el autor: pendiente |
| [Newman y Raju (1984)](10-referencias.md#newman1984) | Corrección de ancho finito de dos factores, ecuación 62, y su rango | [Anexo A](anexos/A-benchmark-semianalitico.md) | Lectura previa: ecuación y rango leídos en el informe original (8 dic). Cotejo por el autor: pendiente |
| [Pilkey (1997)](10-referencias.md#pilkey1997) y [Pilkey y Pilkey (2008)](10-referencias.md#pilkey2008) | Fórmula de Heywood (ec. 4.9–4.10 de la 2.ª ed.) y ajuste cúbico de Howland (3.ª ed.) | [Anexo A](anexos/A-benchmark-semianalitico.md); [04](04-fase2-generalizacion.md), caso 1 | Lectura previa: Heywood leído en PDF de la 2.ª ed. por un asistente; ajuste cúbico de la 3.ª ed. sólo vía fuente secundaria. Cotejo por el autor: pendiente (especialmente 3.ª ed.) |
| [Tada, Paris e Irwin (2000)](10-referencias.md#tada2000) | La fórmula que usaba la primera versión del Anexo A | [Anexo A](anexos/A-benchmark-semianalitico.md) | Lectura previa: sin leer (el plan ya no depende de ella). Cotejo por el autor: no requerido salvo cita |
| [Bowie (1956)](10-referencias.md#bowie1956) | Contraste de 1 grieta frente a 2 en el taladro (tabla de la fuente) | [Anexo A](anexos/A-benchmark-semianalitico.md); [04](04-fase2-generalizacion.md), apartado 4.3 | Lectura previa: tabla leída sólo mediante reproducción secundaria; PDF original no consultado. Cotejo por el autor: pendiente |
| [Schijve (1983)](10-referencias.md#schijve1983) | Tabla 1 (comparación 1 frente a 2 grietas en taladro) | [Anexo B](anexos/B-comprobaciones-7-diciembre.md), apartado B.4 | Lectura previa: Tabla 1 del informe de Delft consultada (7 dic). Cotejo por el autor: pendiente |
| [Leguillon (2002)](10-referencias.md#leguillon2002) | Notación (ec. 12 $-\delta W_p = k^2 K \ell^{2\lambda}d$, ec. 18 $l_0$, ec. 24 $s_\theta$, ec. 28), leyes de escala y datos de PMMA ($E=2.3$ GPa, $\nu=0.36$, $G_c=394$ J/m², $\sigma_c=124$ MPa; errata `12 MPa` en prosa HAL) | [04](04-fase2-generalizacion.md), apartado 3 y caso 3 | Lectura previa: PDF HAL completo leído por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| [Yosibash y coautores (2006)](10-referencias.md#yosibash2006) y [Seweryn y Łukaszewicz (2002)](10-referencias.md#seweryn2002) | 2150 N, 65° medidos; 2118 N, 65° predichos y $l_0=0.0205$ mm (Tabla 6 fila 2 de Yosibash); dimensiones de la probeta de PMMA (Seweryn y Łukaszewicz) | [04](04-fase2-generalizacion.md), caso 8 | Lectura previa: Yosibash leído completo por un asistente el 8 de diciembre; Seweryn y Łukaszewicz sin leer. Cotejo por el autor: pendiente (sobre todo dimensiones en Seweryn y Łukaszewicz) |
| [Leite (2021)](10-referencias.md#leite2021tesis) | Cargas de rotura y ajuste inverso: Tablas 4.21, 4.22 (48.39 MPa, 4 probetas de 4.25 mm) y 6.17 (46.0 MPa, 5 probetas), Figura 6.107 (tensión plana lineal, 150 MPa / 300 J/m²) | [04](04-fase2-generalizacion.md), caso 6 | Lectura previa: tablas 4.6, 4.17, 4.21, 4.22, 6.17, figura 6.107 y conclusiones leídas en la tesis el 8 de diciembre. Cotejo por el autor: pendiente |
| [Leite, Mantič y París (2021)](10-referencias.md#leite2021) | Versión publicada del caso anterior | [04](04-fase2-generalizacion.md), caso 6 | Lectura previa: sin leer. Cotejo por el autor: pendiente |
| [Sapora y coautores (2018)](10-referencias.md#sapora2018) y [Rosendahl y coautores (2017)](10-referencias.md#rosendahl2017) | Taladro a tracción (Sapora: ~3 % puntual, ~5.3 % en $R/l_{ch}\approx0.16$ promediado, SIFs de Tada, Paris e Irwin 1985, ensayos en deformación plana) y con flexión (Rosendahl) | [04](04-fase2-generalizacion.md), apartado 4.3 y caso 9 | Lectura previa: Sapora leído completo por un asistente; límites asintóticos y Tada/Newman/Bowie apoyan placa infinita ($K_I(1)\le K_I(2)$), no placa finita en desplazamiento (contrastada en F2-T6). Rosendahl sin acceso al texto completo. Cotejo por el autor: pendiente en ambos |
| [García, Mantič y Graciani (2015)](10-referencias.md#garcia2015debonds) | Diferencia $> 10\,\%$ entre uno y dos despegues fibra–matriz | [04](04-fase2-generalizacion.md), apartado 4.3 | Lectura previa: según dosier R5. Cotejo por el autor: pendiente |
| [Weißgraeber y coautores (2016)](10-referencias.md#weissgraeberfelger2016) | Solución del taladro elíptico | [04](04-fase2-generalizacion.md), caso 7 | Lectura previa: sin acceso al texto completo (sólo resumen). Cotejo por el autor: pendiente |
| [Cornetti y coautores (2006)](10-referencias.md#cornetti2006) | Criterio tensional promediado en flexión en tres puntos (hormigón de Karihaloo; no compara puntual frente a promediada en flexión) | [04](04-fase2-generalizacion.md), apartado 5 y caso 10 | Lectura previa: texto completo leído por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| [García, Mantič y Blázquez (2018)](10-referencias.md#garcia2018residual) | Criterio con tensiones residuales | [04](04-fase2-generalizacion.md), apartado 6.3 | Lectura previa: según dosier R6. Cotejo por el autor: pendiente |
| [Moré y Wild (2011)](10-referencias.md#more2011) y [Moré y Wild (2012)](10-referencias.md#more2012) | Paso de diferenciación y estimación del ruido computacional | [03](03-fase1-optimizacion.md), apartado 5 y F1-T8 | Lectura previa: según dosier R3. Cotejo por el autor: pendiente |
| [Doitrand, Martin y Leguillon (2020)](10-referencias.md#doitrand2020) | Barrido de longitudes con elementos finitos | [03](03-fase1-optimizacion.md), apartado 4.3 | Lectura previa: leído por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| [Martin y Carrère (2023)](10-referencias.md#martin2023) y [Jiménez-Alfaro y coautores (2026)](10-referencias.md#jimenezalfaro2026) | Leyes de efecto tamaño de 3 parámetros ($<1.5\,\%$ error en Tabla 1) y 60 casos independientes de `AbaFracCC` | [00](00-contexto-y-alcance.md); [03](03-fase1-optimizacion.md) | Lectura previa: ambos artículos y `FEMProc/steel0D1F.py` leídos completos (8 dic). Cotejo por el autor: pendiente |
| [Mantič (2014)](10-referencias.md#mantic2014) | Formulación original de PMTE-SC | [05](05-fase3-crecimiento-de-grieta.md), apartado 4.3 y F3-T4 | Lectura previa: según dosier R7. Cotejo por el autor: pendiente |
| [Griffith (1921)](10-referencias.md#griffith1921) | Grieta central: $G=\pi\sigma^2a/E'$ | [05](05-fase3-crecimiento-de-grieta.md), apartado 10 | Lectura previa: fórmula de manual; artículo leído por un asistente. Cotejo por el autor: pendiente |
| [Kanninen (1973)](10-referencias.md#kanninen1973) y el informe de Wang (1996) citado en el [Anexo B](anexos/B-comprobaciones-7-diciembre.md) | Viga doble en voladizo: $G=3Eh^3\delta^2/(16a^4)$ y corrección $a+0.64h$ (exacta bajo carga fija; primer orden en $h/a$ bajo apertura fija) | [05](05-fase3-crecimiento-de-grieta.md), apartado 10 | Lectura previa: Wang (1996) leído por un asistente; correcciones de Kanninen contrastadas en segundo orden. Cotejo por el autor: pendiente |
| [Erdogan y Sih (1963)](10-referencias.md#erdogan1963), [Nuismer (1975)](10-referencias.md#nuismer1975), [Amestoy y Leblond (1992)](10-referencias.md#amestoy1992) y [Hussain, Pu y Underwood (1974)](10-referencias.md#hussain1974) | Ángulos en modo II puro: MTS y MERR por continuidad de Nuismer ($\mp 70.53^\circ$), MERR exacta de grieta acodada ($75.6\text{–}77.4^\circ$; Hussain $75.2^\circ$) | [05](05-fase3-crecimiento-de-grieta.md), apartado 4.4 | Lectura previa: identidades de MTS/Nuismer comprobadas; valores exactos y Hussain leídos por un asistente. Cotejo por el autor: pendiente |
| [Ambikakumari y coautores (2023)](10-referencias.md#ambikakumari2023) | Geometría y propiedades del caso de circona | [05](05-fase3-crecimiento-de-grieta.md), apartado 10 | Lectura previa: artículo leído completo el 4 de diciembre. Cotejo por el autor: pendiente (repasar valores al preparar el caso) |
| [Pimentel y coautores (2025)](10-referencias.md#pimentel2025) | Uso del PMTE-SC con varias grietas | [05](05-fase3-crecimiento-de-grieta.md) | Lectura previa: artículo leído completo el 4 de diciembre. Cotejo por el autor: pendiente |
| [Bittencourt y coautores (1996)](10-referencias.md#bittencourt1996) | Geometría de la placa con taladros | [05](05-fase3-crecimiento-de-grieta.md), apartado 10 | Lectura previa: sin leer (recuperar geometría). Cotejo por el autor: pendiente |
| [Tanné y coautores (2018)](10-referencias.md#tanne2018) | Resistencias de AT1 y AT2, tenacidad numérica y convenio de $c_w$ (factor 4) | [06](06-fase4-phase-field.md) | Lectura previa: texto completo leído por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| [Bourdin, Francfort y Marigo (2008)](10-referencias.md#bourdin2008) | Convenio de la longitud de regularización | [06](06-fase4-phase-field.md), apartado 4.9 | Lectura previa: leído por un asistente. Cotejo por el autor: pendiente |
| [Ambati y coautores (2015)](10-referencias.md#ambati2015) | Caso de la entalla con taladro excéntrico: geometría, coordenadas y parámetros | [06](06-fase4-phase-field.md), apartado 10 | Lectura previa: PDF primario tras muro de pago; geometría y parámetros confirmados en reproducciones abiertas ([Navidtehrani y coautores, 2021](10-referencias.md#navidtehrani2021), manual COMSOL); $h$ y $\ell$ propios por cotejar. Cotejo por el autor: pendiente |
| [Navidtehrani y coautores (2021)](10-referencias.md#navidtehrani2021) | Advertencias en tensión plana sobre `UMATs.f` y `UMATg.f` (`KDriFor`, `KStiffMat`) | [06](06-fase4-phase-field.md), apartado 8.2 | Lectura previa: código fuente leído el 8 de diciembre en las dos rondas, con número de línea (no ejecutado). Cotejo por el autor: pendiente al validar F4-T3 |
| [Li y coautores (2019)](10-referencias.md#li2019), [Jiménez-Alfaro y coautores (2022)](10-referencias.md#jimenezalfaro2022) y [Doitrand y Molnár (2026)](10-referencias.md#doitrand2026) | Antecedentes de trayectorias + CC (daño no local + eliminación en Li 2019; perspectiva p. 560 en Jiménez-Alfaro 2022; zona de proceso en Doitrand y Molnár 2026) | [00](00-contexto-y-alcance.md), apartado 10.5; [06](06-fase4-phase-field.md), apartados 1 y 5.2 | Lectura previa: los tres artículos leídos completos por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| [Cavuoto y coautores (2022)](10-referencias.md#cavuoto2022) | Trayectorias de los ensayos de PMMA | [06](06-fase4-phase-field.md), apartado 10 | Lectura previa: según dosier R8. Cotejo por el autor: pendiente |
| [Roache (1994)](10-referencias.md#roache1994), [Roache (1997)](10-referencias.md#roache1997) y [Celik y coautores (2008)](10-referencias.md#celik2008) | Índice de convergencia de malla y sus factores de seguridad | [07](07-validacion-y-pruebas.md), apartado 7.2 | Lectura previa: del primero sólo resumen; los otros dos leídos en parte por un asistente (versión de política editorial ASME). Cotejo por el autor: pendiente |
| [Stern y coautores (2001)](10-referencias.md#stern2001) y [Eça y Hoekstra (2014)](10-referencias.md#eca2014) | Clasificación de la convergencia: monótona, oscilante o divergente | [07](07-validacion-y-pruebas.md), apartado 7.2 | Lectura previa: leídos por un asistente el 8 de diciembre. Cotejo por el autor: pendiente |
| Documentación de Abaqus | Los hechos que el plan toma de los manuales | [02b](02b-fase0-correcciones.md), [03](03-fase1-optimizacion.md), [04](04-fase2-generalizacion.md), [05](05-fase3-crecimiento-de-grieta.md), [07](07-validacion-y-pruebas.md) | Lectura previa: once en manuales 2025 (7 dic, [Anexo B](anexos/B-comprobaciones-7-diciembre.md)); los del [Anexo C](anexos/C-revisiones-8-diciembre.md) leídos por un asistente. Cotejo por el autor: repetir contra la versión instalada |
| [García y Mantič (2025)](10-referencias.md#garcia2025) | Planteamiento, notación y curva teórica de su figura 4 | [00](00-contexto-y-alcance.md), [03](03-fase1-optimizacion.md) | Lectura previa: artículo leído completo. Cotejo por el autor: pendiente de cierre final en memoria |

La lista crece con cada caso de validación. Los dosieres indican, fuente por fuente, si se leyó el texto, el resumen o sólo los metadatos.

### M-T2. Paquete de reproducibilidad

| | |
|---|---|
| **Para qué** | Que el tribunal, Israel o cualquier lector puedan regenerar cada tabla y cada figura de la memoria |
| **Pasos** | 1. Fijar la estructura del paquete con el primer resultado de la Fase 1. 2. Con cada resultado que entre en la memoria: guardar el identificador único de ejecución, la revisión exacta limpia (o revisión base + parche completo + archivos adicionales), la traza (`ffm-trace.json`, definida en el Subesquema 2H de [02](02-arquitectura-y-configuracion.md#caché-y-traza)), la semilla o estado inicial del generador aleatorio, las huellas de `.inp` y de todos los `*INCLUDE`, y el script de su figura o tabla. 3. Exportar en archivo hermano (`sweep-fields.json` o equivalente) el perfil de tensiones con sus abscisas, paso, frame y huella, y para campos/geometrías los nodos, conectividad, campo y trayectoria. 4. Anotar el entorno de cada ejecución. 5. Al cerrar: fijar la revisión del código que cita la memoria y regenerar todo desde una copia limpia |
| **Entregable** | El paquete y un párrafo en la memoria que dice dónde está y cómo se usa |
| **Aceptación** | En una copia limpia, un solo comando regenera todas las tablas y figuras a partir de las trazas y de los datos exportados, sin Abaqus; con traza + perfil + estado RNG se repiten offline las decisiones del optimizador. Cada figura indica su script, ID de ejecución y datos. La memoria cita la revisión exacta |
| **Cuándo** | Desde la Fase 1, resultado a resultado |
| **Abaqus** | No para regenerar las figuras ni repetir decisiones offline. Sí para repetir los análisis FE |

Contenido propuesto:

```text
reproducibilidad/
  README.md        cómo regenerar todo; qué necesita Abaqus y qué no
  entorno.md       versión de Abaqus, de su Python y de numpy; sistema operativo
  codigo.txt       revisión exacta (o revisión base + parche y archivos adicionales)
  regenerar.py     lanza todos los scripts de figuras/ y deja el resultado en salida/
  casos/<caso>/    archivo .inp, *INCLUDEs con huellas, ficha (ID único, RNG) y traza ffm-trace.json
  datos/<caso>/    perfil de tensiones (abscisas, paso, frame, huella) y datos de campo exportados
  figuras/         un script por figura o tabla, que parte de las trazas y de los datos exportados
  salida/          figuras y tablas regeneradas
```

Los datos exportados van en texto, CSV o JSON, y cada archivo enlaza por identificador único de ejecución con el ODB, el paso, el frame y la traza. La ficha de cada ejecución es la del apartado 10 de [07](07-validacion-y-pruebas.md).

Tres niveles de reproducción:

- **Regeneración de figuras y tablas (sin Abaqus).** Los scripts regeneran las figuras y las tablas a partir de las trazas y de los datos de campo exportados. Es lo que se exige.
- **Repetición de decisiones del optimizador (sin Abaqus).** Con la traza, el perfil de tensiones exportado y la semilla o estado inicial del generador aleatorio se reproducen fuera de Abaqus las decisiones y cotas del optimizador.
- **Repetición del cálculo FE (con Abaqus).** Los mismos casos se vuelven a resolver y se comparan las trazas. Las estrategias deterministas deben dar lo mismo; la bayesiana, con su semilla o estado RNG.

Qué no entra: los ODB, que son grandes y se regeneran, y el código de terceros, del que se anota el enlace y la versión. De cada ODB se guarda sólo lo que usa alguna figura.

Dónde vive el paquete, dentro del repositorio o junto a la memoria, lo deciden Manuel e Israel.

### M-T3. Esqueleto y redacción continua

| | |
|---|---|
| **Para qué** | Que la memoria crezca con el trabajo y no se escriba entera al final |
| **Pasos** | 1. Acordar con Israel el planteamiento del apartado 10 de [00](00-contexto-y-alcance.md) y la estructura del apartado 2. 2. Consultar la normativa del máster. 3. Crear el esqueleto con las convenciones del apartado 4. 4. Al cerrar cada hito, escribir su sección con el orden fijo: pregunta, método, verificación, validación y límites. 5. Mantener una lista de limitaciones declaradas, que alimenta el capítulo de conclusiones y el apartado 6 |
| **Entregable** | Borrador de la memoria que avanza con los hitos |
| **Aceptación** | Al cerrar un hito existe su sección, con sus figuras regenerables y sus fuentes cotejadas |
| **Cuándo** | El esqueleto, tras acordar el planteamiento. Cada sección, al cerrar su hito |
| **Abaqus** | No |

### M-T4. Defensa

| | |
|---|---|
| **Para qué** | Llegar a la defensa con las preguntas difíciles ya respondidas |
| **Pasos** | 1. Guion con una idea y una figura por bloque. 2. Elegir una figura clave por fase. 3. Mantener al día la tabla del apartado 6 con la respuesta y la evidencia de cada pregunta. 4. Ensayo con Israel |
| **Entregable** | Presentación y tabla de preguntas con sus respuestas |
| **Aceptación** | Cada pregunta del apartado 6 tiene una respuesta apoyada en un resultado o en una limitación declarada en la memoria |
| **Cuándo** | La tabla, desde ahora. La presentación, con la memoria cerrada |
| **Abaqus** | No |

Guion tentativo. La duración la fija la normativa:

| Bloque | Idea | Figura |
|---|---|---|
| 1. Problema | El criterio acoplado predice la iniciación, pero buscar la grieta crítica es caro y hay que darle la forma | El pico del criterio acoplado en la placa con taladro |
| 2. Punto de partida y objetivos | Qué hacía FFMcracking y qué se propone | Diagrama del flujo actual y del nuevo |
| 3. Optimización | La estructura del problema lo convierte en buscar una raíz | Curvas medidas y convergencia frente a la bayesiana |
| 4. Generalización | Otra geometría, otro ángulo, mismo método | Entalla en V: predicción frente a lo publicado |
| 5. Crecimiento | El mismo criterio sobre una grieta que ya existe | Historia carga–longitud |
| 6. Trayectoria | *Phase field* propone, el criterio acoplado decide | Trayectoria y sensibilidad |
| 7. Límites y conclusiones | Qué no se puede afirmar y qué queda por hacer | Tabla de hipótesis: aceptadas, rechazadas, contrastadas sin resolución suficiente y no contrastadas |

## 6. Preguntas previsibles del tribunal

| # | Pregunta | Respuesta que el plan permite dar | Con qué se sostiene |
|---|---|---|---|
| 1 | La grieta XFEM no tiene enriquecimiento de punta. ¿Es fiable la energía? | La energía liberada es una diferencia global, calculada en el contorno; no usa el campo junto a la punta. Lo que se puede perder es resolución en la longitud, si la grieta que ve el modelo termina en un borde de elemento. Se mide, se acota con un margen de ruido y se estudia con una familia de mallas | F1-T1, [07](07-validacion-y-pruebas.md) apartado 7.2, [Anexo B](anexos/B-comprobaciones-7-diciembre.md) |
| 2 | ¿Y las tensiones junto a esa punta, en el crecimiento? | No son singulares y son ruidosas. Se excluyen los elementos contiguos a la punta, se fija un incremento mínimo y se exige una malla fina frente a $l_{ch}/(2\pi)$ | [05](05-fase3-crecimiento-de-grieta.md) apartado 4.2, F3-T1 |
| 3 | Tras el salto el crecimiento es inestable. ¿Qué vale un cálculo cuasiestático? | Es una limitación declarada. La carga de iniciación no depende de ella. Del tramo inestable se informa el candidato cuasiestático de parada y una cota superior, no una predicción dinámica | [05](05-fase3-crecimiento-de-grieta.md) apartado 4.1 |
| 4 | En *phase field* la longitud de regularización fija la resistencia. ¿No es arbitrario el resultado? | *Phase field* sólo propone la forma. La carga la da el criterio acoplado, con resistencia y tenacidad independientes. La sensibilidad a esa longitud se estudia y se informa. Si F4-T7 se recorta, queda como limitación declarada y sólo se informa la longitud usada | [06](06-fase4-phase-field.md) apartados 4.6 y 4.7, F4-T7 |
| 5 | El mínimo sobre una familia propuesta es sólo una cota superior | Sí, y se dice. Por eso las candidatas rectas se añaden siempre y se compara con la trayectoria de las tensiones principales | [06](06-fase4-phase-field.md) apartado 5.3 |
| 6 | ¿Cómo sabe que la estrategia nueva no se deja el mínimo? | Sus hipótesis son explícitas: criterio tensional no decreciente y un solo cruce en el tramo del barrido. Informa dos cotas que no dependen de la segunda. Si la energía liberada no decrece con la longitud, hay una tercera que cubre todo el intervalo y que se puede cerrar gastando más análisis. Hay casos de prueba en los que un valle entre dos puntos pasa inadvertido, y se muestran | [03](03-fase1-optimizacion.md) apartado 7, [Anexo A](anexos/A-benchmark-semianalitico.md) apartado A.7 |
| 7 | ¿Por qué no un método de gradiente, que es lo que pedía la hoja de ruta? | En el caso de cruce suele haber un punto no derivable; no se presupone que todo mínimo sea un cruce (un valle energético puede ser suave). El gradiente físico existe, pero en el modelo 2D con XFEM no se obtiene directamente. Se estudia y se usa sólo si coincide con la pendiente medida. Si F1-T8 se recorta, queda el análisis del apartado 5 de 03 y se declara que la comparación no se ha medido | [03](03-fase1-optimizacion.md) apartado 5, F1-T8 |
| 8 | ¿Qué se ha validado con ensayos? | No hay ensayos propios. Se compara con ensayos publicados, diciendo en cada caso qué carga se compara y si esos datos sirvieron para ajustar las propiedades. Reproducir el mínimo del propio modelo es verificación, no validación. Una diferencia con un ensayo no es por sí sola un error del código. Si no hubo ensayo independiente comparable, la respuesta es «no se realizó validación experimental independiente» | [07](07-validacion-y-pruebas.md) apartado 8 |
| 9 | ¿Hasta dónde es fiable el modelo semianalítico? | A igual longitud, el $t_{CC}$ del modelo difiere del observado en Abaqus entre un 0.35 % y un 0.40 % en tres puntos. Sólo en $L=3.5$ se comprobó directamente qué rama manda: la tensional difiere un 0.35 % y la comparación condicionada de $RE$ (sin energía artificial), un 0.78 %. Es un banco de pruebas, no una validación | [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 10 | El modelo de media placa representa dos grietas. ¿Y si sale una sola? | Se declara cuántas grietas representa cada modelo y se comparan las dos topologías. Si F2-T6 se recorta, se cita lo publicado para el taladro a tracción, donde el par simétrico necesita la carga menor por pocos puntos porcentuales, y se declara que no se ha comprobado aquí | [04](04-fase2-generalizacion.md) apartado 4.3, F2-T6 |
| 11 | ¿Depende el resultado de la malla? | En **F2-T7 (casos 2 y 3)** se calcula el índice de convergencia GCI de la carga crítica con tres mallas cuando la incertidumbre de búsqueda es pequeña frente a las diferencias entre mallas y se observa régimen asintótico (si no, se publican los tres valores y sus resoluciones sin GCI). De la longitud crítica sólo se informa cuánto cambia, porque con XFEM lo hace a saltos. Si no se consigue la familia de mallas del modelo original, se genera una con un script | [07](07-validacion-y-pruebas.md) apartado 7.2 |
| 12 | ¿Qué es suyo y qué estaba hecho? | La tabla de aportaciones separa el punto de partida de lo nuevo, y lo metodológico de la ingeniería de software | [00](00-contexto-y-alcance.md) apartado 10.5 |
| 13 | ¿Puede repetirse un resultado? | Sí: cada figura tiene su script y sus datos, traza o campo exportado, y la memoria cita la revisión del código | M-T2 |
| 14 | El modelo es elástico lineal y sin contacto. ¿Y si las caras de la grieta se cierran? | Las hipótesis se comprueban al empezar: paso estático lineal, sin contacto y material elástico. El criterio puntual rechaza un camino que entra en compresión; el promediado y el combinado pueden admitirlo, y en ese caso se registra el aviso y la política de rechazo. Comprobar que no hay contacto en el modelo no demuestra apertura: sin contacto no se da por física la energía de una candidata cuyas caras se cierran, y el hueco romboidal a compresión queda como ampliación | [04](04-fase2-generalizacion.md) apartado 5, F2-T1, F2-T5 |
| 15 | ¿Por qué XFEM sin funciones de punta y no una malla conforme con liberación de nodos, como en otro código del grupo? | XFEM no obliga a la grieta a seguir las aristas de la malla: admite cualquier dirección y cualquier longitud sin remallar, que es lo que piden la búsqueda del ángulo y las trayectorias curvas. El precio es la resolución en longitud. Se distinguen dos referencias conformes: la integral $J$ para $G$ (F3-T2, apartado 7.3 de [05](05-fase3-crecimiento-de-grieta.md)) y la liberación de nodos para $RE(l)$ (decisión D3, pendiente de acuerdo); se indica cuál se ejecutó y cuál quedó pendiente | [03](03-fase1-optimizacion.md) apartado 4.3, [05](05-fase3-crecimiento-de-grieta.md) apartado 7.3, decisión D3 |
| 16 | *Phase field* describe una propagación continua y el criterio acoplado un salto. ¿Por qué iba a valer la trayectoria de uno para el otro? | No tiene por qué, y no se supone. La trayectoria de *phase field* es una candidata más: se evalúa sobre sus prefijos junto a las rectas y el criterio elige. Si no mejora a las rectas, se dice. Que la banda incluya propagación posterior al inicio es un riesgo declarado. Con sólo H8 (si se recorta el Objetivo de la Fase 4), se informa la dirección inicial de *phase field* con candidata recta y la trayectoria de tensiones principales, no los prefijos curvos | [06](06-fase4-phase-field.md) apartados 5.3 y 6, F4-T5, F4-T6 |
| 17 | Los elementos son de integración reducida. ¿Cuánto pesa la energía artificial? | La energía liberada se calcula en el contorno, con la reciprocidad de Betti, y se contrasta con la diferencia de energías de los dos análisis, que debe incluir la artificial. Ese cambio está pendiente de leer en los ODB del ejemplo. Mientras tanto, la comparación con la energía de deformación se da como condicionada | [07](07-validacion-y-pruebas.md) apartado 7.1, F1-T1 |
| 18 | Con el punto de inicio y el ángulo como incógnitas, ¿cómo sabe que no se queda en un mínimo local? | No hay garantía, y se dice. El criterio tensional sale de un solo análisis y descarta candidatas sin resolverlas. La búsqueda del ángulo parte de una malla gruesa de ángulos, y los dos casos de prueba tienen la respuesta conocida por simetría. Con tres parámetros a la vez el resultado es el mejor punto evaluado | [04](04-fase2-generalizacion.md) apartado 9.3, F2-T4 |

La tabla se revisa al cerrar cada hito: se añaden las preguntas que hayan surgido en las revisiones de Israel. Las respuestas que se apoyan en una tarea de nivel Objetivo (las 4, 7, 8, 10 y 16) dicen qué queda si esa tarea se recorta ([08](08-cronograma-hitos-y-riesgos.md), apartado 7).

## 7. Preguntas para Israel

1. ¿Le parecen adecuados el planteamiento del apartado 10 de [00](00-contexto-y-alcance.md) y la estructura de capítulos?
2. ¿Qué aportaciones considera defendibles como novedad, en particular AP1, AP2 y AP3?
3. ¿Dónde debe vivir el paquete de reproducibilidad?
4. ¿Hay que declarar en la memoria el uso de asistentes de programación, y cómo? El repositorio se desarrolla con ellos y `AGENTS.md` lo documenta.
5. ¿Qué exige la normativa del máster sobre formato, extensión e idioma? Hay que consultarla.
