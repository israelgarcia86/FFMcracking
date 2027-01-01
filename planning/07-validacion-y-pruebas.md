# 07. Validación y pruebas

[← Índice del plan](README.md) · Anterior: [06 Fase 4](06-fase4-phase-field.md) · Siguiente: [08 Cronograma →](08-cronograma-hitos-y-riesgos.md)

Cómo se comprueba cada resultado, contra qué referencia y quién lo lanza. Los criterios concretos de cada tarea están en el documento de su fase. Aquí se fija el esquema común.

## 1. Reglas

1. **Las pruebas las lanza Manuel.** Es la regla 2 de `AGENTS.md`. Un asistente de programación prepara las pruebas y escribe el comando, pero no ejecuta pruebas, ejemplos ni análisis de Abaqus salvo petición expresa.
2. **Ningún número sin referencia.** Cada resultado se compara con una referencia de los apartados 3 u 8 adecuada al observable.
3. **Cada tarea declara** el comando, la referencia y la tolerancia.
4. **Las tolerancias de este plan son propuestas.** Se fijan con Israel cuando F0-T2 haya medido el tiempo por análisis y F1-T1 el ruido de la función objetivo.
5. **Primero lo barato.** Una idea se prueba sin Abaqus antes de gastar análisis.

## 2. Niveles de comprobación

```mermaid
flowchart TD
    N1["N1 · Pruebas unitarias sin Abaqus<br/>dobles de los módulos de Abaqus"] --> N2
    N2["N2 · Bancos sin Abaqus<br/>modelo semianalítico y repetición de trazas"] --> N3
    N3["N3 · Regresión en Abaqus<br/>ejemplos con valores de referencia"] --> N4
    N4["N4 · Verificación numérica<br/>invariantes, comparación con el barrido y malla"] --> N5
    N5["N5 · Comparación externa<br/>soluciones analíticas, otros cálculos y ensayos"]
```

| Nivel | Qué detecta | Licencia de Abaqus | Coste | Cuándo |
|---|---|---|---|---|
| N1 | Errores de lógica, de compatibilidad y de contrato entre módulos | No | Segundos | En cada pull request |
| N2 | Optimizadores que no convergen, gastan de más o no son reproducibles | No | Segundos | En cada cambio de estrategia |
| N3 | Regresiones en los ejemplos | Sí | Se suman por ejecución el modelo intacto, los cortes del ejemplo fijo, los de cada estrategia y los de su respaldo | En cada pull request que toque `src/` |
| N4 | Invariantes, errores de formulación, búsqueda y convergencia de malla | Según el motor | Depende de las mallas, candidatos y controles | Al cambiar la formulación, la estrategia o el modelo |
| N5 | Acuerdo con una referencia externa identificada. La validación física requiere un ensayo independiente comparable | Según el motor | Depende del caso y de la referencia | Cuando se compara con una solución analítica, otro cálculo o un ensayo |

El tiempo de un análisis no se conoce todavía. Se mide en F0-T2 y con él se convierten estos costes en horas.

## 3. Valores de referencia

Hay dos clases de valores, y no sirven para lo mismo.

**Referencias deterministas.** Repetir el cálculo debe dar el mismo número.

| Caso | Valor | Origen | Uso |
|---|---|---|---|
| Ejemplo 1, grieta fija de longitud 3.5 | `3.9020145683789984` | `AGENTS.md`, sección 12, ejecución del 21/11. Repetido idéntico el 4/12 con el código del commit retirado `66ec51b` | Regresión |
| Ejemplo 1 con el desplazamiento impuesto duplicado | `1.9510072841894992` | Commit retirado `66ec51b`, que lo documentaba en su `AGENTS.md`. En una carpeta limpia, `main` debe dar lo mismo | Proporcionalidad: la mitad exacta |
| Ejemplo 1, las dos ramas por separado | $t_{SC}=$ `3.9020145683789984`: manda la tensión. $DE=$ `1.3999981880187988`. Por diferencia de `ALLSE`, $RE=0.130498$ y $t_{EC}=3.2754$ | Leído el 7/12 de los ODB del ejemplo 1 ([Anexo B](anexos/B-comprobaciones-7-diciembre.md)) | Referencia de cada rama en $L=3.5$. La energética no sale del cálculo de Betti y está condicionada: no se ha leído la energía artificial `ALLAE` (apartado 7.1) |
| Energía de deformación `ALLSE` del ejemplo 1 | Sin grieta, `0.8646920919418335`. Con grieta de 3.5, `0.7341938018798828` | Mismo origen. Salida de historia, en precisión simple | Comprobación de la energía por dos vías |
| Ejemplo 2, barrido de F1-T1 | Por determinar. Tres resultados separados: el cruce, el menor $t_{CC}$ observado en todo el barrido y el tramo que cubre la cota de `'crossing'` | F1-T1 | Referencia de la Fase 1: el menor valor observado. Es una cota superior del mínimo continuo |
| Modelo semianalítico | Mínimo de 3.7529 en $l=2.018$; $t_{CC}(3.5)=3.9157$ | [Anexo A](anexos/A-benchmark-semianalitico.md) | Banco de optimizadores y referencia aproximada. Su rama energética sólo está contrastada con Abaqus en $L=3.5$ |

**Observaciones que no se pueden reproducir.** Salen del optimizador actual, que sortea sin semilla.

| Caso | Valor | Origen | Uso |
|---|---|---|---|
| Ejemplo 2, ejecución del 21/11 | `3.74112289746173` en `L = 2.0303030303030307` | `AGENTS.md`, sección 12 | Cota superior observada del mínimo. No es un valor de regresión |
| Ejemplo 2, ejecución del 4/12 | `3.768753961923839` en `L = 2.178787878787879` | Commit retirado `66ec51b`, que lo documentaba en su `AGENTS.md` | Segunda cota superior observada, más débil que la del 21/11 |

Sobre el ejemplo 2:

- El resultado cambia con la semilla. Las dos ejecuciones documentadas difieren un 0.7 %. La cota superior que aporta la mejor es el valor observado completo, `3.74112289746173`.
- `bayesian_optimization` sortea con el generador global de `random`. La estrategia `'bayesian'` puede fijar la semilla de ese generador justo antes de llamarla, sin modificar la función, cuando `RANDOM_SEED` no es `None`. Antes guarda el estado del generador con `random.getstate()` y al terminar lo repone con `random.setstate()`, también si hay un error: así no altera el generador de la sesión de Abaqus/CAE. Con `None` se comporta como hoy.
- El menor $t_{CC}$ observado en el barrido F1-T1 es una cota superior. Un candidato de menor carga lo mejora. Coincidir con el barrido puede dejar sin detectar un valle entre dos muestras. Para HI1 se comparan los costes a una calidad observada común, con semillas, política de caché y tratamiento de las ejecuciones que no la alcanzan fijados de antemano. Cada brecha se contrasta en su tramo. Sólo una cota global cerrada a la tolerancia certifica el mínimo dentro de esa tolerancia.
- Comparar análisis exige las mismas condiciones. La ejecución de referencia hizo 15 peticiones en 11 longitudes distintas: con caché habría lanzado 11 análisis. El ahorro del algoritmo y el de la caché se informan por separado.

Sobre el ejemplo 1: en $L=3.5$ manda el criterio tensional. Se comprobó el 7 de diciembre: el factor tensional leído del ODB es exactamente el valor de referencia, y supera en un 19 % al energético obtenido con `ALLSE`. Ese valor comprueba, por tanto, la extracción de tensiones y no la energía. Conviene añadir una referencia en una longitud donde mande la energía en cuanto F1-T1 la proporcione.

## 4. N1 · Pruebas unitarias sin Abaqus

### Cómo se lanzan

Hoy el repositorio no tiene pruebas automáticas: `test/` sólo contiene un README vacío. El commit retirado `66ec51b` traía `test/test_ffmcracking.py`, que sustituye los módulos de Abaqus por dobles vacíos, y documentaba este comando. Se lanza desde la raíz del repositorio, con el Python de Abaqus, que trae `numpy` y no consume licencia:

```text
abaqus python -m unittest discover -s test -v
```

Las pruebas vuelven con F0-T1. Las de las fases siguientes usan el mismo comando y la misma técnica de dobles.

Requisito para el código nuevo: las mismas pruebas deben pasar con un Python 3 corriente que tenga `numpy`. Así se pueden lanzar también fuera de Abaqus, y sin licencia si caduca ([02b](02b-fase0-correcciones.md)).

Los dobles de los módulos de Abaqus se escriben a mano. No se usa `unittest.mock`: no forma parte de la biblioteca estándar de Python 2.7, el de Abaqus 2023 y anteriores, y la sesión del 4 de diciembre anotó que tampoco estaba disponible en el Python de Abaqus con el que trabajó.

**Cómo se importa el código sin Abaqus.** `FFMcracking.py` y `modVisualization.py` importan los módulos de Abaqus al cargarse y usan una veintena de sus nombres. Con un Python corriente no se pueden importar tal cual. Se usan las dos soluciones a la vez: un módulo de apoyo de las pruebas registra los dobles antes de importar esos dos archivos, y la lógica que no necesita Abaqus, la configuración, la optimización, los criterios y la geometría, vive en módulos que no lo importan.

**Alcance de los dobles.** Un doble estricto puede exigir una secuencia de malla al construir `Region` o que el lector seleccione `data` o `dataDouble` según la precisión declarada. N3 y N4 contrastan esos contratos con las versiones reales de Abaqus y comprueban el signo de `NFORC`, el estado del visor, los bloqueos, la finalización del análisis y la posición efectiva de la punta. Para importar `modVisualization` fuera de CAE hacen falta además `session`, sus constantes importadas, `visualization` y `xyPlot`. Ejecutar N1 con Python 3 cubre sólo ese intérprete.

### Archivos previstos

| Archivo | Módulo | Qué comprueba | Fase |
|---|---|---|---|
| `test_ffmcracking.py` | `FFMcracking` | Criterio tensional, dominio XFEM, caché del modelo sin grieta, rutas. Nodos de contorno con etiquetas repetidas entre instancias, en los dos órdenes. Lectura de `NFORC` en un nodo con carga y desplazamiento impuesto | En el commit retirado. Vuelve con F0-T1; las pruebas de los nodos y de `NFORC` llegan con F0-T4 |
| `test_config.py` | `modConfig` | Bandera desconocida, valor no admitido, instantánea sin estado global, volcado a diccionario. Una constante auxiliar en mayúsculas no pasa a ser bandera. Escalares de `numpy` admitidos como números y guardados como números de Python: el volcado se escribe en JSON estricto. Una configuración ya construida no se puede modificar | 1 |
| `test_scalar.py` | Rutinas escalares | Raíces y mínimos conocidos, garantía de intervalo, respeto del presupuesto | 1 |
| `test_optimization.py` | `minimize_cc` y estrategias | Escenarios A, B y C, energía en escalera y en diente de sierra, valores infinitos, entradas no válidas, respaldo, caché, traza, equivalencia de `'bayesian'` con la llamada actual, generador aleatorio global intacto al terminar. Los casos que añadió la revisión del 8 de diciembre: raíz en el extremo del intervalo, cruces entre puntos del barrido, valle que no gana al cruce, cotas con su tramo y cota por celdas | 1 |
| `test_stress_profile.py` | Perfil de tensiones | Monotonía, entrada en compresión localizada dentro del tramo, mínimo tomado después de interpolar, coincidencia con la función actual | 1 y 2 |
| `test_crack_geometry.py` | `FFM_Crack`, `modCrackGeometry` | Constructor de dos puntos, longitudes, tramos colineales, familias y sus límites | 2 |
| `test_criteria.py` | `modCriteria` | Variantes sobre perfiles sintéticos; relación teórica entre promediada y puntual | 2 |
| `test_energy.py` | Energías liberada y disipada | Espesor y signo. Energía disipada sólo de los tramos candidatos; grieta con dos puntas | 2 |
| `test_growth.py` | `modGrowth` | Bucle con un objetivo analítico: tramo estable, tramo inestable, parada y registro. Salto que alcanza el límite superior del incremento | 3 |
| `test_path_extraction.py` | `modPhaseField` | Cresta de un campo sintético, simplificación, longitud de arco, trayectoria en el campo de Kirsch. Bifurcación, ramas simétricas y banda interior | 4 |

Dos pruebas que conviene tener desde el principio:

- **Equivalencia de `'bayesian'`.** Sin perfil ni recorte, una llamada directa y otra a `minimize_cc` con la misma semilla deben pedir las mismas longitudes en el mismo orden. Si se recorta una zona por el criterio tensional, ambas llamadas se comparan sobre el mismo intervalo ya recortado.
- **Relación entre criterios.** Para un perfil $\sigma=K\,x^{\lambda-1}$, la media en $[0,l]$ es $1/\lambda$ veces el valor en $l$. El factor promediado debe ser $\lambda$ veces el puntual. Es la relación del apartado 5 de la [Fase 2](04-fase2-generalizacion.md).

### Compatibilidad con Python 2.7

Abaqus 2024 trae Python 3.10. Con él no se comprueba la compatibilidad con Abaqus 2020–2023.

| Opción | Qué cubre | Coste |
|---|---|---|
| Lista de comprobación de [02](02-arquitectura-y-configuracion.md) en la revisión | Sintaxis y biblioteca estándar, a ojo | Ninguno |
| Python 2.7 independiente con `numpy` 1.16 para lanzar N1 | Sintaxis, biblioteca estándar y `numpy` antiguo | Instalar un entorno aparte |
| Lanzar N1 y los ejemplos en un Abaqus anterior a 2024 | Todo | Depende de que alguien lo tenga instalado |

Propuesta: la primera siempre y la segunda en cuanto haya código nuevo. La tercera se pregunta a Israel.

## 5. N2 · Bancos sin Abaqus

| Banco | Qué es | Para qué |
|---|---|---|
| Modelo semianalítico | La clase `PlacaConTaladro` del [Anexo A](anexos/A-benchmark-semianalitico.md), con `t_sc`, `t_ec` y `t_cc` | Escenario A realista. Comparar estrategias contando evaluaciones |
| Funciones sintéticas | Mínimo energético interior, varios mínimos, energía escalonada, valores infinitos, ruido con semilla | Escenarios B y C y casos límite |
| Función sintética de dos parámetros | $t_{SC}$ y $t_{EC}$ analíticos en ángulo y longitud, con el mínimo conocido | Probar `'nested'` sin Abaqus: tolerancia exterior, poda entre ángulos y presupuesto común |
| Repetición de trazas | Objetivo que devuelve lo guardado en un `ffm-trace.json` | Reproducir una ejecución real sin Abaqus |
| Banco interpolado | Otra función: interpola por separado la energía liberada, la disipada y la tensión de una traza, y recompone el criterio | Probar la lógica de un optimizador en longitudes que no se midieron |
| Prototipo de `'crossing'` | `anexos/prototipo_crossing.py`: el pseudocódigo de la Fase 1 ejercitado sobre el modelo, sobre trece grupos de casos sintéticos y sobre la cota por celdas | Ya existe. Sus casos son el punto de partida de las pruebas unitarias de F1-T5 |

Repetir una traza y optimizar una interpolación son dos experimentos distintos, y cada tabla dice cuál es:

- **La repetición es exacta** con las mismas longitudes, el mismo modelo, la misma malla y el mismo criterio tensional. Si cambian `STRESS_CRITERION`, `PATH_POINTS` o la malla, hay que grabar otra traza. Si se le pide una longitud que no está, falla: no inventa.
- Para repetir además las decisiones de una estrategia aleatoria hace falta la semilla, o el estado inicial del generador, y el perfil de tensiones.
- **El banco interpolado** alisa el ruido real. Interpola las magnitudes primitivas, no el criterio ya compuesto, y no interpola a través de un fallo. Sirve para probar la lógica del optimizador, no para afirmar qué pasaría en Abaqus, y sus puntos no se presentan como análisis.
- El barrido denso de F1-T1 reduce ese problema, pero no lo elimina.

La versión del modelo semianalítico que usen las pruebas no debe depender de `matplotlib`. Es parte de F1-T5.

## 6. N3 · Regresión en Abaqus

### Protocolo de ejecución

1. Conectar la VPN si la licencia lo requiere. Comprobar que sigue vigente: caduca hacia el 16 de diciembre de 2026 ([02b](02b-fase0-correcciones.md)).
2. Trabajar sobre una copia limpia de la carpeta del ejemplo, directamente bajo `samples/`. Hoy el análisis sin grieta se reutiliza por nombre de archivo, sin comprobar que el `.inp` no haya cambiado: partir de una carpeta limpia es obligado. La validación por huella vuelve con F0-T1.
3. Lanzar desde la carpeta del ejemplo:

```text
abaqus cae noGUI=example1.py
abaqus cae noGUI=example2.py
```

4. Comprobar en el `.sta` que cada análisis terminó.
5. Anotar el resultado con la ficha del apartado 10.
6. No lanzar dos ejecuciones a la vez sobre la misma carpeta: comparten archivos de trabajo y de bloqueo.

En Abaqus/CAE con interfaz hay que fijar antes el directorio de trabajo. Además, los módulos de `src/` quedan en memoria durante la sesión: tras editar código hay que reiniciar Abaqus/CAE o usar la ejecución por lotes.

### Regresión de cada pull request que modifique `src/`

Esta batería se ejecuta por pull request además de las pruebas específicas de la tarea de la matriz del apartado 9. Una excepción expresa identifica responsable, pruebas aplazadas e hito en el que se recuperan. Para presupuestarla se suman los análisis del ejemplo fijo, de la bayesiana y, cuando proceda, de la estrategia nueva y su respaldo. La bayesiana de respaldo conserva su propio presupuesto. Se registran por separado peticiones, análisis intactos y con grieta, fallos y aciertos de caché.

| Comprobación | Criterio |
|---|---|
| Ejemplo 1 | Reproduce el valor de referencia |
| Ejemplo 2 con `OPTIMIZER = 'bayesian'` | Termina y pide 15 evaluaciones, como hoy. Con la caché activada los análisis lanzados pueden ser menos, porque las longitudes repetidas no se resuelven de nuevo: se anotan los dos números. La equivalencia con el optimizador actual se comprueba en N1, con semilla fija, no aquí |
| Ejemplo 2 con la estrategia nueva, a partir de F1-T10 | Criterios de la [Fase 1](03-fase1-optimizacion.md) |
| Figuras de `modVisualization` | Se generan |

## 7. N4 · Verificación numérica

### 7.1 Invariantes

Propiedades que deben cumplirse bajo las hipótesis que indica cada fila. Son baratas y detectan errores de formulación.

| Invariante | Cómo se comprueba | Resultado esperado | Tarea |
|---|---|---|---|
| Proporcionalidad | Duplicar la carga de referencia | $t_{SC}$ y $t_{EC}$ se dividen entre dos, cada uno por su lado; $RE$ se multiplica por cuatro y $DE$ no cambia. Mirar sólo el factor acoplado no basta: en el ejemplo 1 manda la tensión, y se dividiría entre dos aunque la energía estuviera mal. El 4/12 se comprobó el factor acoplado, con el código del commit retirado | F0-T1 |
| Instancias independientes | En el mismo par de ODB, con el dominio XFEM ya corregido, comparar el extractor anterior y el que conserva la instancia. Repetir invirtiendo el orden o intercambiando la placa agrietada | La placa con grieta reproduce por sí sola el $RE$ positivo de referencia, la intacta aporta cero dentro de la precisión y la suma reproduce las dos ramas del modelo de una instancia. Se documenta qué control distingue a los extractores | F0-T4 |
| Geometría auxiliar XFEM | Dobles con etiquetas compartidas entre geometría auxiliar y nodos físicos, incluida una pieza cargada `Crack-Plate`. Permutar los valores, retirar los registros auxiliares y asignar una condición a una instancia auxiliar conocida. En Abaqus, registrar su presencia en el ODB de dos copias | Mismos `U`, fuerzas y $RE$ al permutar o retirar valores ajenos. La pieza física contribuye. Una condición activa dirigida a la auxiliar se rechaza identificando región y paso | F0-T4 |
| Dominio sólido y trabajo exterior | Introducir una segunda geometría auxiliar y dejar una pieza física con condiciones activas fuera del dominio enriquecido | Las aristas auxiliares sólo intervienen en `crackLocation`. Los elementos excluidos del dominio siguen aportando trabajo exterior por sus nodos físicos activos | F2-T2 |
| Energía por dos vías | En ambos estados, tomar $U_i=\mathrm{ALLSE}_i+\mathrm{ALLAE}_i$ para estos modelos lineales conservativos. Sean $P$ las fuerzas muertas prescritas y $u_i$ sus desplazamientos | Con desplazamiento impuesto, $RE=U_1-U_2$. Con sólo fuerzas y apoyos homogéneos, $RE=U_2-U_1$. Con control mixto, $RE=U_1-U_2+P^{\mathsf T}(u_2-u_1)$. En $L=3.5$ sólo se leyó el cambio de `ALLSE`, 0.130498 | F1-T1, F2-T1 |
| Cargas aplicadas | Fuerza concentrada, presión y un nodo con carga y desplazamiento impuesto | La suma de `NFORC` cambiada de signo da la carga exterior en los nodos sólo cargados y la carga más la reacción en el nodo mixto. La contribución del nodo entra una sola vez en Betti. Se comprueba $RE$ con el balance de la fila anterior | F0-T4, F2-T1 |
| ODB en sólo lectura | Abrir los dos ODB sin permiso de escritura | Mismos $t_{SC}$ y $DE$, y ningún archivo `.lck`. Comprobado el 7/12 sobre el ejemplo 1 | F2-T1 |
| Energía disipada | Un tramo consolidado y uno candidato, una grieta interior con dos candidatos y una extensión fuera del material | Para $G_c$ constante, $DE=G_c\int B(s)\,ds$ sobre la superficie nueva situada en el material. Se excluyen lo ya abierto, lo retrazado y las extensiones auxiliares sin material | F2-T2, F2-T3 |
| Signo de la energía | Cargas y deformaciones impuestas iguales en los dos estados de un problema lineal conservativo | Se usa el $RE$ firmado. Dentro de una tolerancia de cero relativa a la suma de magnitudes de los términos de Betti, el factor energético es infinito con aviso. Un total negativo fuera de la tolerancia detiene la búsqueda. F1-T1 permite fijar su valor. Bajo carga no proporcional pueden anularse el total o ser negativos términos parciales o cruzados. También en ese caso se revisa el balance si el total es claramente negativo | F1-T3, F2-T1 |
| Análisis incompleto | Interrumpir uno de los dos análisis, o dejar un ODB a medias en la carpeta | Error que nombra el job. Ningún factor | F2-T1 |
| Rutas relativas | Lanzar el mismo caso con rutas relativas y con absolutas | Mismo resultado | F2-T1 |
| Energía liberada creciente | $RE$ medida en el barrido de F1-T1, de menor a mayor longitud | No decrece. Es la hipótesis de la cota por celdas; si falla, la cota no se usa | F1-T1 |
| Espesor | Mismo modelo con espesor 2 uniforme en toda la pieza, con tres controles puros de referencia: desplazamiento, presión y fuerza total con apoyos homogéneos | Con desplazamiento puro o presión pura, mismo factor. Con fuerza total pura y apoyos homogéneos, el doble: la tensión de referencia baja a la mitad | F2-T1 |
| Estado leído | Modelo con dos pasos lineales de distinta amplitud; se pide el primero | El factor es el del primer paso y no depende de lo que muestre el visor | F1-T4, F2-T1 |
| Puntos de referencia | Fuerzas, momentos, traslaciones o giros impuestos en un punto de referencia acoplado | Error explícito para las regiones o restricciones sin soporte. Si se admiten, el balance ha de recoger también el trabajo del momento y el giro cuando proceda | F0-T4 |
| Simetría | Placa completa con dos grietas frente a media placa con una, con las mismas condiciones de contorno | Mismos $t_{SC}$ y $t_{EC}$. $RE$ y $DE$ de la placa completa valen el doble | F2-T6 |
| Tramos colineales | Dos tramos alineados frente a uno con los mismos extremos, material y carga | Coinciden la longitud dentro del material, $DE$, $RE$, $t_{SC}$ y $t_{EC}$ dentro de la tolerancia de cada magnitud | F2-T2 |
| Aditividad | Obtener por Betti los tres balances $RE(0\to a)$, $RE(a\to a+b)$ y $RE(0\to a+b)$ con los mismos estados, contornos y caras abiertas | La suma de los dos primeros coincide con el tercero dentro del residuo y de la precisión de salida. Esto comprueba la coherencia de los estados. Una referencia energética independiente comprueba signo y escala | F3-T1 |
| Identidad del contorno entre estados con grieta | Comparar el ODB con grieta consolidada y el de la candidata, también al reutilizar la referencia. Registrar las instancias auxiliares de cada estado | Los dos ODB se alinean por las mismas claves físicas. $RE$ coincide con el balance energético independiente. Una clave física requerida ausente o ambigua da un diagnóstico específico | F3-T1 |
| Exclusión junto a la punta | En modo I con perfil exterior decreciente y resuelto, comparar exclusiones de uno y dos elementos, mínimo exterior y valor en el extremo. Añadir un perfil con mínimo interior conocido | El primer caso puede justificar la aproximación por el extremo. El segundo debe recuperar el mínimo interior. Cuando la exclusión queda sin justificar se informa «no resuelto». Cuando se active el criterio promediado de F2-T5 se cuantifica cómo cambia la integral | F3-T1 |
| Perfil de tensiones | Perfil de F1-T4 y tensiones del ODB en las mismas abscisas | Coinciden dentro de la tolerancia. Al alargar un prefijo, el mínimo acumulado de tensión normal no aumenta y el factor puntual no disminuye. Al alcanzar un mínimo nulo o compresivo el factor es infinito. N1 comprueba ambas magnitudes | F1-T4 |
| Muestreo del camino | `PATH_POINTS` de 100 a 200 y 400 con los mismos candidatos | Comparar el mínimo de tensión, $t_{SC}$, la longitud medida, $DE$, $RE$ y $t_{EC}$ por separado a la tolerancia de cada uno. Una rama dominante puede ocultar un error en la otra | F1-T4 |
| Trayectoria por simetría | Placa con taladro a tracción | Recta horizontal desde el ecuador | F2-T4, F4-T2, F4-T4 |

Para el balance anterior se pide `ALLSE` y `ALLAE` en ambos estados, o se prepara un control con integración completa y energía artificial despreciable. Un modelo con disipación activa exige otro balance. Las lecturas del ejemplo 1 imponen tres condiciones para interpretar la comparación. [Anexo B](anexos/B-comprobaciones-7-diciembre.md)

- **Precisión.** La salida de historia sólo se guarda en precisión simple, unas siete cifras. Con una energía total de 0.86, cada valor lleva un error del orden de $5\cdot10^{-8}$. En $L=3.5$ la diferencia es 0.13 y el error relativo es despreciable. La comparación deja de ser útil cuando $RE$ baja hacia $10^{-5}$: grietas muy cortas.
- **Disponibilidad.** FFMcracking no pide `ALLSE`. Está en los ODB del ejemplo porque su archivo de entrada pide la salida de historia por defecto. En un modelo que no la pida, la comprobación no se puede hacer: es el paso 7 de F2-T1.
- **Energía artificial.** Los elementos `CPS4R` del ejemplo usan integración reducida. `ALLAE` recoge la energía artificial asociada al control de sus modos de reloj de arena. Para contrastar Betti se compara el cambio de `ALLAE` entre ambos estados con $RE$. Un cambio pequeño respecto a la energía total, 0.86, puede ser apreciable respecto a la liberada, 0.13.

Mientras el cambio de `ALLAE` no se haya leído, o si no es despreciable, la comparación con `ALLSE` es **condicionada**: ni prueba un fallo de Betti ni es una validación exacta. Es la situación del valor 0.130498. `ALLAE` está en los ODB archivados del ejemplo 1 y se puede leer sin resolver nada.

Lo que dice la documentación de Abaqus, comprobado el 8 de diciembre ([Anexo C](anexos/C-revisiones-8-diciembre.md)). `ALLSE` es la energía de deformación recuperable. `ALLAE` es la energía artificial, que incluye el control de los modos de reloj de arena, y no está dentro de `ALLSE`; la suma de las dos, con otros términos, es `ALLIE`. Los elementos `CPS4R` con material elástico lineal usan por defecto el control por rigidez. La documentación no da un umbral de aceptación para `ALLAE`: el 5 % de la energía interna que suele citarse viene de un complemento de la comunidad de usuarios, no de una regla del programa.

### 7.2 Convergencia de malla

| Paso | Detalle |
|---|---|
| 1 | Tres mallas, refinadas en la zona de la grieta. Con mallas estructuradas, razón de refinamiento constante, por ejemplo 2. Con mallas libres, razones mayores que 1.3 medidas con el tamaño representativo definido más abajo |
| 2 | Magnitudes: $t_{SC}$ y $t_{EC}$ en tres longitudes fijas, y $t_c$. De $l_c$ sólo se informa cuánto cambia entre mallas, junto al tamaño de elemento: con la grieta XFEM cambia a saltos y no cumple la hipótesis de convergencia suave que necesita el índice |
| 3 | Orden observado y valor extrapolado por Richardson |
| 4 | Informar el cambio entre las dos mallas más finas y el índice de convergencia de la malla fina |

Con valores $f_1$, $f_2$, $f_3$ de la malla más fina a la más gruesa y razón $r$:

$$p=\frac{\ln\dfrac{f_3-f_2}{f_2-f_1}}{\ln r},\qquad f_{ext}=f_1+\frac{f_1-f_2}{r^p-1}.$$

Sólo vale si la convergencia es monótona. Si no lo es, se informa el rango. El procedimiento y su forma de presentarlo siguen a [Roache (1994)](10-referencias.md#roache1994).

**Índice de convergencia de malla (GCI).** Convierte la diferencia entre las dos mallas más finas en una banda de incertidumbre:

$$GCI_{fina}=F_s\,\frac{e_a}{r^p-1},\qquad e_a=\left\lvert\frac{f_1-f_2}{f_1}\right\rvert.$$

El factor de seguridad es $F_s=1.25$ cuando el orden $p$ se ha medido con tres mallas, y $F_s=3$ cuando sólo hay dos y el orden se supone ([Roache, 1997](10-referencias.md#roache1997)).

**Razones de refinamiento distintas.** En una malla libre la razón no es constante ni exacta. Se usa el procedimiento de [Celik y coautores (2008)](10-referencias.md#celik2008). El tamaño representativo de una malla plana es $h=\sqrt{A/N}$, con $A$ el área de la zona estudiada y $N$ su número de elementos. En una malla con refinamiento local, esa zona es un subdominio fijo alrededor del concentrador y del recorrido de la grieta, el mismo en las tres mallas: con el área total la razón de refinamiento sale falseada. Las razones son $r_{21}=h_2/h_1$ y $r_{32}=h_3/h_2$. Con $\varepsilon_{21}=f_2-f_1$ y $\varepsilon_{32}=f_3-f_2$, el orden sale de una ecuación que se resuelve por iteración de punto fijo:

$$p=\frac{1}{\ln r_{21}}\,\left\lvert\,\ln\left\lvert\frac{\varepsilon_{32}}{\varepsilon_{21}}\right\rvert+q(p)\right\rvert,\qquad q(p)=\ln\frac{r_{21}^{\,p}-s}{r_{32}^{\,p}-s},\qquad s=\operatorname{sign}\frac{\varepsilon_{32}}{\varepsilon_{21}}.$$

$$f_{ext}=\frac{r_{21}^{\,p}\,f_1-f_2}{r_{21}^{\,p}-1},\qquad GCI_{fina}=\frac{1.25\,e_a}{r_{21}^{\,p}-1}.$$

Con razón constante y en convergencia monótona, $q=0$ y se recuperan las fórmulas anteriores. La extrapolación requiere comprobar las diferencias observadas.

- Con razón constante, $R=\varepsilon_{21}/\varepsilon_{32}$ entre cero y uno indica diferencias monótonas que se reducen. Si $R\gt1$, las diferencias crecen. Con $r=2$ y valores 11, 9 y 8 de fina a gruesa, $R=2$ y la ecuación sin valor absoluto da $p=-1$. Un signo negativo indica alternancia. Con $R=-2$ su amplitud crece. Si las diferencias apenas se distinguen del ruido, se publican los valores sin GCI. [Stern y coautores (2001)](10-referencias.md#stern2001), [Eça y Hoekstra (2014)](10-referencias.md#eca2014)
- Con razones distintas, el modelo $f=f_*+Ch^p$ debe dar $p\gt0$ y reproducir $\varepsilon_{32}/\varepsilon_{21}=r_{21}^p(r_{32}^p-1)/(r_{21}^p-1)$. Por ejemplo, $h=(1,3,4.2)$ y $f=10+h$ dan orden uno aunque $R=1.67$. El umbral $R=1$ sólo clasifica razones iguales.
- Se compara el orden obtenido con el esperable para el observable y la regularidad de la solución. Si los datos no sostienen un régimen asintótico, se informa el rango entre mallas.
- Con la grieta XFEM, el escalonado de la longitud efectiva cambia de una malla a otra. $t_{EC}$ puede no converger de forma monótona, y entonces se informa el rango.

F2-T7 se encarga de las tres mallas en los casos 2 y 3. En cada malla se mantiene el dominio de búsqueda, el criterio y la definición de carga. Se cuantifica la incertidumbre de la búsqueda antes de calcular el orden de $t_c$. Si esa incertidumbre es comparable a las diferencias entre mallas, se publican los tres valores con su resolución y el intervalo de búsqueda pendiente. Sólo con un régimen resuelto se informa el GCI. El umbral propuesto para $t_c$ en la malla fina es el 1 %. Con razón 1.3 y orden 1, el GCI es 4.2 veces el cambio relativo entre las dos más finas.

El repositorio sólo contiene el archivo de entrada ya mallado. Hay dos formas de obtener otras mallas:

- Pedir a Israel el modelo de Abaqus/CAE o la familia de mallas. El nombre `OpenHoleLongDEF-fmesh-00` sugiere que existe.
- Generar cada caso con un script que cree geometría y malla con el tamaño de elemento como parámetro. Es lo recomendable para los casos nuevos de la Fase 2: el estudio de malla queda reproducible.

Si el modelo original no aparece, la segunda vale también para la placa con taladro: una familia de tres mallas sobre la misma geometría, comprobando antes que la intermedia da el $t_{SC}$ y la $RE$ de `fmesh-00`. La pregunta está en el borrador para Israel de [09](09-issues-propuestos.md).

### 7.3 Sensibilidad a opciones numéricas

| Opción | Estudio |
|---|---|
| Puntos de muestreo del camino | Apartado 7.1 |
| Posición de la punta respecto de los elementos | Barrido fino de F1-T1 |
| Tolerancias del optimizador | Resultado frente a `LENGTH_TOLERANCE` y `FACTOR_TOLERANCE` en el banco N2 |
| Longitud de regularización, malla y umbral de *phase field* | F4-T7 |

## 8. N5 · Comparación con referencias externas

Los catálogos están en cada fase. Resumen:

| Fase | Casos | Dónde |
|---|---|---|
| 1 | En F1-T10, el barrido del propio modelo verifica la búsqueda (N4). La comparación con el modelo semianalítico se identifica por separado, con sus hipótesis de placa y corrección de ancho | [03, apartado 11](03-fase1-optimizacion.md), [Anexo A](anexos/A-benchmark-semianalitico.md) |
| 2 | Trece casos: tensiones de Kirsch, entalla en V, taladro elíptico, modo mixto, una o dos grietas, placas de PMMA del grupo, interfases y laminados | [04, apartado 11](04-fase2-generalizacion.md) |
| 3 | Grieta central de Griffith, caso de circona del grupo, viga doble en voladizo, grieta inclinada, trayectoria curva | [05, apartado 10](05-fase3-crecimiento-de-grieta.md) |
| 4 | Barra homogénea, placa con taladro por simetría, entalla con taladro excéntrico, ensayos de PMMA | [06, apartado 10](06-fase4-phase-field.md) |

**No todo lo que hay en este nivel es validación física.** Las referencias responden a preguntas distintas:

| Tipo de referencia | Qué comprueba | Qué no comprueba |
|---|---|---|
| El propio modelo: barrido denso de F1-T1 | Que el optimizador encuentra el mínimo de ese modelo | Que ese mínimo sea la carga de una pieza real |
| Solución analítica | Que el modelo numérico resuelve bien un caso idealizado | Casos con geometría o material reales |
| Cálculo publicado con otra herramienta | Que dos implementaciones del mismo criterio coinciden | La física, si las dos comparten hipótesis |
| Ensayo independiente | Que la predicción se parece a la realidad | Nada más: es la única validación física |

Cada tabla de comparación anota cuatro cosas:

1. **El tipo de referencia**, de la tabla anterior.
2. **El observable que se compara.** El criterio da la carga de iniciación; muchos ensayos dan la carga máxima. Coinciden sólo si la rotura sigue de inmediato a la iniciación.
3. **Para qué se usaron los datos.** Si $\sigma_c$ o $G_c$ se ajustaron con la misma serie de ensayos, reproducirla no es contrastar una predicción.
4. **La dispersión** de los ensayos, si se conoce.

Si no hay datos independientes, o el observable no coincide, se dice, y la comparación no se presenta como validación experimental.

Orden de confianza de las referencias:

1. **Solución analítica.** Sin ambigüedad. Limitada a casos sencillos.
2. **Resultado numérico publicado.** Comparable si se reproducen geometría, material y criterio.
3. **Ensayo.** Incluye física que el modelo no tiene: no linealidad, velocidad de carga, dispersión. Una diferencia con un ensayo no es por sí sola un error del código.

Los valores numéricos de los catálogos proceden de los dosieres de investigación. Hay que cotejarlos con la fuente original antes de usarlos como referencia de N5 o de citarlos en la memoria. Es la tarea M-T1 de [11](11-memoria-y-defensa.md), que deja anotado qué fuentes se han leído completas. Un ejemplo de por qué hace falta: la fórmula del factor de intensidad de tensiones del [Anexo A](anexos/A-benchmark-semianalitico.md) se escribió de memoria y se apartaba hasta un 2.1 % de la tabla de Newman.

## 9. Qué nivel aplica a cada tarea

| Tarea | N1 | N2 | N3 | N4 | N5 |
|---|:-:|:-:|:-:|:-:|:-:|
| F0-T1 Recuperar los arreglos de robustez | ● | | ● | ● | |
| F0-T2 Entorno y ejecución base | | | ● | | |
| F0-T4 Nodos por instancia y lectura de `NFORC` | ● | | ● | ● | |
| F0-T6 Campaña con licencia | | | ● | ● | |
| F1-T1 Medir la función objetivo | | | | ● | |
| F1-T2 Configuración y despachador | ● | | | | |
| F1-T3 Caché, traza y energía con signo | ● | ● | ● | | |
| F1-T4 Perfil de tensiones | ● | | ● | ● | |
| F1-T5 `'crossing'` (modos monótono y no monótono) | ● | ● | | | |
| F1-T6 Respaldo | ● | ● | | | |
| F1-T7 Banco sin Abaqus | | ● | | | |
| F1-T8 Estudio del gradiente | | ● | | ● | |
| F1-T9 `'bayesian_composite'` *(ampliación futura)* | ● | ● | | | |
| F1-T10 Comparación con el barrido y decisión D1 | | | ● | ● | |
| F2-T1 Núcleo robusto | ● | | ● | ● | |
| F2-T2 Grieta de varios tramos | ● | | ● | ● | |
| F2-T3 Tensiones en caminos generales | ● | | ● | ● | |
| F2-T4 Familias y ángulo | ● | ● | | ● | |
| F2-T5 Criterios intercambiables | ● | ● | | | |
| F2-T6 Una grieta o dos | | | | ● | ● |
| F2-T7 Casos de validación | | | | ● | ● |
| F2-T13 Selector interactivo de `.inp` | ● | | ● | | |
| F3-T1 Estado de referencia con grieta | ● | | ● | ● | |
| F3-T2 Diagnóstico de estabilidad | ● | ● | | ● | |
| F3-T3 Bucle en dirección fija | ● | ● | | | ● |
| F3-T4 Regla de mínima energía | ● | ● | | | ● |
| F3-T5 Validación de la Fase 3 | | | | ● | ● |
| F3-T6 Comparación con XFEM-VCCT | | | | ● | |
| F3-T8 Dirección de crecimiento | ● | | | ● | ● |
| F3-T9 Salida de resultados | ● | | | | |
| F4-T2 Generador por tensiones principales | ● | | | ● | |
| F4-T3 *Phase field* de referencia | | | | ● | ● |
| F4-T4 Extracción de la trayectoria | ● | | | ● | |
| F4-T5 Acoplamiento con el criterio | | | ● | ● | |
| F4-T6 Caso con trayectoria curva | | | | | ● |
| F4-T7 Sensibilidad | | | | ● | |

F0-T3 abre la discusión con Israel y las tareas de documentación citan la evidencia de sus resultados. Todas las tareas de validación con modelos nuevos (`F0-T4`, `F2-T1`/`F2-T7`, `F3-T5`, `F4-T3`/`F4-T6`) incluyen la creación y archivo de sus archivos `.inp` de prueba (con geometría, malla, cargas y condiciones de contorno) para confirmar los cambios y alimentar el paquete de reproducibilidad. F4-T1 comprueba el entorno de la vía elegida y ejecuta un ejemplo de los autores. En la vía Abaqus se incluye `abaqus verify -user_std`. Cada ampliación tiene una comprobación propia. En F2-T8 se miden por separado las componentes modales y su cierre sobre $RE$, en F2-T9 se contrasta el balance completo con deformación impuesta, y la ampliación ODB de F3-T9 exige escribir y volver a abrir un archivo real.

Cómo leer algunas filas:

- Las marcas indican las pruebas propias de la tarea. Si se modifica `src/`, se suma la regresión del apartado 6. F0-T1 mide por separado la proporcionalidad de ambas ramas. F1-T3 contrasta los factores, la traza y el ODB de la candidata elegida al modificar la función central.
- **F2-T4** lleva N2 por la función sintética de dos parámetros del apartado 5.
- **F3-T5** ejecuta los casos del catálogo de la Fase 3: invariantes y referencias analíticas o publicadas.
- **F3-T6** compara dos formulaciones en Abaqus. La coherencia entre ellas es N4. Para contrastar el disparo de la pregrieta se usa una estimación independiente de $G$.
- **F3-T9** comprueba con N1 la traza y las figuras generadas a partir de datos de ejemplo. La lectura real del ODB sólo corresponde a la ampliación.

## 10. Qué se anota

La plantilla de pull request del repositorio tiene el apartado «Validation Steps Performed». Se rellena con una ficha por ejecución:

```text
Ejecución:      <identificador único común a ficha, traza y archivos asociados>
Entorno:        <motor y versión>, Python <versión>, numpy <versión>, <sistema operativo>
Revisión:       <revisión limpia o revisión base, parche completo y archivos adicionales>
Comando:        abaqus cae noGUI=example2.py   (desde samples/<carpeta>), procesadores = ...
Modelo:         <archivo .inp>, huellas del modelo y de cada inclusión, nodos, elementos y tipo
Azar:           <semilla explícita o estado inicial del generador, cuando proceda>
Perfil:         <archivo con abscisas y tensiones, paso, frame, huella y clave en la traza>
Configuración:  volcado completo de la configuración, en la traza
Resultado:      t_c = ..., l_c = ..., t_SC = ..., t_EC = ..., RE = ..., DE = ...
                candidata y criterio de selección = ..., escenario y fase = ..., motivo de parada = ...
                cotas y dominios = ..., tolerancia alcanzada = sí/no, trabajo pendiente y respaldo = ...
Energías:       ALLSE = ..., ALLAE = ...   (si se piden)
Coste:          peticiones = ..., aciertos de caché = ..., análisis con grieta lanzados = ...
                tiempo por análisis = ..., tiempo total = ...
Referencia:     <valor, origen y tipo>   Diferencia: ... %
Traza:          compFiles/ffm-trace.json
Terceros:       <repositorio y revisión del código de phase field, compilador>   (Fase 4)
Observaciones:  <avisos, respaldo activado, análisis fallidos>
```

Se guarda la configuración completa y no sólo las banderas cambiadas: si el valor por defecto de una bandera cambia a mitad del trabajo, como prevé la decisión D1, una ficha que sólo anote lo que no es por defecto deja de poder reproducirse.

Y con la salida de las pruebas unitarias: número de pruebas y resultado.

Si un pull request cambia un valor de referencia, lo dice de forma explícita, explica por qué y actualiza la sección 12 de `AGENTS.md`.

### Paquete de reproducibilidad

Las fichas y las trazas de este apartado son la materia prima del paquete que acompaña a la memoria. Con él, el tribunal o cualquier lector pueden regenerar cada tabla y cada figura:

| Pieza | Contenido |
|---|---|
| Código | Revisión limpia exacta, o revisión base y parche completo con archivos adicionales |
| Modelos | Archivos `.inp` con inclusiones o generadores reproducibles. Huellas de los archivos usados en cada ejecución |
| Trazas | Una traza versionada por ejecución, con identificador compartido, semilla o estado inicial y perfil asociado con abscisas, tensión, paso y frame cuando interviene en las decisiones |
| Datos de campo | Para las figuras que muestran un campo o una geometría: nodos, conectividad, campo y trayectoria, exportados del ODB a texto. La traza no los contiene |
| Entorno | Versión de Abaqus, de su Python y de `numpy`; sistema operativo |
| Scripts | Uno por tabla o figura, que parte de las trazas y de los datos de campo y no necesita Abaqus, y uno que los lanza todos |

M-T2 distingue tres usos. Para regenerar las figuras bastan los datos trazados y campos exportados. Para reproducir las decisiones hacen falta también el perfil usado para la poda, los intentos y el estado inicial del generador. Para repetir el cálculo de elementos finitos se conservan el código efectivo, entradas, inclusiones y entorno. [11, M-T2](11-memoria-y-defensa.md)

## 11. Preguntas para Israel

1. ¿Qué tolerancias considera aceptables en la carga crítica: frente a la referencia, entre mallas y entre ejecuciones?
2. ¿Qué versiones de Abaqus hay que seguir soportando? ¿Tiene alguien una anterior a 2024 para comprobar Python 2.7?
3. ¿Está disponible el modelo de Abaqus/CAE de la placa con taladro, o la familia de mallas de la que sale `fmesh-00`?
4. ¿Qué datos experimentales del grupo prefiere como validación?

## 12. Referencias

[Roache (1994)](10-referencias.md#roache1994), [Roache (1997)](10-referencias.md#roache1997), [Celik y coautores (2008)](10-referencias.md#celik2008), [Stern y coautores (2001)](10-referencias.md#stern2001) y [Eça y Hoekstra (2014)](10-referencias.md#eca2014) para el estudio de malla. El resto, en los documentos de cada fase y en [10 Referencias](10-referencias.md).
