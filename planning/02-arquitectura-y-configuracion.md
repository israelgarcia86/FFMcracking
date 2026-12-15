# 02. Arquitectura y configuración

[← Índice del plan](README.md) · Anterior: [01 Fundamentos comunes](01-fundamentos-comunes.md) · Siguiente: [02b Fase 0 →](02b-fase0-correcciones.md)

Este documento fija el diseño transversal que comparten las cuatro fases: el módulo de configuración con banderas, el mecanismo de selección y respaldo del optimizador, los contratos de datos y las reglas de compatibilidad. Los bocetos de código son propuestas para discutir, no implementación.

## 1. Arquitectura actual y arquitectura objetivo

### Hoy

Cuatro capas: los ejemplos, el optimizador, el núcleo FFM y Abaqus. El ejemplo construye la función objetivo y llama directamente a `bayesian_optimization`.

### Objetivo

Se mantiene la estructura por capas. Cada fase añade un módulo y ninguna reescribe el núcleo.

```mermaid
graph TD
    subgraph APP["Aplicación (samples/)"]
        EX["exampleN.py<br/>bloque CONFIGURATION"]
    end
    subgraph CFG["Configuración"]
        MC["modConfig.py<br/>banderas + FFMConfig<br/>(Fase 1)"]
    end
    subgraph OPT["Optimización"]
        MO["modOptimization.py<br/>minimize_cc() + estrategias<br/>bayesian_optimization() intacta"]
    end
    subgraph GEO["Geometría y criterios (Fase 2)"]
        MG["modCrackGeometry.py<br/>familias de grietas"]
        MR["modCriteria.py<br/>criterios tensional y energético"]
    end
    subgraph EXT["Extensiones"]
        MW["modGrowth.py<br/>crecimiento (Fase 3)"]
        MP["modPhaseField.py<br/>generador de trayectoria (Fase 4)"]
    end
    subgraph CORE["Núcleo FFM"]
        FF["FFMcracking.py<br/>clases, orquestador, E/S de Abaqus"]
    end
    subgraph POST["Posproceso"]
        MV["modVisualization.py"]
    end
    ABQ["Abaqus/CAE y Abaqus/Standard"]

    EX --> MC
    EX --> MO
    MC -.->|"lee banderas"| MO
    MC -.->|"config"| FF
    MC -.-> MR
    MC -.-> MW
    MC -.-> MP
    MO --> FF
    MG --> FF
    MR --> FF
    MW --> MO
    MW --> FF
    MP --> MG
    FF --> ABQ
    EX --> MV
    MV --> ABQ
```

| Módulo | Estado | Responsabilidad | Fase |
|---|---|---|---|
| `FFMcracking.py` | existe | Clases de datos, orquestador `Compute_crit_factor_FFM`, lectura y escritura en Abaqus | se amplía en todas |
| `modOptimization.py` | existe | Estrategias de optimización y despachador | 1 |
| `modVisualization.py` | existe | Figuras a partir de los ODB y de la traza | se amplía en 1, 2, 3 y 4 |
| `modConfig.py` | nuevo | Banderas, validación y registro de la configuración usada | 1 |
| `modCrackGeometry.py` | nuevo | Parametrización de la grieta candidata: de un vector de parámetros a segmentos | 2 |
| `modCriteria.py` | nuevo | Variantes del criterio tensional y del energético | 2 |
| `modGrowth.py` | nuevo | Bucle de crecimiento tras la iniciación | 3 |
| `modPhaseField.py` | nuevo | Obtención y extracción de la trayectoria | 4 |

Los nombres siguen la convención actual (`mod` + nombre). Si se aborda el issue #10 sobre PEP 8, el renombrado se hace de una vez para todos los módulos y en un pull request propio.

## 2. Módulo de configuración

### Requisitos

1. Un único sitio donde se ven y se cambian las opciones.
2. Cambiar de optimizador con **una sola bandera**.
3. Fácil de ampliar: añadir una opción es añadir una línea y su validación.
4. Compatible con Python 2.7 y 3.10, sin dependencias.
5. Fallo temprano: una opción mal escrita se detecta antes de lanzar ningún análisis.
6. Trazable: la configuración usada se guarda junto a los resultados.

### Diseño propuesto

`src/modConfig.py` contiene las banderas como constantes en mayúsculas, agrupadas por secciones. Es el «script de configuración». Una clase ligera, `FFMConfig`, toma una instantánea de esas constantes, aplica los cambios que pida el ejemplo y las valida.

```python
# -*- coding: utf-8 -*-
"""Run-time options of FFMcracking.

Edit the flags below to change the default behaviour of every run, or override
them for one case from the example script: FFMConfig(OPTIMIZER='bayesian').
"""
from __future__ import division, print_function

import math
import numbers

try:
    _TEXT = (basestring,)         # Python 2.7: str and unicode
except NameError:
    _TEXT = (str,)

# ---------------------------------------------------------------- Optimization
OPTIMIZER = 'bayesian'            # 'bayesian' | 'crossing' | 'golden'
OPTIMIZER_FALLBACK = 'bayesian'   # strategy used when OPTIMIZER asks for it; None disables it
MAX_EVALUATIONS = 15              # cracked-model analyses allowed to the new strategies
BAYESIAN_INITIAL_POINTS = 5       # random starting points of the 'bayesian' strategy
BAYESIAN_ITERATIONS = 10          # iterations of the 'bayesian' strategy
CROSSING_SWEEP_POINTS = 4         # points of the initial sweep of the 'crossing' strategy
CROSSING_NOISE_MARGIN = 0.0       # bound of the error of ln(t_EC) that 'crossing' does not try to resolve
CROSSING_CERTIFY = False          # keep refining until the cell bound of the whole interval is closed
LENGTH_TOLERANCE = None           # absolute tolerance in crack length; None: taken from the mesh
FACTOR_TOLERANCE = 1.0e-3         # relative tolerance in the critical factor
RANDOM_SEED = None                # seed of the random strategies; None keeps the legacy behaviour
EVALUATION_CACHE = True           # never solve the same candidate twice
EVALUATION_TRACE = True           # keep every evaluation; written to the trace_path given to minimize_cc

# ---------------------------------------------------------------- Stress criterion
PATH_POINTS = 100                 # sampling points of the stress path

# (sections added by later phases: energy, growth, path generator)

_CHOICES = {
    'OPTIMIZER': ('bayesian', 'crossing', 'golden'),
    'OPTIMIZER_FALLBACK': ('bayesian', 'crossing', 'golden', None),
}
# name: (kind, lower bound, lower bound included, upper bound or None, None allowed)
_NUMBERS = {
    'MAX_EVALUATIONS': ('int', 1, True, None, False),
    'BAYESIAN_INITIAL_POINTS': ('int', 1, True, None, False),
    'BAYESIAN_ITERATIONS': ('int', 0, True, None, False),
    'CROSSING_SWEEP_POINTS': ('int', 2, True, None, False),
    'CROSSING_NOISE_MARGIN': ('real', 0.0, True, 1.0, False),
    'LENGTH_TOLERANCE': ('real', 0.0, False, None, True),
    'FACTOR_TOLERANCE': ('real', 0.0, False, None, False),
    'RANDOM_SEED': ('int', 0, True, None, True),
    'PATH_POINTS': ('int', 2, True, None, False),
}
_BOOLEANS = ('CROSSING_CERTIFY', 'EVALUATION_CACHE', 'EVALUATION_TRACE')
# The flags are exactly the names that have a validation rule.
_NAMES = tuple(sorted(list(_CHOICES) + list(_NUMBERS) + list(_BOOLEANS)))


def _choice(name, value):
    """The literal of the table: what is stored is a plain string or None, never the object received."""
    if value is None or isinstance(value, _TEXT):
        for literal in _CHOICES[name]:
            if value == literal:
                return literal
    raise ValueError('{} = {!r} is not one of {}'.format(name, value, _CHOICES[name]))


def _number(name, given):
    """A plain Python number inside its range. The range is checked on the number that is stored."""
    kind, low, low_included, high, none_allowed = _NUMBERS[name]
    if given is None and none_allowed:
        return None
    value = given
    valid = isinstance(given, numbers.Integral if kind == 'int' else numbers.Real) and not isinstance(given, bool)
    if valid:
        try:
            value = int(given) if kind == 'int' else float(given)
        except (OverflowError, ValueError):
            valid = False
    if valid and kind == 'real':
        valid = not (math.isnan(value) or math.isinf(value))
    if valid:
        valid = (value >= low if low_included else value > low) and (high is None or value <= high)
    if not valid:
        raise ValueError('{} = {!r} is not valid'.format(name, given))
    return value


class FFMConfig(object):
    """Validated, read-only snapshot of the flags, with the overrides of one run."""

    __slots__ = _NAMES                # no instance dictionary: nothing to add or edit behind the checks

    def __init__(self, **overrides):
        unknown = sorted(set(overrides) - set(_NAMES))
        if unknown:
            raise ValueError('Unknown option(s): {}'.format(', '.join(unknown)))
        for name in _NAMES:
            value = overrides.get(name, globals()[name])
            if name in _CHOICES:
                value = _choice(name, value)
            elif name in _NUMBERS:
                value = _number(name, value)
            elif not isinstance(value, bool):
                raise ValueError('{} must be True or False'.format(name))
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('FFMConfig is read-only: build a new one with the overrides')

    def __delattr__(self, name):
        raise AttributeError('FFMConfig is read-only: build a new one with the overrides')

    def as_dict(self):
        return dict((name, getattr(self, name)) for name in _NAMES)
```

Las tablas `_CHOICES`, `_NUMBERS` y `_BOOLEANS` son la validación: una opción numérica con un valor negativo, nulo donde no cabe, no finito, fuera de su rango o de otro tipo se rechaza al construir la configuración. Añadir una bandera es añadir su línea y su entrada en una de esas tablas.

Cuatro detalles del boceto:

- **La lista de banderas sale de las tablas de validación.** `_NAMES` es la unión de sus claves. Así no existe una bandera sin regla, y una constante auxiliar en mayúsculas que se añada más adelante no se convierte en bandera por descuido. Recorrer el módulo en busca de nombres en mayúsculas sería más corto y tendría ese fallo.
- **La configuración no cambia después de construirla.** Asignar, añadir o borrar una bandera en una configuración ya creada da un error: así no se cuela un valor sin validar ni un nombre mal escrito. La clase declara sus campos con `__slots__`, de modo que no hay un diccionario interno que editar, y `as_dict()` entrega una copia. Para cambiar algo se construye otra. Es una protección contra el descuido, no contra quien llame a `object.__setattr__` a propósito.
- **Se valida lo mismo que se guarda.** Un número se convierte primero a `int` o `float` de Python y el rango se comprueba sobre ese valor: un número que al convertirse desborda o se queda en cero se rechaza. Sin la conversión, `json` no podría escribir en la traza un escalar de NumPy. Una opción de texto tiene que ser una cadena, y se guarda el literal de la tabla: una lista o una matriz de NumPy que contenga el texto correcto se rechaza. NumPy registra sus tipos en el módulo `numbers` desde la versión 1.9. Abaqus 2024 trae la 1.22, comprobado, y Abaqus 2020–2023 la 1.15 según fuentes no oficiales. Con Abaqus 2019 o anterior, que trae NumPy 1.6, habría que añadir `numpy.integer` y `numpy.floating` a la comprobación. `numpy.bool_` no es un `bool`: una bandera booleana lo rechaza.
- **El respaldo igual a la estrategia no es un respaldo.** Las dos banderas arrancan en `'bayesian'`. Si coinciden, o si `OPTIMIZER_FALLBACK` es `None`, no se ejecuta nada por segunda vez.

### Cómo se usa desde un ejemplo

```python
###########################   CONFIGURATION   ################################
...
L_min = 1.0e-1
L_max = 5.0
optimizer = 'crossing'            # see src/modConfig.py
##############################################################################
from src.modConfig import FFMConfig

config = FFMConfig(OPTIMIZER=optimizer)
FFM.ensure_uncracked_job(model_1, config)     # solves or validates the uncracked job; no cracked job
profile = FFM.stress_profile(model_1, (1.0, 0.0, 0.0), (1.0 + L_max, 0.0, 0.0), config)


def objective(L):
    crack_1 = FFM.FFM_Crack([(1.0, 0.0, 0.0), (1.0 + L, 0.0, 0.0)])
    details = {}
    factors = FFM.Compute_crit_factor_FFM(crack_1, model_1, config=config, stress_profile=profile,
                                          details=details)
    return factors, details                   # the plain list of three factors is also accepted


result = modOpt.minimize_cc(objective, (L_min, L_max), config, stress_profile=profile,
                            trace_path=os.path.join(outRoute, 'ffm-trace.json'),
                            on_best=lambda evaluation: results.save())   # keeps the ODB of the best evaluation
results.show(result.lengths(), result.factors(), best=(result.x, result.factor))
```

Sin argumentos, `FFMConfig()` devuelve los valores del script de configuración. La función objetivo ya no llama a `save_if_best`: cuál es la mejor evaluación lo decide `minimize_cc`, que avisa por `on_best`, y el ejemplo guarda entonces el ODB (apartado «Visualización»).

Cuatro piezas de este ejemplo no existen hoy y tocan el núcleo. Las cuatro **requieren confirmación** de Israel:

| Pieza | Por qué hace falta |
|---|---|
| `ensure_uncracked_job` | Hoy el análisis sin grieta sólo se crea dentro de `Compute_crit_factor_FFM`, que a continuación lanza uno con grieta. En una carpeta limpia no hay de dónde leer el perfil de tensiones antes de la primera evaluación. La función resuelve el análisis sin grieta, o valida el que haya, y no lanza ninguno con grieta. `Compute_crit_factor_FFM` pasa a llamarla |
| `stress_profile` y el argumento `stress_profile=` | Una sola fuente para $t_{SC}$. Si la estrategia usa un perfil y la función objetivo vuelve a muestrear el camino con sus 100 puntos, hay dos valores de $t_{SC}$ para la misma longitud. Con el argumento, la función objetivo devuelve el $t_{SC}$ del perfil y no vuelve a leer las tensiones |
| El argumento `config=` | `PATH_POINTS`, `STRESS_CRITERION`, `ENERGY_CHECK` y `CRACKS_PER_MODEL` actúan dentro del núcleo. Sin el argumento no les llegan |
| El argumento `details=` | La función sigue devolviendo tres factores. Si recibe un diccionario, lo rellena con la energía liberada con su signo, la disipada, la longitud medida y el estado del análisis. Sin ellos no se pueden comprobar el signo de la energía ni la cota por celdas |

Sin esos argumentos, `Compute_crit_factor_FFM` se comporta como hoy. Los nombres son una propuesta.

### Precedencia

Sólo hay dos niveles: lo que dice el ejemplo y lo que dice el script de configuración.

```mermaid
flowchart TD
    A{"¿Se pasa config<br/>a minimize_cc?"} -->|"sí"| B["Cada bandera vale lo que pidió el ejemplo<br/>en FFMConfig(...) o, si no la cambió,<br/>lo que dice src/modConfig.py"]
    A -->|"no"| C["Se construye FFMConfig():<br/>todas las banderas de src/modConfig.py"]
    B --> D["Validación"]
    C --> D
    D -->|"correcta"| E["Se guarda en la traza y se usa.<br/>No cambia durante la ejecución"]
    D -->|"incorrecta"| F["ValueError antes de lanzar<br/>ningún análisis"]
```

### Por qué una instantánea y no variables globales

La alternativa más corta es que el ejemplo modifique las constantes del módulo (`modConfig.OPTIMIZER = 'crossing'`). Se descarta por una trampa propia de Abaqus/CAE: el intérprete vive durante toda la sesión y los módulos importados quedan en memoria. Una bandera cambiada por un script seguiría cambiada para el siguiente script de la misma sesión, sin que nada lo indique. Con la instantánea no hay estado oculto: cada ejecución construye su configuración.

La misma trampa afecta a las ediciones de cualquier módulo de `src/`: no se recargan hasta reiniciar Abaqus/CAE. En ejecución por lotes (`abaqus cae noGUI=...`) cada lanzamiento arranca limpio.

### Banderas previstas

Sólo las de la Fase 1 y `PATH_POINTS` se implementan al principio. Las demás se añaden cuando su fase las necesita.

| Bandera | Valores | Valor inicial | Fase | Efecto |
|---|---|---|---|---|
| `OPTIMIZER` | `'bayesian'`, `'crossing'`, `'golden'`; más adelante `'nested'` y `'bayesian_composite'`, y `'newton'` sólo si F1-T8 resulta favorable | `'bayesian'` hasta validar (D1) | 1 | Estrategia de optimización |
| `OPTIMIZER_FALLBACK` | una estrategia o `None` | `'bayesian'` | 1 | Estrategia de respaldo. Se ejecuta sólo si el resultado de la primera lo pide |
| `MAX_EVALUATIONS` | entero | 15 | 1 | Presupuesto total de análisis con grieta de las estrategias nuevas, incluidas las búsquedas interiores de `'nested'`, el refinamiento de celdas y un respaldo que no sea `'bayesian'`. Cuenta lanzamientos, también los que fallan. En 1D de primer nivel no limita a `'bayesian'`, que gasta siempre `BAYESIAN_INITIAL_POINTS + BAYESIAN_ITERATIONS` peticiones; dentro de `'nested'` actúa como tope global y sólo se lanza un respaldo `'bayesian'` interior si su cuota fija cabe en el presupuesto restante |
| `BAYESIAN_INITIAL_POINTS`, `BAYESIAN_ITERATIONS` | enteros | 5 y 10 | 1 | Los dos números que hoy fija el ejemplo 2 para el optimizador actual |
| `CROSSING_SWEEP_POINTS` | entero, 2 o más | 4 | 1 | Puntos del barrido inicial de `'crossing'`. Más puntos reducen el riesgo de no ver un valle o un segundo cruce, a un análisis por punto |
| `CROSSING_NOISE_MARGIN` | número entre 0 y 1 | 0 hasta que F1-T1 lo mida | 1 | Cota del error de $\ln t_{EC}$ que `'crossing'` no intenta resolver. Es el margen $\eta$ de la [Fase 1](03-fase1-optimizacion.md). Es un solo número: si F1-T1 muestra que el error crece hacia las grietas cortas, habrá que añadirle esa dependencia |
| `CROSSING_CERTIFY` | booleano | `False` | 1 | Tras la búsqueda inicial, seguir evaluando hasta cerrar la brecha global por celdas, alcanzar el límite de resolución o agotar el presupuesto |
| `LENGTH_TOLERANCE` | número o `None` | `None` | 1 | Tolerancia en longitud. Con `None` se usa la resolución en longitud del perfil de tensiones; sin perfil hay que darla |
| `FACTOR_TOLERANCE` | número | `1e-3` | 1 | Tolerancia relativa en el factor crítico |
| `RANDOM_SEED` | entero o `None` | `None` | 1 | Reproducibilidad de las estrategias aleatorias |
| `EVALUATION_CACHE` | booleano | `True` | 1 | No repetir candidatos ya resueltos |
| `EVALUATION_TRACE` | booleano | `True` | 1 | Conservar cada evaluación y escribirla en el archivo que reciba `minimize_cc` |
| `PATH_POINTS` | entero | 100 | 1–2 | Puntos de muestreo de tensiones |
| `STRESS_CRITERION` | `'point'`, `'average'`, `'quadratic'` | `'point'` | 2 | Variante del criterio tensional |
| `ENERGY_CHECK` | booleano | `False` | 2 | Comprobación cruzada de la energía |
| `CRACKS_PER_MODEL` | entero | 1 | 2 | Grietas que representa el modelo por simetría. Sólo informa: no cambia el factor |
| `ANGLE_TOLERANCE`, `POSITION_TOLERANCE` | números | por fijar | 2 | Tolerancias de los parámetros exteriores de `'nested'`: ángulo en grados y posición en unidades de longitud |
| `GROWTH_DIRECTION` | `'fixed'`, `'coupled'` | `'fixed'` | 3 | Dirección del avance: la del último tramo, o la que minimiza el criterio entre varios ángulos |
| `GROWTH_JUMP_RULE` | `'local'`, `'min_energy'` | `'local'` | 3 | Regla para los tramos inestables |
| `GROWTH_MAX_STEPS`, `GROWTH_MIN_INCREMENT`, `GROWTH_MAX_INCREMENT` | entero; número o `None`; número o `None` | por fijar; `None`; `None` | 3 | Parada del bucle (`GROWTH_MAX_STEPS`), avance mínimo (`None` = derivado de $3h$ en la punta) y mayor incremento candidato (`None` = todo el ligamento que queda) |
| `GROWTH_MAX_LOAD` | número o `None` | `None` | 3 | Carga a la que el bucle se detiene aunque la grieta no haya parado |
| `PATH_GENERATOR` | `'user'`, `'principal_stress'`, `'phase_field'` | `'user'` | 4 | Origen de la forma de la grieta |
| `PATH_DAMAGE_THRESHOLD`, `PATH_MIN_LENGTH`, `PATH_SIMPLIFY_TOLERANCE` | números | 0.5; las otras dos, por fijar, en unidades de longitud | 4 | Extracción de la trayectoria: umbral de daño de la banda, longitud mínima de una componente y tolerancia de la simplificación a tramos rectos. La longitud mínima no se liga a $\ell$: al cambiar $\ell$ en el estudio de sensibilidad seleccionaría estados distintos ([06](06-fase4-phase-field.md), apartado 7) |

**Lo que no es una bandera.** La estrategia `'crossing'` tiene un tercer parámetro: la distancia a la que asegura un punto evaluado a la izquierda del cruce, para ver si $t_{EC}$ sube hacia él. Es interno: entre la tolerancia en longitud y el 5 % de la longitud del cruce. Pasa a ser bandera sólo si F1-T7 o F1-T10 muestran que hay que ajustarlo. El motor de crecimiento de la Fase 3 tampoco lo es: hay uno solo, y la comparación con la propagación propia de Abaqus es un guion aparte. Las rutas de archivo tampoco son banderas: se pasan como argumentos. La longitud de regularización $\ell$ de *phase field* tampoco: es un dato del cálculo que produce el campo, y se anota en la traza junto a la ruta del archivo leído.

**Banderas que lee el núcleo.** `PATH_POINTS`, `STRESS_CRITERION`, `ENERGY_CHECK` y `CRACKS_PER_MODEL`. Llegan a `Compute_crit_factor_FFM` por su argumento `config`.

## 3. Selección de estrategia y respaldo

### Despachador

`modOptimization.py` gana un punto de entrada único, `minimize_cc`, y un registro de estrategias. `bayesian_optimization` **no se modifica**: la estrategia `'bayesian'` la llama tal cual, de modo que el respaldo es exactamente el optimizador actual.

```python
STRATEGIES = {}     # name -> function(problem, config) -> OptimizationResult


def minimize_cc(objective, bounds, config=None, stress_profile=None, trace_path=None, on_best=None):
    """Minimize the coupled factor with the strategy selected in the configuration.

    objective(x)    returns [t_CC, t_SC, t_EC] or ([t_CC, t_SC, t_EC], details); one cracked-model
                    analysis per call.
    bounds          (lo, hi) for one variable; [(lo1, hi1), (lo2, hi2), ...] for several.
    config          optional FFMConfig; None builds FFMConfig() from the flags of modConfig.
    stress_profile  optional; gives t_SC for any length without running the cracked model, the
                    range where it is finite, whether it is non-decreasing and the length resolution.
    trace_path      optional; JSON file rewritten after every evaluation.
    on_best         optional; called with each evaluation that becomes the best one so far, right
                    after its analysis, while its output database is still the one on disk.
    """
```

El objeto `problem` que recibe cada estrategia es el objetivo ya envuelto. Evalúa una candidata, con caché y presupuesto, y da los límites, el perfil de tensiones si lo hay, el presupuesto que queda y las evaluaciones hechas. La estrategia no ve Abaqus, la traza ni el respaldo. Para búsquedas con varios parámetros (`'nested'` en Fase 2), `minimize_cc` admite la extensión retrocompatible descrita en [04](04-fase2-generalizacion.md#93-optimización-con-varios-parámetros) (`family`/`stress_evaluator` y `param_types`).

### Flujo con respaldo

```mermaid
flowchart TD
    S(["minimize_cc(objetivo, límites, config)"]) --> V["Validar configuración"]
    V --> W["Envolver el objetivo:<br/>caché, traza, contadores, mejor evaluación<br/>y registro de valores no finitos"]
    W --> P["Ejecutar OPTIMIZER"]
    P --> Q{"¿El resultado pide<br/>el respaldo?"}
    Q -->|"no"| R(["Resultado de OPTIMIZER,<br/>haya convergido o no"])
    Q -->|"sí"| F{"¿Hay OPTIMIZER_FALLBACK distinto<br/>y con presupuesto?"}
    F -->|"no"| X(["Resultado parcial, con el motivo<br/>y la nota de que no hubo respaldo"])
    F -->|"sí"| G["Ejecutar OPTIMIZER_FALLBACK<br/>(la caché evita repetir análisis)"]
    G --> M["Tomar la mejor evaluación<br/>de las dos estrategias"]
    M --> R2(["Resultado<br/>fallback_used = True + motivo"])
    P -.->|"error de una evaluación"| E(["Se propaga:<br/>no es fallo del optimizador"])
```

Cada estrategia dice en su resultado si otra debe continuar, con un campo propio. Que la búsqueda no haya convergido no basta para lanzar el respaldo. Para `'crossing'` se detalla en la [Fase 1](03-fase1-optimizacion.md), apartado 7.4: lo pide si agota el presupuesto antes de terminar la búsqueda, es decir, en el barrido, al refinar el cruce o al refinar un valle, y si no es aplicable al criterio tensional elegido. Un resultado limitado por el ruido no lo pide. Tampoco quedarse sin presupuesto con el cruce ya refinado, en la sonda de pendiente o al certificar. La estrategia no detecta por sí sola que haya varios cruces: informa de una brecha que acota su efecto. Un job de Abaqus que no termina tampoco activa el respaldo: es un error del análisis y se propaga.

El resultado siempre dice **qué estrategia produjo el valor y por qué**. Un respaldo silencioso ocultaría problemas.

**Coste del respaldo.** Se ejecuta un solo respaldo. `bayesian_optimization` no se puede arrancar con puntos ya evaluados sin modificarla: sortea sus puntos iniciales y elige los siguientes en su propia rejilla. Por eso, cuando el respaldo es `'bayesian'` en una búsqueda 1D de primer nivel, tiene presupuesto propio, el de `BAYESIAN_INITIAL_POINTS` y `BAYESIAN_ITERATIONS`: en el peor caso esa optimización cuesta `MAX_EVALUATIONS` más esos 15 análisis. En cambio, dentro de `'nested'` (Fase 2), `MAX_EVALUATIONS` es el tope global y el respaldo `'bayesian'` interior sólo se lanza si su cuota fija cabe en el presupuesto restante. Cuando el respaldo es una estrategia nueva, como `'golden'`, el presupuesto es siempre común: `MAX_EVALUATIONS` sigue siendo el tope de las estrategias nuevas. Si la primera no era aplicable, no gastó nada y el respaldo dispone de todo. Si agotó el presupuesto, al respaldo no le queda nada: no se ejecuta, y el resultado parcial lo dice. Para seguir basta repetir con un presupuesto mayor: la caché devuelve sin coste lo ya evaluado. El resultado final es la mejor evaluación de las dos estrategias, y el número total de análisis queda registrado. El intervalo y las brechas son los de la estrategia que los calculó: no pasan a certificar un punto que encontró la otra.

### Secuencia de una optimización

```mermaid
sequenceDiagram
    autonumber
    participant EX as example.py
    participant MO as minimize_cc
    participant CA as Caché y traza
    participant ST as Estrategia
    participant FF as Compute_crit_factor_FFM
    EX->>FF: ensure_uncracked_job
    FF-->>EX: análisis sin grieta listo
    EX->>FF: stress_profile
    FF-->>EX: perfil de t_SC
    EX->>MO: objetivo, límites, config, perfil
    MO->>CA: crear envoltorio
    MO->>ST: ejecutar estrategia primaria
    loop hasta converger o agotar el presupuesto
        ST->>CA: evaluar x
        alt x ya evaluado
            CA-->>ST: valor guardado
        else x nuevo
            CA->>FF: grieta candidata
            FF-->>CA: [t_CC, t_SC, t_EC]
            CA->>CA: añadir a la traza
            CA-->>EX: on_best, si pasa a ser la mejor
            CA-->>ST: valor
        end
    end
    ST-->>MO: resultado
    opt el resultado pide el respaldo y hay uno con presupuesto
        MO->>ST: ejecutar estrategia de respaldo
        ST-->>MO: resultado
    end
    MO-->>EX: OptimizationResult
```

## 4. Contratos de datos

```mermaid
classDiagram
    class FFMConfig {
        +OPTIMIZER
        +OPTIMIZER_FALLBACK
        +MAX_EVALUATIONS
        +as_dict()
    }
    class Evaluation {
        +x
        +t_cc
        +t_sc
        +t_ec
        +status
        +details
    }
    class OptimizationResult {
        +x
        +factor
        +factor_upper
        +winner
        +best_observed
        +evaluations
        +strategy
        +fallback_used
        +fallback_recommended
        +converged
        +stop_reason
        +phase
        +scenario
        +pending
        +search_bounds
        +effective_bounds
        +bracket
        +gaps
        +requests
        +cache_hits
        +launches
        +message
        +lengths()
        +factors()
    }
    class CachedObjective {
        +evaluate(x)
        +bounds
        +stress_profile
        +budget_left
        +evaluations
        +trace_path
    }
    OptimizationResult "1" o-- "many" Evaluation
    CachedObjective ..> Evaluation : crea
    FFMConfig ..> CachedObjective : configura
```

| Contrato | Decisión | Motivo |
|---|---|---|
| Función objetivo | Devuelve `[t_CC, t_SC, t_EC]`, como hoy, o el par formado por esa lista y un diccionario de detalles. El envoltorio acepta las dos formas y entrega a `bayesian_optimization` sólo la lista | Compatibilidad con los ejemplos y con `bayesian_optimization`. Si los detalles se quedaran dentro de la función objetivo, el envoltorio no podría guardarlos |
| Detalles opcionales | `Evaluation.details` es un diccionario libre: `RE` con su signo, `DE`, longitud medida, nombre del job, tiempo y estado del análisis | Las fases siguientes añaden datos sin cambiar firmas |
| Estado de la búsqueda | Además de `converged`: el escenario, el motivo de parada, la fase, si procede el respaldo, qué quedó pendiente y cuál es la evaluación devuelta. Tabla «Resultado de una búsqueda» | Un solo indicador no distingue «cruce refinado sin comprobar el valle» de «presupuesto agotado al refinar» ni de «resolución insuficiente», y de eso depende lanzar o no el respaldo |
| Problema que recibe una estrategia | El objetivo envuelto: evalúa una candidata con caché y presupuesto, y da los límites, el perfil de tensiones si lo hay, el presupuesto que queda y las evaluaciones hechas | La estrategia no conoce Abaqus ni la traza, y se puede probar con una función cualquiera |
| Brechas | Opcionales. Cada una lleva su cota inferior, su tramo, su hipótesis y la estrategia que la calculó, y se refiere a la cota superior de la candidata devuelta | Una brecha de `'crossing'` no vale para un punto que encontró el respaldo, ni la de un punto para otro |
| Sin candidato | Si ninguna evaluación tiene valor finito, `x` y `factor` son `None` | Una carga infinita con una longitud al lado parecería una solución |
| Energía con signo | El núcleo deja de tomar el valor absoluto de $DE/RE$. Sea $T$ la suma de los valores absolutos de los términos de la fórmula de Betti y $\varepsilon_{RE}$ una tolerancia relativa. Si $RE\gt\varepsilon_{RE}T$, calcula el factor. Si $\lvert RE\rvert\le\varepsilon_{RE}T$, la energía liberada no se distingue de cero: factor energético infinito y aviso con el valor. Si $RE\lt-\varepsilon_{RE}T$, error de evaluación mediante una subclase dedicada (`NegativeEnergyError`, opcionalmente con `details` parciales) para que `minimize_cc` lo distinga de un fallo del solver: con carga proporcional y caras libres la energía liberada no puede ser negativa. $\varepsilon_{RE}$ se fija tras F1-T1, con el ruido medido en las grietas más cortas; propuesta de partida, $10^{-8}$. Se implanta en F1-T3 | Hoy una energía liberada negativa da un factor positivo que pasa cualquier comprobación. Sin umbral, devolver infinito taparía un fallo real del modelo como si fuera falta de energía liberada |
| Problema físico | Una evaluación se identifica por el estado de referencia, la familia de grietas y todos sus parámetros, no por una longitud | La misma longitud en otro ángulo, en otra polilínea o después de consolidar un avance es otra grieta |
| Resultado | `lengths()` y `factors()` devuelven las listas que ya espera `CrackResults.show` | En la Fase 1 se conservan las listas y se añade la opción de marcar la candidata devuelta. Las fases 2 a 4 amplían los campos y las figuras |
| Variable de diseño | Un número en 1D; una secuencia en varios parámetros. Los límites siguen la misma forma: `(lo, hi)` o una lista de pares | El issue #7 pide no limitar el número de variables |
| Factor tensional | Una sola fuente. Si se da el perfil, la estrategia y la función objetivo usan el mismo $t_{SC}$: `Compute_crit_factor_FFM` lo toma del perfil | Con dos muestreos distintos, la cota de `'crossing'`, el $t_{CC}$ de la traza y el que recibe `save_if_best` pueden no coincidir |
| Perfil de tensiones | Un objeto con el origen y la dirección del camino, las abscisas y las tensiones leídas, el tramo en el que el factor es finito, si está garantizado que no decrece, las cuerdas de los elementos que corta el camino y la resolución en longitud, y con una función que da $t_{SC}$ para una longitud (admitiendo tolerancia numérica en los extremos `0` y $l_{\max}$, p. ej. $\sim 10^{-5}\,l_{\max}$, para separar el redondeo de precisión simple de `TRUE_DISTANCE` de una salida real de malla). Con él, `Compute_crit_factor_FFM` comprueba que la grieta candidata sale de ese origen y sigue esa dirección, y calcula su longitud sobre el perfil; si no está sobre él o supera los extremos más allá de esa tolerancia, error | Una función que sólo devuelve $t_{SC}(x)$ no deja comprobar la monotonía sobre los puntos leídos, ni recortar el intervalo, ni fijar la tolerancia en longitud. La función objetivo recibe una grieta con coordenadas, no una longitud |
| Configuración en el núcleo | Argumento opcional `config` de `Compute_crit_factor_FFM`. Con `None` usa los valores de hoy | Cuatro banderas actúan dentro del núcleo |
| Ruta de la traza | Argumento `trace_path` de `minimize_cc`. Sin él, la traza queda sólo en el resultado | El optimizador no conoce `outRoute`: se la da el ejemplo |
| ODB de la mejor evaluación | Lo decide `minimize_cc`. El envoltorio lleva la cuenta de la mejor evaluación y avisa por `on_best` en cuanto una pasa a serlo; el ejemplo guarda entonces el ODB | Una sola regla para todas las estrategias y para el respaldo, también con empates y con margen de ruido. Ver «Visualización» |
| Generador aleatorio | La estrategia `'bayesian'` guarda el estado del generador global, fija la semilla, llama y lo restaura al terminar, también si hay un error | `bayesian_optimization` sortea con el generador global de `random`. El resto de la sesión de Abaqus/CAE no debe notarlo |
| Valores no finitos | Las estrategias nuevas los registran y no los pasan a sus modelos. La estrategia `'bayesian'` no puede filtrarlos sin modificar el optimizador actual | El optimizador actual no filtra lo que recibe. Ver «Valores no finitos y respaldo» |

### Resultado de una búsqueda

Lo que lleva `OptimizationResult`. Los nombres y las cadenas son una propuesta; lo que se fija es qué información viaja y que el respaldo depende de un campo propio.

| Campo | Contenido |
|---|---|
| `x`, `factor` | La candidata devuelta y su factor acoplado observado. Los dos valen `None` si ninguna evaluación tiene valor finito |
| `factor_upper` | Cota superior del factor de esa candidata. Coincide con `factor` si no hay margen de ruido |
| `winner`, `best_observed` | Posición, en `evaluations`, de la evaluación devuelta y de la de menor factor observado. Se usa el mismo desempate al ordenar ambos resultados. El margen de ruido puede hacer que difieran |
| `evaluations` | Las evaluaciones, en orden |
| `strategy`, `fallback_used` | Qué estrategia produjo la candidata devuelta y si se ejecutó el respaldo |
| `converged` | `True` sólo si la búsqueda terminó y alcanzó una de sus tolerancias: equivale a `stop_reason == 'tolerance'` |
| `stop_reason` | Por qué se paró: `'tolerance'`, `'budget'`, `'noise'`, `'numerical_limit'`, `'certificate_open'`, `'not_applicable'`, `'inadmissible_path'` o `'no_finite_candidate'` |
| `phase` | En qué fase se paró. En `'crossing'`: `'input'`, `'sweep'`, `'crossing'`, `'slope_probe'`, `'valley'`, `'certificate'` o `'end'` |
| `scenario` | Qué indica la candidata devuelta. En `'crossing'`: `'crossing'`, `'energy_valley'`, `'no_crossing'`, `'lower_end'` o `'undetermined'`. `None` si no hay candidata |
| `fallback_recommended` | `True` si otra estrategia debería continuar. Es lo único que mira `minimize_cc` para lanzar el respaldo |
| `pending` | Lo que quedó sin comprobar: `'valley'`, `'certificate'` |
| `search_bounds`, `effective_bounds` | Los límites pedidos y los límites en los que se buscó, que son menores si parte del intervalo no es admisible |
| `bracket` | En una variable, el cruce: sus dos extremos, los dos con los que empezó el refinamiento y cómo se cerró |
| `gaps` | Las brechas. Cada una lleva su cota inferior, el tramo en el que vale, su hipótesis y la estrategia que la calculó, y se refiere a `factor_upper` |
| `requests`, `cache_hits`, `launches` | Peticiones de la estrategia, aciertos de caché y análisis lanzados, incluidos los fallidos y los del respaldo |
| `message` | Texto para quien lanza el cálculo |

Los motivos de parada, las fases y los escenarios de `'crossing'` son los de la [Fase 1](03-fase1-optimizacion.md), apartados 7.2 y 7.4, y los del prototipo del [Anexo A](anexos/A-benchmark-semianalitico.md), que los escribe en español.

### Valores no finitos y respaldo

`bayesian_optimization` ajusta sus modelos con los valores tal como los devuelve el objetivo. Un factor no finito lo estropea. Hoy `evaluate_stress_criterion` lo devuelve cuando todo el camino está comprimido; con el arreglo de F0-T1, siempre que el camino entre en compresión. El envoltorio no puede evitarlo sin cambiar la función, así que no se promete:

- Si se ha dado el perfil de tensiones, antes de llamarla el intervalo se recorta a la zona donde $t_{SC}$ es finito, que se conoce sin lanzar análisis. Con el criterio puntual esa zona es un tramo inicial del intervalo. Con un criterio que no garantice que $t_{SC}$ no decrece, se toma el menor intervalo que contiene los puntos finitos del perfil, y los huecos que queden dentro se tratan como dice el punto siguiente. Sin perfil no se recorta nada. El recorte no evita un factor energético infinito, que sólo se conoce al evaluar.
- Si el objetivo devuelve un valor no finito, el envoltorio lo registra y conserva el comportamiento del optimizador actual. Si la llamada acaba o falla por ese valor, el resultado queda como parcial y conserva la mejor candidata finita disponible. Los demás errores de evaluación siguen el tratamiento de la tabla de parada de la Fase 1.
- Una estrategia nueva que falle por valores no finitos no activa el respaldo.

Si se quiere un respaldo bayesiano robusto frente a estos casos, es `'bayesian_composite'`, que es una estrategia aparte.

### Caché y traza

- **Caché.** La clave identifica el problema físico: estado de referencia, familia de grietas y parámetros, éstos redondeados a 12 cifras **significativas**, no a 12 decimales. Así vale igual para una longitud de centésimas de milímetro que para un vector con posición, ángulo y longitud. La clave sólo localiza registros: el análisis se lanza con los parámetros pedidos, sin redondear, y el registro los guarda. Una tolerancia en longitud menor que la resolución de la clave no se admite: la caché juntaría puntos que el criterio de parada pretende distinguir. En la ejecución de referencia del ejemplo 2 la optimización actual repitió 4 de 15 evaluaciones; con caché esos análisis no se lanzan.
- **Contadores.** La traza distingue tres números por ejecución: peticiones de la estrategia, aciertos de caché y análisis con grieta realmente lanzados, incluidos los fallidos y los del respaldo. Anota además si se alcanzó la tolerancia. Sin esa separación no se puede decir cuánto ahorra el algoritmo y cuánto la caché.
- **Traza.** Un archivo JSON con la versión del formato, la configuración efectiva, el problema y una lista ordenada de eventos. Cada petición de la estrategia es un evento, y dice si dio lugar a un análisis nuevo, a un acierto de caché o a un descarte. Sirve para tres cosas: reproducir una ejecución, dibujar las figuras del TFM y **probar optimizadores sin Abaqus** repitiendo una traza grabada.
- **JSON estricto.** `Infinity` y `NaN` no son JSON: se escribe con `allow_nan=False`. Un valor no finito se guarda como nulo junto a un estado que dice por qué: camino comprimido, grieta que no libera energía, análisis fallido. Todos los números se guardan como tipos básicos de Python.
- **Escritura.** `minimize_cc` no conoce la carpeta de salida: el ejemplo le pasa la ruta en `trace_path`, normalmente `<outRoute>/ffm-trace.json`. El archivo se actualiza tras cada evaluación, también si un análisis falla. Se escribe en un archivo temporal de la misma carpeta y con él se sustituye el definitivo. En Python 3 lo hace `os.replace`, de una vez. En Python 2.7 esa función no existe y, en Windows, `os.rename` falla si el destino ya está: se borra el definitivo y se renombra el temporal. Entre esos dos pasos sólo existe el temporal, que ya está completo; por eso quien lee una traza usa el temporal si falta el definitivo. Así siempre hay en disco una versión completa.
- **Sin escritura.** `EVALUATION_TRACE` sólo decide si se escribe en disco. El resultado conserva siempre la lista de evaluaciones. Si la bandera está activa y no se da ruta, la traza queda en el resultado y no se escribe.

**Esquema.** Es el mismo para el barrido de F1-T1, que se hace antes de que exista el envoltorio, para el envoltorio de F1-T3 y para el banco de F1-T7. Los nombres son una propuesta; lo que se fija es que hay un solo esquema y que lleva versión.

```json
{
  "format_version": 1,
  "kind": "optimization",
  "config": {"OPTIMIZER": "crossing"},
  "problem": {"reference": "plate-EC-without.odb", "family": "straight",
              "start": [1.0, 0.0, 0.0], "direction": [1.0, 0.0, 0.0], "bounds": [0.1, 5.0]},
  "counters": {"requests": 1, "cache_hits": 0, "launches": 1},
  "events": [
    {"index": 0, "x": 2.0, "source": "analysis", "status": "ok",
     "t_cc": 3.75, "t_sc": 3.75, "t_ec": 3.74,
     "details": {"RE": 0.057, "DE": 0.8, "measured_length": 2.0, "seconds": 310.0},
     "arrays": "ffm-trace-0000.json"}
  ],
  "result": null
}
```

- `kind` vale `"sweep"` en un barrido como el de F1-T1 y `"optimization"` en una búsqueda. En un barrido, `config` y `result` son nulos.
- `source` dice de dónde sale el valor: `"analysis"`, `"cache"` o `"pruned"`. `status` dice cómo acabó: `"ok"`, `"failed"`, `"infinite_energy"`, `"negative_energy"` (registrado al capturar `NegativeEnergyError`) o `"compressed_path"`. Un valor no finito se escribe como nulo y lo explica `status`. En un evento de caché, `x` indica lo pedido y se guarda también el índice del análisis original. La candidata, sus factores y el ODB corresponden a las coordenadas del registro original.
- `details` es libre. F1-T1 guarda ahí, además, `ALLSE` y `ALLAE` de los dos análisis.
- `arrays` es opcional: el nombre de un archivo hermano con lo que pesa, como el perfil de tensiones con sus abscisas o los campos XFEM del barrido fino. La traza principal sigue siendo ligera y se puede repetir sin esos datos.
- `result` lleva los campos de «Resultado de una búsqueda».
- Un cambio de formato cambia `format_version`, y el lector rechaza una versión que no conoce.

Para registrar `RE` y `DE`, `Compute_crit_factor_FFM` tiene que exponerlos. Se propone hacerlo sin cambiar lo que devuelve: un argumento opcional `details=None` que, si recibe un diccionario, se rellena. Es un cambio en la función central y **requiere confirmación**.

### Visualización

`CrackResults.save_if_best` copia el ODB del análisis con grieta cuando el factor mejora. Hoy se llama dentro de la función objetivo de `example2.py`. Con `minimize_cc` eso deja de bastar: con margen de ruido la mejor evaluación no es la de menor factor observado, y en un empate `save_if_best` se queda con la primera que llegó. Por eso la mejor evaluación se decide en un solo sitio, el envoltorio de `minimize_cc`, con una regla que vale para todas las estrategias y para el respaldo:

1. Gana la evaluación de menor valor de selección: el factor acoplado o, si hay margen de ruido, su cota superior.
2. En la búsqueda unidimensional con un único perfil de tensiones **no decreciente** (`stress_profile.non_decreasing`), un empate favorece a $b$, la candidata más corta con predominio tensional claro, si participa en el empate (si $t_{SC}$ puede decrecer, p. ej. con `'average'`, no aplica esta regla y pasa directamente a la 3, conservando el invariante de `on_best`).
3. En los demás empates gana la grieta de menor longitud. Para distinguir geometrías de igual longitud en la Fase 2, se ordenan sus parámetros de forma estable dentro de cada familia y se conserva la identidad de la familia.

La regla no depende del orden de evaluación, y la candidata devuelta es siempre la última que pasó a ser la mejor: el prototipo del [Anexo A](anexos/A-benchmark-semianalitico.md) lo comprueba en cada ejecución. El envoltorio avisa por `on_best` en ese momento, cuando el ODB con grieta es todavía el de esa evaluación, y el ejemplo lo copia. Para eso hacen falta tres cambios pequeños en `modVisualization.py`: un método que guarda sin comparar; que `save_if_best` deje de aceptar factores no finitos, y que `show` admita que se le diga cuál es el punto devuelto, para marcarlo. Con ese dato, `show` marca la candidata devuelta y puede indicar su factor observado. En las llamadas existentes sin ese dato se mantiene el marcador del menor factor. `save_if_best` sigue sirviendo al ejemplo 1 y a quien llame directamente a `bayesian_optimization`.

| Situación | Qué ocurre |
|---|---|
| Caché | Una candidata repetida no lanza análisis ni puede pasar a ser la mejor. Ya se consideró la primera vez |
| Poda con $t_{SC}$ | La candidata descartada no se resuelve. No puede ser la mejor: su factor ya supera al mejor conocido |
| Respaldo | La segunda estrategia evalúa a través del mismo envoltorio. La copia es la de la mejor evaluación de las dos |
| Empate | Decide la regla, no el orden. En una meseta de $t_{SC}$ gana el extremo del cruce |
| Margen de ruido | La mejor es la de menor cota superior, que puede no ser la de menor factor observado. El resultado da las dos |
| Repetición de trazas | No hay ODB. Se dibuja la curva de la optimización; los mapas de tensiones no |
| Factor no numérico | Nunca pasa a ser la mejor. Hoy `save_if_best` guarda el primer factor que recibe sin mirarlo: si no es un número, ninguna mejora posterior pasa la comparación y el ODB guardado no es el del mejor |

Dos condiciones. Las evaluaciones van en serie, porque el ODB con grieta tiene un único nombre de archivo: evaluar en paralelo exigiría un nombre por candidata. Y una prueba comprueba que el resultado, la traza y el ODB guardado señalan a la misma candidata, también con empates y con margen de ruido.

Lo que `modVisualization.py` tiene fijo hoy, y qué fase lo amplía:

| Fijo en el código | Límite | Ampliación |
|---|---|---|
| Componente `S22` del sistema global | Sólo es la tensión normal a la grieta si ésta es horizontal | Fase 2: componente normal al tramo, con la misma transformación que usa la extracción de tensiones |
| Escala de la deformada, 150 | Elegida para el desplazamiento del ejemplo | Fase 2: argumento con ese valor por defecto |
| Nombre del ODB, `<archivo>-EC-with.odb` | Supone un único análisis con grieta por carpeta | Fase 3: el nombre del job es un dato. Ver «Jobs y archivos de trabajo» |
| Gráfica de longitud frente a factor | Una sola variable | Fase 2: dos parámetros, como mapa o como cortes. Fase 3: historia carga–longitud. Fase 4: trayectoria sobre el modelo |

### Jobs y archivos de trabajo

Tres costumbres del código actual que hay que cambiar antes de la Fase 3 y de cualquier evaluación en paralelo:

| Hoy | Problema | Propuesta |
|---|---|---|
| Antes de cada análisis con grieta se borra todo archivo cuyo nombre contenga `with.` | En la Fase 3 el estado de referencia también tiene grieta, y un nombre parecido se borraría. Dos evaluaciones a la vez se pisarían | Un nombre de job por papel: sin grieta, referencia con la grieta consolidada y candidata. Borrado por nombre exacto del job, no por subcadena |
| `os.chdir` a la carpeta de salida, sin volver | El llamante se queda en otra carpeta. Con una ruta relativa, la segunda llamada falla | Convertir las rutas de entrada a absolutas antes del primer cambio de carpeta. Guardar la carpeta de partida y restaurarla con `try/finally` |
| El nombre del modelo se obtiene quitando los cuatro últimos caracteres del archivo | Falla con una extensión de otra longitud | `os.path.splitext` |
| Tras `waitForCompletion` se abre el ODB sin más | Esa llamada no devuelve nada ni lanza un error si el análisis falla. Un ODB a medias se lee como si estuviera completo y da un resultado erróneo sin aviso | Comprobar, para los dos análisis, que terminaron bien: el estado del job y, en ejecución sin interfaz, la línea final del archivo `.sta`. Comprobar además que el último frame del paso llega al final del paso. Si no, error con el nombre del job |
| El archivo de entrada se importa entero en cada evaluación | Tiempo fijo por candidata, que crece con la malla | Medirlo en F0-T2. Si pesa, conservar el modelo base en memoria y copiarlo para cada candidata |

## 5. Compatibilidad con Python 2.7 y 3.10

Lista de comprobación para cualquier archivo nuevo de `src/`:

| Regla | Detalle |
|---|---|
| Cabecera | `# -*- coding: utf-8 -*-` y `from __future__ import division, print_function` |
| Cadenas | `.format()`; nada de f-strings |
| Clases | Heredan de `object`; `super(Clase, self)` |
| Sintaxis prohibida | Anotaciones de tipo, argumentos sólo por nombre, `nonlocal`, `match`, `yield from`, operador morsa |
| Biblioteca estándar ausente en 2.7 | `pathlib`, `enum`, `dataclasses`, `statistics`, `functools.lru_cache`, `math.inf`, `math.isclose`, `math.isfinite`, `time.perf_counter`, `os.replace`, `os.makedirs(exist_ok=...)` |
| Infinito y no número | `float('inf')`, `float('nan')`; comprobaciones con `math.isinf` y `math.isnan` |
| Archivos | `json` para las trazas. Evitar `csv`, cuyo modo de apertura cambia entre versiones. Para abrir con codificación, `io.open(..., encoding='utf-8')`: el `open` de 2.7 no admite ese argumento |
| Cadenas leídas de JSON | En 2.7 son `unicode`. Antes de pasar a Abaqus un nombre de paso, de job o una ruta se convierten con `str()`. Por comprobar en Abaqus 2020–2023 |
| Diccionarios | `list(d.keys())[0]`, no `d.keys()[0]` |
| Importaciones de Abaqus | Los módulos nuevos no usan `from abaqus import *` ni `from abaqusConstants import *`: pisan nombres como `open`, `sum`, `max` o `min`. Importan sólo lo que usan |
| Dónde se ejecuta cada lectura | Lo que usa `session` y `XYDataFromPath` necesita el núcleo de CAE, con `abaqus cae noGUI`: no funciona con `abaqus python`. El visor se toma por `session.currentViewportName`, no por el nombre fijo `'Viewport: 1'` |
| NumPy | Usar sólo funciones básicas y estables. Evitar `np.random.default_rng`, `np.trapz` y los alias `np.float` o `np.int` |
| Aleatoriedad | `random.Random(seed)` propio, no el generador global. La excepción es la estrategia `'bayesian'`, que no puede evitarlo: guarda el estado con `random.getstate()` y lo restaura con `random.setstate()` |

Las pruebas sin Abaqus deben pasar tanto con `abaqus python` como con un Python 3 normal.

## 6. Mapa de impacto de los cambios

La regla 3 de `AGENTS.md` obliga a consultar antes de cambiar lógica que afecte a varios scripts. Esta tabla lo anticipa.

| Cambio | Afecta a | ¿Requiere confirmación? |
|---|---|---|
| Añadir `modConfig.py` | Nada existente | No |
| Añadir `minimize_cc` y estrategias nuevas a `modOptimization.py` | Nada existente: `bayesian_optimization` no cambia | No |
| Cambiar `example2.py` para usar `minimize_cc` | Ejemplo 2, su README y la wiki | **Sí** |
| Argumento opcional `details` en `Compute_crit_factor_FFM` | Función central; ambos ejemplos la llaman | **Sí** |
| Argumento opcional `on_best` de `minimize_cc` | Nada existente: la función es nueva | No |
| Nueva función de perfil de tensiones en `FFMcracking.py` | Nada existente si es función nueva | No |
| Separar el análisis sin grieta en `ensure_uncracked_job` | `Compute_crit_factor_FFM`, que pasa a llamarla | **Sí** |
| Argumentos opcionales `config` y `stress_profile` en `Compute_crit_factor_FFM` | Función central. Sin ellos se comporta como hoy | **Sí** |
| Nombres de job por papel, borrado por nombre exacto y restauración de la carpeta de trabajo | `Compute_crit_factor_FFM`, `remove_files` y `CrackResults`, que hoy da por hecho el nombre del ODB | **Sí** |
| Lectura de resultados: `dataDouble` en `NFORC`, ODB en sólo lectura y cierre garantizado | `Compute_crit_factor_FFM` y sus funciones de extracción | **Sí** |
| Comprobar que los dos análisis terminaron bien antes de leerlos | `Compute_crit_factor_FFM` | **Sí** |
| Energía liberada con signo: sin valor absoluto, factor infinito si no se distingue de cero y error si es claramente negativa (F1-T3) | `Compute_crit_factor_FFM`. Cambia el resultado sólo en casos que hoy pasan inadvertidos | **Sí** |
| En `CrackResults`: método que guarda sin comparar, `save_if_best` sin factores no numéricos y `show` con el punto devuelto como dato opcional (F1-T3) | `modVisualization.py`. Los dos ejemplos siguen funcionando igual | No. Es un módulo propio de este trabajo |
| Ampliar `FFM_Crack` a varios segmentos | Ambos ejemplos, `generate_crack`, `evaluate_DE`, pruebas | **Sí** |
| Cambiar el valor por defecto de `OPTIMIZER` | Resultado del ejemplo 2 | **Sí** (decisión D1) |
| Renombrar módulos por PEP 8 | Todo | **Sí**, en pull request propio |

## 7. Documentación que acompaña a cada cambio

| Si cambia… | Hay que actualizar… |
|---|---|
| El optimizador o sus opciones | `wiki/*/03-*/04-*`, guía del ejemplo 2 en ambos idiomas, README del ejemplo |
| La forma de definir la grieta | `wiki/*/03-*/01-*`, guías de los ejemplos, README principal |
| Los criterios | `wiki/*/01-*/02-*` y `wiki/*/03-*/02-*`, `03-*` |
| Reglas, trampas o valores de referencia | `AGENTS.md` |
| La estructura de módulos | `wiki/*/02-*/01-*`, `AGENTS.md` sección 3 y `graphify update .` |
| La hoja de ruta | `wiki/*/05-*/02-*` |

La wiki es bilingüe: cada cambio se hace en `wiki/es` y en `wiki/en`.
