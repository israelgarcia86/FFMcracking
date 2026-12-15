# -*- coding: utf-8 -*-
"""Benchmark semianalitico del Criterio Acoplado (CC) para la placa con taladro.

Reproduce, sin Abaqus, el problema de los ejemplos 1 y 2 del repositorio
(samples/sample1_OpenHoleCrackFixed y samples/sample2_OpenHoleBasicOptimLenght):
media placa x en [0, 10], y en [-20, 20], taladro de radio 1 centrado en el origen,
desplazamiento impuesto U2 = 0.01 en el borde superior, E = 70000, tension plana,
sigma_c = 70, Gc = 0.4. La grieta candidata nace en (1, 0) y avanza por y = 0.

Modelo:
  * Tensiones sin grieta: solucion de Kirsch para placa infinita.
  * Factor de intensidad de tensiones de dos grietas simetricas que emanan de un taladro circular en placa
    infinita bajo traccion uniaxial, K_I = sigma * sqrt(pi*a) * F, con a medida desde el borde del taladro.
    F sale de la tabla de Newman (1971), NASA TN D-6376, Tabla I. Entre los puntos de la tabla se interpola
    el cociente entre la tabla y el ajuste cerrado F(s) = 0.5*(3 - s)*(1 + 1.243*(1 - s)**3), s = a/(R + a),
    que tiene los dos limites exactos. El ajuste solo queda como comparacion: se desvia de la tabla hasta un 2 %.
  * Energia liberada a carga muerta: RE_P(l) = integral_0^l K_I(a)^2 / E da  (por grieta). Junto al
    borde del taladro K_I^2 es lineal en a, asi que RE empieza siendo cuadratica en l: por debajo del
    primer nudo de la tabla interna se usa esa ley, y t_EC tiende a infinito cuando l tiende a cero.
  * Correcciones opcionales de placa finita:
      - ancho finito: factor sqrt(sec(pi*R/W) * sec(pi*(R + a)/W)) en K_I y reescalado de Kirsch
        para que la resultante en el ligamento equilibre la carga remota. El factor es la
        especializacion formal (n = 2, a/t -> 1) del factor de ancho que Newman y Raju (1984,
        NASA TM 85793, ec. 62) dan para grietas superficiales semielipticas en un taladro. Para la
        grieta pasante no hay un rango de validez dado por sus autores: aqui se contrasta con la
        tabla VII de Newman (1971). El primer factor recoge el efecto del ancho en la concentracion
        de tensiones del taladro; con correccion_ancho='secante' se recupera la version anterior,
        que solo llevaba el segundo;
      - control en desplazamiento (mordazas fijas): RE_d = RE_P / (1 + RE_P/U0), con U0 la
        energia elastica de la media placa sin grieta.

Este script es una herramienta de planificacion (carpeta planning/): no forma parte de src/
y por eso puede usar matplotlib. Requiere Python 3 con numpy y matplotlib. No ejecuta Abaqus
ni importa codigo del repositorio.

Uso (desde la raiz del repositorio):
    python planning/anexos/benchmark_semianalitico.py
"""

from __future__ import division, print_function

import math
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Datos del ejemplo (unidades consistentes del modelo: mm, MPa, N/mm)
# ----------------------------------------------------------------------------
E = 70000.0          # modulo de Young
R = 1.0              # radio del taladro
B = 10.0             # semiancho de la placa (el .inp modela x en [0, 10])
H = 40.0             # altura total de la placa (y en [-20, 20])
DELTA = 0.01         # desplazamiento impuesto en el borde superior (carga de referencia, t = 1)
SIGMAC = 70.0        # resistencia a traccion
GC = 0.4             # tenacidad a fractura
L_MIN, L_MAX = 0.1, 5.0   # intervalo de busqueda del ejemplo 2

# Resultados de referencia de Abaqus 2024. Los dos primeros estan en AGENTS.md (seccion 12).
# El tercero lo documentaba el commit 66ec51b, retirado el mismo 04/12/2026, y se obtuvo con su codigo.
ABAQUS_EJ1 = (3.5, 3.9020145683789984)                 # (longitud fijada, t_CC)
ABAQUS_EJ2 = (2.0303030303030307, 3.74112289746173)    # ejecucion del 21/11/2026: (mejor longitud, t_CC)
ABAQUS_EJ2B = (2.178787878787879, 3.768753961923839)   # ejecucion del 04/12/2026, mismos datos

# Leido el 07/12/2026 de los ODB del ejemplo 1 que ya existian (14/11/2026), sin resolver nada:
#   - el factor tensional de la grieta de longitud 3.5 coincide con ABAQUS_EJ1: ahi manda la tension;
#   - energia de deformacion ALLSE del modelo sin grieta y con ella, a carga de referencia.
#     ALLSE es salida de historia y Abaqus la guarda en precision simple.
ABAQUS_ALLSE = (0.8646920919418335, 0.7341938018798828)
ABAQUS_RE_35 = ABAQUS_ALLSE[0] - ABAQUS_ALLSE[1]       # energia liberada con desplazamiento impuesto

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'figuras')

# Newman (1971), NASA TN D-6376, Tabla I, columna de traccion uniaxial: (a/R, F_N) con K = S*sqrt(pi*a)*F_N,
# donde a es la semilongitud medida desde el centro del taladro. Leida del informe original.
NEWMAN_1971 = (
    (1.01, 0.3256), (1.02, 0.4514), (1.04, 0.6082), (1.06, 0.7104), (1.08, 0.7843), (1.10, 0.8400),
    (1.15, 0.9322), (1.20, 0.9851), (1.25, 1.0168), (1.30, 1.0358), (1.40, 1.0536), (1.50, 1.0582),
    (1.60, 1.0571), (1.80, 1.0495), (2.00, 1.0409), (2.20, 1.0336), (2.50, 1.0252), (3.00, 1.0161),
    (4.00, 1.0077),
)

# Newman (1971), Tabla VII: las mismas dos grietas en una placa rectangular de relacion alto/ancho 2, a traccion
# uniaxial: {2R/W: ((2a/W, F_N), ...)} con a medida desde el centro. Leida del informe original. La fila
# 2a/W = 0.30 de 2R/W = 0.25 se ha leido sobre la imagen de la pagina: el texto reconocido de la copia no es legible ahi.
NEWMAN_1971_VII = {
    0.25: ((0.26, 0.6593), (0.27, 0.8510), (0.28, 0.9605), (0.29, 1.0304), (0.30, 1.0776), (0.35, 1.1783), (0.40, 1.2156),
           (0.50, 1.2853), (0.60, 1.3965), (0.70, 1.5797), (0.80, 1.9044), (0.85, 2.1806), (0.90, 2.6248)),
    0.50: ((0.51, 0.6527), (0.52, 0.8817), (0.525, 0.9630), (0.53, 1.0315), (0.54, 1.1426), (0.55, 1.2301),
           (0.60, 1.5026), (0.70, 1.8247), (0.78, 2.1070), (0.85, 2.4775), (0.90, 2.9077)),
}


def kirsch(x):
    """sigma_yy / sigma_inf sobre el ligamento y = 0, x >= R (placa infinita, traccion uniaxial)."""
    r = R / np.asarray(x, dtype=float)
    return 1.0 + 0.5 * r ** 2 + 1.5 * r ** 4


def f_ajuste(a):
    """Ajuste cerrado de F: exacto en a -> 0 (1.1215 * 3) y en a -> infinito (1). Solo como comparacion."""
    s = np.asarray(a, dtype=float) / (R + np.asarray(a, dtype=float))
    return 0.5 * (3.0 - s) * (1.0 + 1.243 * (1.0 - s) ** 3)


def tabla_newman():
    """Tabla de Newman con la normalizacion de este script: (c/R, F) con K = sigma*sqrt(pi*c)*F, c desde el borde."""
    c = np.array([ar - 1.0 for ar, _ in NEWMAN_1971])
    f = np.array([fn * math.sqrt(ar / (ar - 1.0)) for ar, fn in NEWMAN_1971])
    return c, f


def f_newman(a):
    """F de la tabla de Newman. Se interpola en s el cociente tabla/ajuste, que vale 1 en s = 0 y en s = 1."""
    a = np.asarray(a, dtype=float)
    c, f = tabla_newman()
    s_nodos = np.concatenate(([0.0], c / (1.0 + c), [1.0]))
    cociente = np.concatenate(([1.0], f / f_ajuste(c * R), [1.0]))
    return f_ajuste(a) * np.interp(a / (R + a), s_nodos, cociente)


FACTORES = {'newman': f_newman, 'ajuste': f_ajuste}


def factor_ancho(a_total, radio, ancho, correccion='dos_factores'):
    """Correccion de ancho finito de K_I para dos grietas simetricas que salen de un taladro centrado.

    a_total es la semilongitud medida desde el centro del taladro y ancho el ancho total de la placa.
      'secante':      sqrt(sec(pi*a_total/ancho)), la de una grieta central.
      'dos_factores': la anterior por sqrt(sec(pi*radio/ancho)). Es la ecuacion 62 de Newman y Raju (1984) con
                      n = 2 y a/t -> 1. Esa ecuacion pertenece a un ajuste para grietas superficiales
                      semielipticas, dado para (radio + grieta)/semiancho < 0.5; esa condicion es del ajuste
                      tridimensional y no acredita la validez para la grieta pasante.
    """
    if correccion not in ('dos_factores', 'secante'):
        raise ValueError('correccion debe ser "dos_factores" o "secante": %r' % (correccion,))
    a_total = np.asarray(a_total, dtype=float)
    if not (np.all(np.isfinite(a_total)) and np.all(a_total >= 0.0) and np.all(a_total < 0.5 * ancho)
            and 0.0 <= radio < 0.5 * ancho):
        raise ValueError('la semilongitud y el radio deben estar en [0, ancho/2)')
    fw = 1.0 / np.sqrt(np.cos(math.pi * a_total / ancho))
    if correccion == 'dos_factores':
        fw = fw / math.sqrt(math.cos(math.pi * radio / ancho))
    return fw


def comprobar_ancho_finito():
    """Cociente placa finita / placa infinita de la tabla VII de Newman frente a las dos correcciones.

    Devuelve filas (2R/W, 2a/W, a/R, cociente de la tabla, secante, dos factores).
    """
    filas = []
    for dos_r_w, tabla in sorted(NEWMAN_1971_VII.items()):
        for dos_a_w, f_finita in tabla:
            ar = dos_a_w / dos_r_w                       # a/R, con a desde el centro
            c = ar - 1.0                                 # grieta desde el borde, en radios
            f_infinita = float(f_newman(c * R)) * math.sqrt(c / (1.0 + c))
            filas.append((dos_r_w, dos_a_w, ar, f_finita / f_infinita,
                          float(factor_ancho(0.5 * dos_a_w, 0.5 * dos_r_w, 1.0, 'secante')),
                          float(factor_ancho(0.5 * dos_a_w, 0.5 * dos_r_w, 1.0, 'dos_factores'))))
    return filas


class PlacaConTaladro(object):
    """Curvas t_SC(l), t_EC(l), G(l) y G_inc(l) del modelo semianalitico."""

    def __init__(self, ancho_finito=True, control_desplazamiento=True, n=60001, a_max=8.9, factor='newman',
                 correccion_ancho='dos_factores'):
        self.ancho_finito = ancho_finito
        self.control_desplazamiento = control_desplazamiento
        self.factor = factor
        self.correccion_ancho = correccion_ancho
        self.a = np.linspace(0.0, a_max, n)

        # Tension remota del modelo sin grieta a carga de referencia (t = 1)
        kappa = 1.5 * math.pi * R ** 2 / (B * H) if ancho_finito else 0.0   # flexibilidad del taladro
        self.sigma0 = E * DELTA / (H * (1.0 + kappa))
        # Reescalado de Kirsch: la resultante en el ligamento [R, B] debe valer sigma0 * B.
        # La integral de 1 + R^2/(2x^2) + 3R^4/(2x^4) entre R y B es B - R^2/(2B) - R^4/(2B^3).
        if ancho_finito:
            self.c_w = B / (B - R ** 2 / (2.0 * B) - R ** 4 / (2.0 * B ** 3))
        else:
            self.c_w = 1.0

        # Tasa de liberacion de energia diferencial a carga muerta sigma0 (por grieta)
        fw = np.ones_like(self.a)
        if ancho_finito:
            fw = factor_ancho(R + self.a, R, 2.0 * B, correccion_ancho)
        k1 = self.sigma0 * np.sqrt(math.pi * self.a) * FACTORES[factor](self.a) * fw
        g_p = k1 ** 2 / E
        re_p = _trapecio_acumulado(g_p, self.a)

        if control_desplazamiento:
            u0 = 0.5 * self.sigma0 * B * DELTA          # energia elastica de la media placa
            self.re = re_p / (1.0 + re_p / u0)
            self.g = g_p / (1.0 + re_p / u0) ** 2
        else:
            self.re = re_p
            self.g = g_p

    # -- magnitudes a carga de referencia (t = 1) ------------------------------------
    def tension(self, l):
        """Tension normal sin grieta en la punta candidata (minimo del camino, Kirsch decrece)."""
        return self.sigma0 * self.c_w * kirsch(R + self._en_dominio(l))

    def _en_dominio(self, l):
        l = np.asarray(l, dtype=float)
        if not np.all(np.isfinite(l)) or np.any(l < 0.0) or np.any(l > self.a[-1]):
            raise ValueError('longitud fuera del dominio tabulado [0, %g]' % self.a[-1])
        return l

    def energia(self, l):
        """Energia liberada. Por debajo del primer nudo es cuadratica en l; despues se interpola la tabla."""
        l = self._en_dominio(l)
        a1 = self.a[1]
        return np.where(l < a1, self.re[1] * (l / a1) ** 2, np.interp(l, self.a, self.re))

    def g_diferencial(self, l):
        return np.interp(self._en_dominio(l), self.a, self.g)

    def g_incremental(self, l):
        """RE(l) / l. En l = 0 vale su limite, cero."""
        l = self._en_dominio(l)
        with np.errstate(divide='ignore', invalid='ignore'):
            g = self.energia(l) / l
        return np.where(l > 0.0, g, 0.0)

    # -- factores de carga criticos ---------------------------------------------------
    def t_sc(self, l):
        return SIGMAC / self.tension(l)

    def t_ec(self, l):
        """sqrt(Gc l / RE(l)). En l = 0 vale su limite, infinito: una grieta nula no libera energia."""
        l = self._en_dominio(l)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.sqrt(GC * l / self.energia(l))
        return np.where(l > 0.0, t, np.inf)

    def t_cc(self, l):
        return np.maximum(self.t_sc(l), self.t_ec(l))

    def optimo(self, lo=1.0e-3, hi=8.5):
        """Minimo de t_CC en [lo, hi], que se supone en el cruce t_SC = t_EC.

        Hace dos comprobaciones y lanza un error si alguna falla: que t_EC decrece en el cruce, y que ningun punto
        de una rejilla fina del mismo intervalo queda por debajo del cruce. La primera es local; la segunda descarta
        un valle en otro sitio, con la resolucion de la rejilla.
        """
        h = lambda l: math.log(self.t_sc(l)) - math.log(self.t_ec(l))
        lc = biseccion(h, lo, hi, 1.0e-10)[0]
        tc = float(self.t_cc(lc))
        d = 1.0e-4
        if not float(self.t_ec(lc + d)) < float(self.t_ec(lc - d)):
            raise ValueError('t_EC no decrece en el cruce (l = %.4f): el minimo de t_CC no esta en el' % lc)
        rejilla = np.linspace(lo, hi, 40001)
        if float(np.min(self.t_cc(rejilla))) < tc * (1.0 - 1.0e-9):
            raise ValueError('hay puntos de [%g, %g] por debajo del cruce: el minimo de t_CC no esta en el' % (lo, hi))
        return lc, tc


def _trapecio_acumulado(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


# ----------------------------------------------------------------------------
# Algoritmos escalares de demostracion. Cada llamada a la funcion = 1 analisis FE.
# Devuelven (solucion, lista de abscisas evaluadas en orden).
# Los metodos de raiz evaluan los dos extremos del intervalo inicial; la seccion aurea solo evalua puntos interiores.
# Paran cuando el intervalo que acota la solucion mide xtol o menos; Illinois y Brent paran tambien si dan con una
# raiz exacta, aunque el intervalo siga abierto. Los signos se comparan sin multiplicar los valores, para que dos
# numeros muy pequenos del mismo signo no pasen por un cambio de signo. Agotar maxiter es un error, no una solucion.
# ----------------------------------------------------------------------------
def signo(x):
    return int(x > 0) - int(x < 0)


def _extremos(h, a, b):
    """Valores en los extremos. Devuelve (fa, fb, raiz): raiz es el extremo donde la funcion se anula, o None."""
    fa, fb = h(a), h(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        raise ValueError('La funcion no es finita en los extremos del intervalo')
    if fa == 0.0:
        return fa, fb, a
    if fb == 0.0:
        return fa, fb, b
    if signo(fa) == signo(fb):
        raise ValueError('El intervalo no acota un cambio de signo')
    return fa, fb, None


def biseccion(h, a, b, xtol, maxiter=200):
    fa, fb, raiz = _extremos(h, a, b)
    xs = [a, b]
    if raiz is not None:
        return raiz, xs
    for _ in range(maxiter):
        if (b - a) <= xtol:
            return 0.5 * (a + b), xs
        m = 0.5 * (a + b)
        fm = h(m)
        xs.append(m)
        if signo(fa) * signo(fm) <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    raise RuntimeError('biseccion: no ha cerrado el intervalo en %d iteraciones' % maxiter)


def illinois(h, a, b, xtol, maxiter=200):
    """Regula falsi modificada (Illinois): mantiene el intervalo y evita el estancamiento."""
    fa, fb, raiz = _extremos(h, a, b)
    xs = [a, b]
    if raiz is not None:
        return raiz, xs
    lado = 0
    c = a
    for _ in range(maxiter):
        if abs(b - a) <= xtol:
            return c, xs
        c = (a * fb - b * fa) / (fb - fa)             # signos opuestos: el denominador no se anula
        if not (min(a, b) < c < max(a, b)):
            c = 0.5 * (a + b)                         # el redondeo ha sacado el punto del intervalo
        fc = h(c)
        xs.append(c)
        if fc == 0.0:
            return c, xs
        if signo(fc) == signo(fb):
            b, fb = c, fc
            if lado == -1:
                fa *= 0.5
            lado = -1
        else:
            a, fa = c, fc
            if lado == 1:
                fb *= 0.5
            lado = 1
    raise RuntimeError('illinois: no ha cerrado el intervalo en %d iteraciones' % maxiter)


def brent_raiz(h, a, b, xtol, maxiter=200):
    """Metodo de Brent (1973) para raices: interpolacion cuadratica inversa + secante + biseccion."""
    fa, fb, raiz = _extremos(h, a, b)
    xs = [a, b]
    if raiz is not None:
        return raiz, xs
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if signo(fb) * signo(fc) > 0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * np.finfo(float).eps * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b, xs
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b += d if abs(d) > tol1 else math.copysign(tol1, xm)
        fb = h(b)
        xs.append(b)
    raise RuntimeError('brent_raiz: no ha cerrado el intervalo en %d iteraciones' % maxiter)


def seccion_aurea(f, a, b, xtol, maxiter=200):
    """Minimizacion por seccion aurea de una funcion estrictamente unimodal (no necesita suavidad).

    Si los dos puntos interiores empatan, descarta el tramo izquierdo: con hombros planos puede perder el minimo.
    El prototipo de 'crossing' usa otra variante, que parte de una terna y conserva siempre el mejor punto evaluado.
    """
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)
    xs = [c, d]
    for _ in range(maxiter):
        if abs(b - a) <= xtol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
            xs.append(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
            xs.append(d)
    return 0.5 * (a + b), xs


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def figura_curvas(modelo, lc, tc):
    l = np.linspace(0.03, 5.5, 800)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(l, modelo.t_sc(l), color='tab:blue', lw=1.6, label=r'$t_{SC}(l)$  criterio tensional')
    ax.plot(l, modelo.t_ec(l), color='tab:red', lw=1.6, label=r'$t_{EC}(l)$  criterio energético')
    ax.plot(l, modelo.t_cc(l), color='k', lw=3.0, alpha=0.35, label=r'$t_{CC}(l)=\max(t_{SC},t_{EC})$')
    ax.plot([lc], [tc], 'o', color='k', ms=8, zorder=5,
            label='óptimo semianalítico: $l_c$ = %.3f, $t_c$ = %.3f' % (lc, tc))
    ax.plot([ABAQUS_EJ2[0]], [ABAQUS_EJ2[1]], 's', color='tab:green', ms=8, zorder=6,
            label='Abaqus, ejemplo 2, ejecución del 21/11: L = %.3f, t = %.3f' % ABAQUS_EJ2)
    ax.plot([ABAQUS_EJ2B[0]], [ABAQUS_EJ2B[1]], 'D', color='tab:olive', ms=7, zorder=6,
            label='Abaqus, ejemplo 2, ejecución del 04/12: L = %.3f, t = %.3f' % ABAQUS_EJ2B)
    ax.plot([ABAQUS_EJ1[0]], [ABAQUS_EJ1[1]], '^', color='tab:orange', ms=8, zorder=6,
            label='Abaqus, ejemplo 1 (grieta fija): L = %.1f, t = %.3f; manda la tensión' % ABAQUS_EJ1)
    t_ec_abaqus = math.sqrt(GC * ABAQUS_EJ1[0] / ABAQUS_RE_35)
    ax.plot([ABAQUS_EJ1[0]], [t_ec_abaqus], 'v', color='tab:red', ms=8, zorder=6, markeredgecolor='k',
            label='Abaqus, ejemplo 1: $t_{EC}$ = %.3f, de la energía de los ODB' % t_ec_abaqus)
    ax.axvspan(L_MIN, L_MAX, color='0.93', zorder=0)
    ax.text(0.5 * (L_MIN + L_MAX), 0.25, 'intervalo de búsqueda del ejemplo 2: [%.1f, %.1f]' % (L_MIN, L_MAX),
            fontsize=8.5, color='0.35', ha='center')
    ax.set_xlim(0.0, 5.5)
    ax.set_ylim(0.0, 8.0)
    ax.set_xlabel('longitud de la grieta candidata  $l$  (unidades del modelo)')
    ax.set_ylabel('factor de carga crítico  $t$')
    ax.set_title('Criterio Acoplado en la placa con taladro: modelo semianalítico frente a Abaqus')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8.2, ncol=1, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'cc-curvas-placa-taladro.png'), dpi=160)
    plt.close(fig)


def figura_g(modelo, lc, tc):
    l = np.linspace(0.02, 8.5, 1200)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(l, tc ** 2 * modelo.g_diferencial(l) / GC, color='tab:purple', lw=1.8,
            label=r'diferencial: $t_c^2\,G(l)/G_c$')
    ax.plot(l, tc ** 2 * modelo.g_incremental(l) / GC, color='tab:red', lw=1.8,
            label=r'incremental: $t_c^2\,G_{inc}(l)/G_c$, con $G_{inc}=RE(l)/l$')
    ax.axhline(1.0, color='k', lw=0.8, ls='--')
    ax.axvline(lc, color='0.4', lw=0.8, ls=':')
    ax.plot([lc], [1.0], 'o', color='k', ms=7, zorder=5)
    ax.annotate('iniciación: $G_{inc}(l_c)=G_c$', xy=(lc, 1.0), xytext=(lc + 0.6, 0.45),
                arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9)
    g_lc = tc ** 2 * float(modelo.g_diferencial(lc)) / GC
    ax.plot([lc], [g_lc], 'D', color='tab:purple', ms=7, zorder=5)
    ax.annotate('$G(l_c)$ = %.2f $G_c$ > $G_c$:\ncrecimiento inestable tras el salto' % g_lc,
                xy=(lc, g_lc), xytext=(0.35, 3.9),
                arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9)
    ax.set_xlim(0.0, 8.5)
    ax.set_ylim(0.0, max(3.0, 1.15 * float(np.max(tc ** 2 * modelo.g_diferencial(l) / GC))))
    ax.set_xlabel('longitud de grieta  $l$')
    ax.set_ylabel('tasa de liberación de energía / $G_c$  (a la carga crítica $t_c$)')
    ax.set_title('Tasa de liberación de energía incremental y diferencial a la carga crítica')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper center', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'g-incremental-vs-diferencial.png'), dpi=160)
    plt.close(fig)


def figura_iteraciones(modelo, lc, tc, xtol):
    h = lambda l: math.log(modelo.t_sc(l)) - math.log(modelo.t_ec(l))
    f = lambda l: float(modelo.t_cc(l))
    metodos = [
        ('bisección sobre $h(l)$', biseccion(h, L_MIN, L_MAX, xtol)[1], 'tab:gray', 'o'),
        ('Illinois sobre $h(l)$', illinois(h, L_MIN, L_MAX, xtol)[1], 'tab:blue', 's'),
        ('Brent (raíz) sobre $h(l)$', brent_raiz(h, L_MIN, L_MAX, xtol)[1], 'tab:red', 'D'),
        ('sección áurea sobre $t_{CC}(l)$', seccion_aurea(f, L_MIN, L_MAX, xtol)[1], 'tab:green', '^'),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    resumen = []
    for nombre, xs, color, marca in metodos:
        mejor_t, err_t, err_l = float('inf'), [], []
        mejor_l = xs[0]
        for x in xs:
            t = f(x)
            if t < mejor_t:
                mejor_t, mejor_l = t, x
            err_t.append(max((mejor_t - tc) / tc, 1.0e-12))
            err_l.append(max(abs(mejor_l - lc), 1.0e-12))
        n = np.arange(1, len(xs) + 1)
        ax1.semilogy(n, err_t, marker=marca, color=color, lw=1.2, ms=4, label=nombre)
        ax2.semilogy(n, err_l, marker=marca, color=color, lw=1.2, ms=4, label=nombre)
        resumen.append((nombre, len(xs), err_t[-1], err_l[-1], xs))
    # Mejor resultado alcanzable con la rejilla fija de 100 candidatos de la optimizacion actual
    rejilla = np.linspace(L_MIN, L_MAX, 100)
    k = int(np.argmin(modelo.t_cc(rejilla)))
    err_rejilla_t = (float(modelo.t_cc(rejilla[k])) - tc) / tc
    err_rejilla_l = abs(rejilla[k] - lc)
    etiqueta_rejilla = 'mejor punto de la rejilla fija de 100 candidatos'
    fondo = dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0)
    ax1.axhline(err_rejilla_t, color='k', ls='--', lw=0.9)
    ax1.text(20.3, err_rejilla_t * 1.35, etiqueta_rejilla, fontsize=7.5, ha='right', bbox=fondo)
    ax2.axhline(err_rejilla_l, color='k', ls='--', lw=0.9)
    ax2.text(20.3, err_rejilla_l * 1.35, etiqueta_rejilla, fontsize=7.5, ha='right', bbox=fondo)
    ax2.axhline(xtol, color='0.5', ls=':', lw=0.9)
    ax2.text(20.3, xtol * 0.55, 'tolerancia pedida en $l$ = %.3g' % xtol, fontsize=7.5, color='0.35', ha='right')
    for ax, ylabel in ((ax1, 'error relativo en $t_c$ del mejor punto evaluado'),
                       (ax2, 'error absoluto en $l_c$ del mejor punto evaluado')):
        ax.set_xlabel('número de evaluaciones del criterio energético (análisis FE con grieta)')
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks(range(1, 21))
        ax.tick_params(axis='x', labelsize=7)
        ax.grid(True, which='both', alpha=0.25)
    ax1.legend(fontsize=8, loc='upper right')
    fig.suptitle('Convergencia de métodos escalares sobre el modelo semianalítico (intervalo [0.1, 5.0])',
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'convergencia-metodos-escalares.png'), dpi=160)
    plt.close(fig)
    return resumen, (rejilla[k], err_rejilla_t, err_rejilla_l)


def longitud_efectiva(l, paso):
    """Menor multiplo de paso que es mayor o igual que l. Es la unica cuantizacion de los dos scripts.

    El multiplo se busca con el mismo producto k * paso con el que luego se usa, sin restar una holgura fija: asi
    una longitud apenas mayor que un multiplo pasa al escalon siguiente y un multiplo exacto se queda en el suyo.
    """
    l = float(l)
    k = int(math.ceil(l / paso))
    while (k - 1) * paso >= l:
        k -= 1
    while k * paso < l:
        k += 1
    return k * paso


def figura_escalonado(modelo, lc, tc, h_malla):
    """Ilustracion sintetica: efecto de cuantizar la longitud efectiva de grieta a la malla.

    Dos modelos. Diente de sierra: la energia liberada usa la longitud efectiva y la disipada la nominal;
    es lo que haria el codigo actual, porque evaluate_DE mide la longitud sobre el camino. Escalera: las dos
    energias usan la longitud efectiva.
    """
    l = np.linspace(lc - 0.35, lc + 0.35, 2800)
    l_ef = np.array([longitud_efectiva(x, h_malla) for x in l])
    t_ec_sierra = np.sqrt(GC * l / modelo.energia(l_ef))
    t_ec_escalera = modelo.t_ec(l_ef)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(l, modelo.t_sc(l), color='tab:blue', lw=1.4, label=r'$t_{SC}(l)$')
    ax.plot(l, modelo.t_ec(l), color='tab:red', lw=1.0, ls='--', label=r'$t_{EC}(l)$ ideal (suave)')
    ax.plot(l, t_ec_sierra, color='tab:red', lw=1.4,
            label=r'diente de sierra: $\sqrt{G_c\,l/RE(l_{ef})}$, paso $d$ = %.2f' % h_malla)
    ax.plot(l, t_ec_escalera, color='tab:purple', lw=1.0, ls=':',
            label=r'escalera: $\sqrt{G_c\,l_{ef}/RE(l_{ef})}$')
    ax.plot(l, np.maximum(modelo.t_sc(l), t_ec_sierra), color='k', lw=3.0, alpha=0.3,
            label=r'$t_{CC}(l)$ con el diente de sierra')
    ax.set_xlabel('longitud nominal de la grieta candidata  $l$')
    ax.set_ylabel('factor de carga crítico  $t$')
    ax.set_title('Ilustración sintética (hipótesis a verificar en Abaqus): escalonado de $t_{EC}$')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'escalonado-sintetico.png'), dpi=160)
    plt.close(fig)
    # Separacion de la curva suave y salto entre dientes: limites laterales exactos en los bordes de diente de la
    # ventana, no el maximo de las muestras dibujadas. En el borde k*d el diente vale lo que la curva suave; justo
    # a su derecha la longitud efectiva pasa a (k + 1)*d.
    amplitud = salto = 0.0
    for k in range(int(math.ceil(l[0] / h_malla)), int(math.floor(l[-1] / h_malla)) + 1):
        borde = k * h_malla
        if not (l[0] <= borde < l[-1]):
            continue
        suave = float(modelo.t_ec(borde))
        derecha = math.sqrt(GC * borde / float(modelo.energia((k + 1) * h_malla)))
        amplitud = max(amplitud, 1.0 - derecha / suave)
        salto = max(salto, (suave - derecha) / tc)
    # Junto al cruce: lo que sube t_EC dentro de un diente y lo que se separa, como mucho, de la curva suave
    subida = 0.5 * math.log(1.0 + h_malla / lc)
    sesgo = 1.0 - math.sqrt(float(modelo.energia(lc)) / float(modelo.energia(lc + h_malla)))
    return amplitud, salto, subida, sesgo


def main():
    if not os.path.isdir(FIG_DIR):
        os.makedirs(FIG_DIR)

    print('## Variantes del modelo semianalitico\n')
    print('| Variante | sigma0 | l_c | t_c | dif. t_c vs Abaqus ej. 2 | t_CC(3.5) | dif. vs Abaqus ej. 1 |')
    print('|---|---|---|---|---|---|---|')
    variantes = [
        ('Placa infinita, carga muerta', False, False, 'newman', 'dos_factores'),
        ('Placa infinita, control en desplazamiento', False, True, 'newman', 'dos_factores'),
        ('Ancho finito, carga muerta', True, False, 'newman', 'dos_factores'),
        ('Ancho finito, control en desplazamiento', True, True, 'newman', 'dos_factores'),
        ('La anterior, con la secante simple (version del 7 de diciembre)', True, True, 'newman', 'secante'),
        ('La anterior, ademas con el ajuste cerrado de F (version del 4 de diciembre)', True, True, 'ajuste', 'secante'),
    ]
    for nombre, af, cd, factor, ancho in variantes:
        m = PlacaConTaladro(ancho_finito=af, control_desplazamiento=cd, factor=factor, correccion_ancho=ancho)
        lc, tc = m.optimo()
        t35 = float(m.t_cc(3.5))
        print('| %s | %.3f | %.4f | %.4f | %+.2f %% | %.4f | %+.2f %% |' % (
            nombre, m.sigma0, lc, tc, 100.0 * (tc - ABAQUS_EJ2[1]) / ABAQUS_EJ2[1],
            t35, 100.0 * (t35 - ABAQUS_EJ1[1]) / ABAQUS_EJ1[1]))

    print('\n## Factor F: tabla de Newman (1971) frente al ajuste cerrado\n')
    print('| c/R | F de la tabla | F del ajuste | diferencia |')
    print('|---|---|---|---|')
    c_tab, f_tab = tabla_newman()
    for c, f in zip(c_tab, f_tab):
        fa = float(f_ajuste(c * R))
        print('| %.2f | %.4f | %.4f | %+.2f %% |' % (c, f, fa, 100.0 * (fa - f) / f))
    dif = (f_ajuste(c_tab * R) - f_tab) / f_tab
    print('\n- desviacion del ajuste: de %+.2f %% (c/R = %.2f) a %+.2f %% (c/R = %.2f)' % (
        100.0 * dif.max(), c_tab[dif.argmax()], 100.0 * dif.min(), c_tab[dif.argmin()]))

    print('\n## Correccion de ancho finito frente a la tabla VII de Newman (1971), placa de alto/ancho 2\n')
    print('| 2R/W | 2a/W | a/R | Tabla VII / placa infinita | Secante | dif. | Dos factores | dif. |')
    print('|---|---|---|---|---|---|---|---|')
    filas_ancho = comprobar_ancho_finito()
    for dos_r_w, dos_a_w, ar, exacto, simple, doble in filas_ancho:
        print('| %.2f | %.3f | %.2f | %.4f | %.4f | %+.1f %% | %.4f | %+.1f %% |' % (
            dos_r_w, dos_a_w, ar, exacto, simple, 100.0 * (simple - exacto) / exacto,
            doble, 100.0 * (doble - exacto) / exacto))
    for dos_r_w in sorted(NEWMAN_1971_VII):
        d_s = [100.0 * (f[4] - f[3]) / f[3] for f in filas_ancho if f[0] == dos_r_w]
        d_d = [100.0 * (f[5] - f[3]) / f[3] for f in filas_ancho if f[0] == dos_r_w]
        d_v = [100.0 * (f[5] - f[3]) / f[3] for f in filas_ancho if f[0] == dos_r_w and f[1] < 0.5 - 1.0e-9]
        if d_v:
            rango = 'de %+.1f %% a %+.1f %% en las %d filas con 2a/W < 0.5' % (min(d_v), max(d_v), len(d_v))
        else:
            rango = 'ninguna fila con 2a/W < 0.5'
        print('- 2R/W = %.2f, %d filas: secante de %+.1f %% a %+.1f %%; dos factores de %+.1f %% a %+.1f %% (%s)' % (
            dos_r_w, len(d_d), min(d_s), max(d_s), min(d_d), max(d_d), rango))
    print('- en la placa del ejemplo 2R/W = %.2f: el primer factor vale %.4f en K_I y %.4f en G' % (
        R / B, float(factor_ancho(R, R, 2.0 * B)) / float(factor_ancho(R, R, 2.0 * B, 'secante')),
        (float(factor_ancho(R, R, 2.0 * B)) / float(factor_ancho(R, R, 2.0 * B, 'secante'))) ** 2))
    print('- 2a/W < 0.5 es la condicion (r + c)/b < 0.5 del ajuste de 1984 para grietas superficiales; en la placa del '
          'ejemplo equivale a l < %.1f. No es un rango de validez dado para la grieta pasante' % (0.5 * B - R))

    modelo = PlacaConTaladro(ancho_finito=True, control_desplazamiento=True)
    modelo_secante = PlacaConTaladro(ancho_finito=True, control_desplazamiento=True, correccion_ancho='secante')
    modelo_ajuste = PlacaConTaladro(ancho_finito=True, control_desplazamiento=True, factor='ajuste',
                                    correccion_ancho='secante')
    lc, tc = modelo.optimo(L_MIN, L_MAX)
    g_lc = tc ** 2 * float(modelo.g_diferencial(lc)) / GC
    pend_ec = (float(modelo.t_ec(lc + 1e-4)) - float(modelo.t_ec(lc - 1e-4))) / 2e-4
    pend_sc = (float(modelo.t_sc(lc + 1e-4)) - float(modelo.t_sc(lc - 1e-4))) / 2e-4
    print('\n## Modelo de referencia (ancho finito con dos factores, control en desplazamiento, F de Newman)\n')
    print('- c_w = %.7f ; sigma0 = %.4f ; U0 = %.6f' % (modelo.c_w, modelo.sigma0, 0.5 * modelo.sigma0 * B * DELTA))
    print('- l_c = %.4f, t_c = %.4f' % (lc, tc))
    print('- pendientes en el optimo: dt_SC/dl = %+.5f, dt_EC/dl = %+.5f (pico: signos opuestos)' % (pend_sc, pend_ec))
    print('- G(l_c) t_c^2 / Gc = %.3f  (mayor que 1: crecimiento inestable tras el salto)' % g_lc)
    print('- G_inc(l_c) t_c^2 / Gc = %.3f' % (tc ** 2 * float(modelo.g_incremental(lc)) / GC))
    print('- longitud caracteristica E Gc / sigma_c^2 = %.3f' % (E * GC / SIGMAC ** 2))
    print('- t_SC(l -> 0) = %.4f (criterio de tension maxima en el borde del taladro)' % float(modelo.t_sc(1e-9)))
    print('- carga a la que la grieta de longitud l_c empieza a crecer segun Griffith: t_c / sqrt(%.3f) = %.3f' % (
        g_lc, tc / math.sqrt(g_lc)))

    print('\n## Energia del ejemplo 1 leida de los ODB de Abaqus (L = 3.5, desplazamiento impuesto)\n')
    l35 = ABAQUS_EJ1[0]
    t_ec_abaqus = math.sqrt(GC * l35 / ABAQUS_RE_35)
    print('- ALLSE sin grieta = %.7f (modelo: U0 = %.7f, %+.3f %%)' % (
        ABAQUS_ALLSE[0], 0.5 * modelo.sigma0 * B * DELTA,
        100.0 * (0.5 * modelo.sigma0 * B * DELTA - ABAQUS_ALLSE[0]) / ABAQUS_ALLSE[0]))
    print('- RE = ALLSE sin grieta - ALLSE con grieta = %.6f  ->  t_EC = sqrt(Gc L / RE) = %.4f' % (ABAQUS_RE_35, t_ec_abaqus))
    print('| Modelo | RE(3.5) | diferencia | t_EC(3.5) | diferencia |')
    print('|---|---|---|---|---|')
    for nombre, m in (('referencia: dos factores y F de Newman', modelo), ('secante simple y F de Newman', modelo_secante),
                      ('secante simple y ajuste cerrado de F', modelo_ajuste)):
        re35, tec35 = float(m.energia(l35)), float(m.t_ec(l35))
        print('| %s | %.5f | %+.2f %% | %.4f | %+.2f %% |' % (
            nombre, re35, 100.0 * (re35 - ABAQUS_RE_35) / ABAQUS_RE_35, tec35, 100.0 * (tec35 - t_ec_abaqus) / t_ec_abaqus))
    print('- t_SC(3.5): Abaqus %.4f, modelo %.4f (%+.2f %%). Margen de la tension sobre la energia en Abaqus: %.1f %%' % (
        ABAQUS_EJ1[1], float(modelo.t_sc(l35)), 100.0 * (float(modelo.t_sc(l35)) - ABAQUS_EJ1[1]) / ABAQUS_EJ1[1],
        100.0 * (ABAQUS_EJ1[1] - t_ec_abaqus) / t_ec_abaqus))

    print('\n## Comparacion con las ejecuciones del ejemplo 2\n')
    # Las dos ejecuciones documentadas del ejemplo 2 en Abaqus: pendiente entre ambas frente a la de t_SC
    pend_abaqus = (ABAQUS_EJ2B[1] - ABAQUS_EJ2[1]) / (ABAQUS_EJ2B[0] - ABAQUS_EJ2[0])
    pend_modelo = (float(modelo.t_sc(ABAQUS_EJ2B[0])) - float(modelo.t_sc(ABAQUS_EJ2[0]))) / (ABAQUS_EJ2B[0] - ABAQUS_EJ2[0])
    print('- dos ejecuciones de Abaqus del ejemplo 2: diferencia de t = %.2f %%, de L = %.1f %%' % (
        100.0 * (ABAQUS_EJ2B[1] - ABAQUS_EJ2[1]) / ABAQUS_EJ2[1],
        100.0 * (ABAQUS_EJ2B[0] - ABAQUS_EJ2[0]) / ABAQUS_EJ2[0]))
    print('- pendiente entre ambas = %+.4f; pendiente de t_SC del modelo en ese tramo = %+.4f' % (pend_abaqus, pend_modelo))
    for nombre_ej, (l_ab, t_ab) in (('21/11', ABAQUS_EJ2), ('04/12', ABAQUS_EJ2B), ('ejemplo 1', ABAQUS_EJ1)):
        print('- Abaqus %s: t = %.4f en L = %.4f; modelo t_SC = %.4f (%+.2f %%), t_EC = %.4f, t_CC = %.4f (%+.2f %%); '
              'con la secante simple t_EC = %.4f, t_CC = %.4f (%+.2f %%); '
              'con la secante simple y el ajuste cerrado t_EC = %.4f, t_CC = %.4f (%+.2f %%)' % (
                  nombre_ej, t_ab, l_ab, float(modelo.t_sc(l_ab)),
                  100.0 * (float(modelo.t_sc(l_ab)) - t_ab) / t_ab, float(modelo.t_ec(l_ab)),
                  float(modelo.t_cc(l_ab)), 100.0 * (float(modelo.t_cc(l_ab)) - t_ab) / t_ab,
                  float(modelo_secante.t_ec(l_ab)), float(modelo_secante.t_cc(l_ab)),
                  100.0 * (float(modelo_secante.t_cc(l_ab)) - t_ab) / t_ab,
                  float(modelo_ajuste.t_ec(l_ab)), float(modelo_ajuste.t_cc(l_ab)),
                  100.0 * (float(modelo_ajuste.t_cc(l_ab)) - t_ab) / t_ab))
    # Cota que no depende del modelo: en L del 21/11, t_EC de Abaqus <= t_CC de Abaqus
    l21, t21 = ABAQUS_EJ2
    print('- en L = %.4f, t_EC del modelo / t_CC de Abaqus = %.5f (secante simple: %.5f)' % (
        l21, float(modelo.t_ec(l21)) / t21, float(modelo_secante.t_ec(l21)) / t21))
    # Sin redondear: como t_EC de Abaqus no supera a su t_CC, el exceso del modelo en el factor es una cota inferior;
    # si ademas DE = Gc L y RE > 0, la energia liberada del modelo queda por debajo en 1 - 1/cociente^2.
    for nombre_m, m in (('dos factores', modelo), ('secante simple', modelo_secante)):
        cociente = float(m.t_ec(l21)) / t21
        print('  %s: exceso en el factor energetico >= %.4f %%; defecto en la energia liberada >= %.4f %%' % (
            nombre_m, 100.0 * (cociente - 1.0), 100.0 * (1.0 - 1.0 / cociente ** 2)))
    print('- diferencia entre las dos ejecuciones de Abaqus, sin redondear: %.5f %%' % (
        100.0 * (ABAQUS_EJ2B[1] - ABAQUS_EJ2[1]) / ABAQUS_EJ2[1]))
    # Longitud de parada: primera longitud mayor que l_c donde G vuelve a valer Gc a carga t_c
    a = modelo.a[modelo.a > lc]
    ratio = tc ** 2 * modelo.g_diferencial(a) / GC
    bajo = np.where(ratio < 1.0)[0]
    if len(bajo):
        print('- parada (G = Gc a t_c) en l = %.3f de un ligamento de %.1f' % (a[bajo[0]], B - R))
    else:
        print('- no se encuentra parada hasta l = %.2f, de un ligamento de %.1f (el ultimo tramo no se evalua)' % (
            a[-1], B - R))

    figura_curvas(modelo, lc, tc)
    figura_g(modelo, lc, tc)
    xtol = 0.01
    resumen, rejilla = figura_iteraciones(modelo, lc, tc, xtol)
    print('\n## Convergencia de metodos escalares (tolerancia en l = %.3g, intervalo [%.1f, %.1f])\n' % (xtol, L_MIN, L_MAX))
    print('| Metodo | evaluaciones FE | error relativo en t_c | error en l_c |')
    print('|---|---|---|---|')
    for nombre, n, et, el, _ in resumen:
        print('| %s | %d | %.2e | %.2e |' % (nombre.replace('$', ''), n, et, el))
    print('| mejor punto de la rejilla fija de 100 candidatos (l = %.4f) | - | %.2e | %.2e |' % rejilla)
    amplitud, salto, subida, sesgo = figura_escalonado(modelo, lc, tc, 0.05)
    print('\n## Escalonado sintetico\n')
    print('- diente de sierra con paso 0.05, en la ventana dibujada (limites laterales en los bordes de diente): '
          'separacion maxima de la curva suave = %.2f %%; mayor salto entre dientes = %.2f %% de t_c' % (
              100.0 * amplitud, 100.0 * salto))
    print('- junto al cruce: subida de t_EC dentro de un diente, (1/2) ln(1 + d/l_c) = %.2f %%; '
          'separacion maxima de la curva suave = %.2f %% (aprox. (G/G_inc) d/(2 l_c) = %.2f %%)' % (
              100.0 * subida, 100.0 * sesgo, 100.0 * g_lc * 0.05 / (2.0 * lc)))
    print('\nFiguras guardadas en %s' % os.path.normpath(FIG_DIR))


if __name__ == '__main__':
    main()
