# -*- coding: utf-8 -*-
"""Prototipo de la estrategia 'crossing' para comprobar su pseudocodigo.

Sigue el apartado 7.2 de planning/03-fase1-optimizacion.md y lo ejercita sobre el modelo
semianalitico del Anexo A y sobre funciones sinteticas. Cuenta los lanzamientos de t_EC,
que en Abaqus serian analisis con grieta.

Es una herramienta de planificacion: no forma parte de src/ y no es la implementacion.
Requiere Python 3 con numpy y matplotlib (los usa el modulo del Anexo A). No ejecuta Abaqus.
Usa funciones que no existen en Python 2.7 (math.isfinite, importlib.util): la implementacion
de src/ no puede copiarlas tal cual.

Uso (desde la raiz del repositorio):
    python planning/anexos/prototipo_crossing.py

Que devuelve crossing(): un diccionario con las mismas claves en todas las salidas.
    escenario   lo que indica el punto devuelto: 'cruce', 'valle energetico', 'sin cruce',
                'extremo inferior', 'indeterminado' o None si no hay punto.
    motivo      por que se paro: 'tolerancia', 'presupuesto agotado', 'resolucion insuficiente',
                'limite numerico', 'certificacion sin cerrar', 'no aplicable',
                'camino no admisible en tension' o 'sin candidato finito'.
    fase        en que fase se paro: 'entrada', 'barrido', 'cruce', 'sonda', 'valle',
                'certificacion' o 'fin'.
    converged   True solo si se hizo todo lo pedido y se alcanzo una de las dos tolerancias.
    respaldo    True si otra estrategia deberia seguir: presupuesto agotado antes de terminar
                la busqueda, o estrategia no aplicable.
    pendiente   lo que quedo sin comprobar: 'valle', 'certificacion'.
    n, n_cache  analisis lanzados (acaben bien o mal) y peticiones resueltas con la cache.
    l, t        punto devuelto y su factor observado; t_sup, su cota superior con el margen
                de ruido; clase, que criterio manda en el ('tension', 'energia', 'incierto').
    l_obs, t_obs  punto de menor factor observado, si es otro.
    a, b        ultimo punto donde manda la energia y primero donde manda la tension;
                a0, b0, los mismos antes de refinar; cierre, como se cerro el cruce
                ('carga', 'longitud', 'ruido', 'numerico').
    sonda       (punto, separacion) de la comprobacion de pendiente a la izquierda del cruce.
    valles      valles refinados: {punto final: como acabo}.
    dominio_pedido, dominio   intervalo pedido e intervalo donde t_SC es finito.
    brecha_cruce, brecha_a0, brecha_global   (U - L) / L, con U la cota superior del punto
                devuelto y L la cota inferior del criterio en [a, fin], en [a0, fin] y en
                todo el dominio. La tercera necesita que RE y DE no decrezcan con la longitud.
    re_compatible  si los puntos evaluados son compatibles con esa hipotesis (no la prueban).
    evaluadas   longitudes evaluadas, en orden.
"""
from __future__ import division, print_function

import bisect
import importlib.util
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True      # no dejar __pycache__ en la carpeta del plan
_AQUI = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('benchmark_semianalitico',
                                               os.path.join(_AQUI, 'benchmark_semianalitico.py'))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

ORO = 0.5 * (3.0 - math.sqrt(5.0))  # 0.382: fraccion de la seccion aurea
ETA_MAX = 1.0                       # un margen mayor ya no es un margen de ruido
INF = float('inf')


class SinPresupuesto(Exception):
    """Se ha pedido un analisis nuevo con el presupuesto agotado."""


class NoAplicable(Exception):
    """Dos valores de t_SC contradicen que no decrezca con la longitud."""


def clave_cache(l):
    """Clave de la cache: la longitud redondeada a 12 cifras significativas (no a 12 decimales)."""
    return float('%.12g' % float(l))


def _entero(valor, nombre, minimo):
    if isinstance(valor, bool) or not isinstance(valor, (int, np.integer)) or valor < minimo:
        raise ValueError('%s debe ser un entero mayor o igual que %d: %r' % (nombre, minimo, valor))
    return int(valor)


class Evaluador(object):
    """Envuelve t_EC con cache, contador y presupuesto: cada lanzamiento nuevo es un analisis con grieta.

    La funcion devuelve t_EC o el par (t_EC, DE). Sin DE, la energia disipada se toma proporcional a la longitud.
    Un factor energetico infinito se admite: esa grieta no libera energia. Uno nulo, negativo o que no sea un
    numero es un fallo de la evaluacion y se rechaza.

    La clave de la cache solo sirve para encontrar un registro. La funcion se evalua en la longitud pedida y el
    registro guarda esa longitud exacta; si otra peticion cae en la misma clave, se devuelve el registro que ya
    habia, con su longitud. Un lanzamiento consume presupuesto aunque falle.
    """

    def __init__(self, t_ec, presupuesto):
        self._f = t_ec
        self.presupuesto = _entero(presupuesto, 'presupuesto', 1)
        self.registros = {}         # clave -> (longitud exacta, t_EC, DE)
        self.orden = []             # longitudes evaluadas con exito, en orden
        self.lanzados = 0           # analisis iniciados, acaben bien o mal
        self.aciertos = 0           # peticiones resueltas con la cache

    def __call__(self, l):
        """Longitud del registro que corresponde a l. Lanza el analisis si no hay registro."""
        clave = clave_cache(l)
        if clave in self.registros:
            self.aciertos += 1
            return self.registros[clave][0]
        if self.lanzados >= self.presupuesto:
            raise SinPresupuesto()
        self.lanzados += 1
        l = float(l)
        salida = self._f(l)
        valor, disipada = (salida if isinstance(salida, tuple) else (salida, l))
        valor, disipada = float(valor), float(disipada)
        if not valor > 0.0:
            raise ValueError('t_EC(%r) = %r: el factor energetico debe ser positivo' % (l, valor))
        if not (disipada > 0.0 and math.isfinite(disipada)):
            raise ValueError('DE(%r) = %r: la energia disipada debe ser positiva y finita' % (l, disipada))
        self.registros[clave] = (l, valor, disipada)
        self.orden.append(l)
        return l

    @property
    def n(self):
        return self.lanzados


def tension_minima(xs, sigmas, l):
    """Minimo de la tension normal en [xs[0], l] para un perfil lineal a trozos de nudos (xs, sigmas).

    Primero se interpola la tension en l y despues se actualiza el minimo de los nudos anteriores.
    Interpolar entre los minimos acumulados de los dos nudos vecinos da otro numero, que no es el minimo del perfil.
    """
    xs = np.asarray(xs, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    if not (xs[0] <= l <= xs[-1]):
        raise ValueError('longitud fuera del perfil')
    anteriores = int(np.searchsorted(xs, l, side='right'))
    return min(float(np.min(sigmas[:anteriores])), float(np.interp(l, xs, sigmas)))


def brent_pasos(a, fa, b, fb, xtol):
    """Metodo de Brent para raices, paso a paso: produce el siguiente punto y recibe el valor de la funcion.

    Es el mismo algoritmo que benchmark_semianalitico.brent_raiz, escrito como generador para poder
    detenerlo con el criterio de parada de la estrategia. Termina cuando su intervalo se cierra a xtol
    o cuando da con una raiz exacta. Solo admite valores finitos.
    """
    signo = bench.signo
    c, fc = a, fa
    d = e = b - a
    while True:
        if signo(fb) * signo(fc) > 0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * np.finfo(float).eps * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return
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
        fb = yield b


def crossing(t_sc, t_ec, l_min, l_max, tol_l=0.01, tol_t=1.0e-3, eta=0.0, n0=4, presupuesto=30,
             certificar=False, celdas=True, estrechar=True):
    """Minimo de max(t_SC, t_EC) en [l_min, l_max]. t_sc es barata; cada t_ec nueva cuenta como un analisis.

    eta es una cota del error de ln t_EC: un numero, o una funcion de la longitud si el error cambia a lo largo del
    intervalo. celdas=True declara que la energia liberada y la disipada no decrecen con la longitud, como ocurre
    con grietas anidadas en un solido elastico; solo entonces se calcula la brecha global por celdas. Con
    certificar=True, al terminar se refinan las celdas hasta que esa brecha baja de tol_t, hasta que no se puede
    refinar mas o hasta que se acaba el presupuesto. Con estrechar=False, el refinamiento del cruce se detiene en
    el primer punto de signo incierto, sin acercar el intervalo a los bordes de la banda de ruido.
    """
    n0 = _entero(n0, 'n0', 2)
    presupuesto = _entero(presupuesto, 'presupuesto', 1)
    l_min, l_max, tol_l, tol_t = float(l_min), float(l_max), float(tol_l), float(tol_t)
    if not (math.isfinite(l_min) and math.isfinite(l_max) and 0.0 < l_min < l_max):
        raise ValueError('el intervalo debe cumplir 0 < l_min < l_max: [%r, %r]' % (l_min, l_max))
    if not (math.isfinite(tol_l) and math.isfinite(tol_t) and tol_l > 0.0 and tol_t > 0.0):
        raise ValueError('las dos tolerancias deben ser positivas y finitas')
    if clave_cache(l_max - tol_l) == clave_cache(l_max):
        raise ValueError('tol_l = %r no llega a la resolucion con la que se distinguen dos longitudes' % (tol_l,))
    margen = eta if callable(eta) else (lambda l, _valor=float(eta): _valor)

    def eta_en(l):
        valor = float(margen(l))
        if not (0.0 <= valor <= ETA_MAX):
            raise ValueError('el margen de ruido debe estar entre 0 y %g: %r en l = %r' % (ETA_MAX, valor, l))
        return valor

    eta_en(l_min)
    eta_en(l_max)

    def s_en(l):
        valor = float(t_sc(l))
        if not valor > 0.0:
            raise ValueError('t_SC debe ser positivo en todo el intervalo: un factor tensional nulo o negativo '
                             'es un error de entrada, no un caso que optimizar')
        return valor

    ev = Evaluador(t_ec, presupuesto)
    P = {}                          # longitud exacta -> datos del punto evaluado
    estado = {'fase': 'entrada', 'dominio': None, 'a0': None, 'b0': None, 'sonda': None, 'cert': None, 'mejor': None}
    cruces = {}                     # (a, b) -> como acabo el refinamiento de ese cruce
    valles = {}                     # punto final de cada valle refinado -> como acabo
    sondas = set()                  # extremos a ya sondeados

    def salida(motivo, respaldo=False, pendiente=()):
        """Diccionario de salida con todas las claves; resultado() rellena lo que dependa de los puntos."""
        return {'escenario': None, 'motivo': motivo, 'fase': estado['fase'], 'converged': motivo == 'tolerancia',
                'respaldo': respaldo, 'pendiente': tuple(pendiente), 'n': ev.lanzados, 'n_cache': ev.aciertos,
                'l': None, 't': None, 't_sup': None, 'clase': None, 'l_obs': None, 't_obs': None,
                'a': None, 'b': None, 'a0': estado['a0'], 'b0': estado['b0'], 'cierre': None,
                'sonda': estado['sonda'], 'valles': dict(valles), 'dominio_pedido': (l_min, l_max),
                'dominio': estado['dominio'], 'brecha_cruce': None, 'brecha_a0': None, 'brecha_global': None,
                're_compatible': None, 'evaluadas': list(ev.orden)}

    # ------------------------------------------------------------------------------------------------------
    # Perfil de t_SC. En la implementacion sale de una sola lectura del ODB y no decrece por construccion
    # (minimo acumulado de la tension). Aqui t_SC es una funcion y se muestrea en una malla auxiliar: la
    # comprobacion detecta descensos entre los puntos muestreados, no los que queden entre ellos.
    # ------------------------------------------------------------------------------------------------------
    malla = [float(x) for x in np.exp(np.linspace(math.log(l_min), math.log(l_max), 400))]
    malla[0], malla[-1] = l_min, l_max                  # los extremos, exactos
    perfil = [s_en(x) for x in malla]
    maximo = perfil[0]
    for valor in perfil[1:]:                            # sin tolerancia: pasar de infinito a finito tambien es decrecer
        if valor < maximo:
            return salida('no aplicable', respaldo=True)
        maximo = valor
    if not math.isfinite(perfil[0]):
        return salida('camino no admisible en tension')
    # Recorte: un perfil que no decrece solo puede ser infinito en un tramo final. Su frontera se busca por
    # biseccion entre el ultimo nudo finito y el primero infinito, hasta dos numeros consecutivos.
    l_fin = l_max
    if not math.isfinite(perfil[-1]):
        primero = next(i for i, valor in enumerate(perfil) if not math.isfinite(valor))
        lo, hi = malla[primero - 1], malla[primero]
        while True:
            m = 0.5 * (lo + hi)
            if not (lo < m < hi):
                break
            if math.isfinite(s_en(m)):
                lo = m
            else:
                hi = m
        l_fin = lo
    estado['dominio'] = (l_min, l_fin)
    conocidas_l = [x for x in malla if x <= l_fin]
    conocidas_s = perfil[:len(conocidas_l)]

    def registrar_tension(x, s):
        """Cada t_SC nuevo debe caber entre sus vecinos conocidos; si no, la estrategia no es aplicable."""
        i = bisect.bisect_left(conocidas_l, x)
        if i < len(conocidas_l) and conocidas_l[i] == x:
            return
        if (i > 0 and s < conocidas_s[i - 1]) or (i < len(conocidas_l) and s > conocidas_s[i]):
            raise NoAplicable()
        conocidas_l.insert(i, x)
        conocidas_s.insert(i, s)

    # ------------------------------------------------------------------------------------------------------
    # Puntos evaluados
    # ------------------------------------------------------------------------------------------------------
    def punto(l):
        """Evalua l (o recupera su registro) y devuelve la longitud exacta del punto."""
        x = ev(l)
        if x not in P:
            s = s_en(x)
            registrar_tension(x, s)
            _, e, de = ev.registros[clave_cache(x)]
            margen_x = eta_en(x)
            ln_s, ln_e = math.log(s), (math.log(e) if math.isfinite(e) else INF)
            if margen_x == 0.0:
                clase = 'tension' if s >= e else 'energia'      # comparacion directa: no depende del redondeo de los logaritmos
            elif ln_s - ln_e < -margen_x:
                clase = 'energia'
            elif ln_s - ln_e > margen_x:
                clase = 'tension'
            else:
                clase = 'incierto'
            P[x] = {'S': s, 'E': e, 'lnS': ln_s, 'lnE': ln_e, 'lnD': math.log(de), 'eta': margen_x, 'clase': clase}
            # Seguimiento del mejor punto evaluacion a evaluacion, como lo haria el despachador para avisar de que
            # hay que guardar el ODB de la candidata que pasa a ser la mejor.
            if math.isfinite(e):
                b = cruce()[1]
                if estado['mejor'] is None or orden(x, b) < orden(estado['mejor'], b):
                    estado['mejor'] = x
        return x

    def ln_obs(x):
        return max(P[x]['lnS'], P[x]['lnE'])

    def ln_sup(x):
        """Logaritmo de la cota superior del criterio en un punto evaluado, si ln t_EC lleva un error de hasta eta."""
        return max(P[x]['lnS'], P[x]['lnE'] + P[x]['eta'])

    def h(x):
        return P[x]['lnS'] - P[x]['lnE']                        # vale -inf si t_EC es infinito

    def brecha(ln_u, ln_l):
        """(U - L) / L a partir de los logaritmos. Si L es infinito, en ese tramo no hay nada mejor."""
        if ln_l == INF:
            return 0.0
        try:
            return max(0.0, math.expm1(ln_u - ln_l))
        except OverflowError:
            return INF

    def media(u, v):
        return math.exp(0.5 * (math.log(u) + math.log(v)))     # media geometrica, sin multiplicar u por v

    def distinguible(m, u, v):
        return u < m < v and clave_cache(m) not in (clave_cache(u), clave_cache(v))

    def finitos():
        return [x for x in P if math.isfinite(P[x]['lnE'])]

    def orden(x, b):
        """Clave que ordena los candidatos: menor cota superior del criterio; a igualdad, b (el punto mas corto
        donde manda la tension) si esta entre los empatados; si no, la grieta mas corta."""
        return (ln_sup(x), x != b, x)

    def ganador():
        b = cruce()[1]
        return min(finitos(), key=lambda x: orden(x, b))

    def cruce():
        """(a, b): b es el punto mas corto donde manda la tension; a, el mas largo a su izquierda donde manda la energia.

        Como t_SC no decrece, en b el criterio vale t_SC(b) y a su derecha no puede valer menos: un punto de
        tension nuevo a la izquierda de b lo sustituye.
        """
        tension = [x for x in P if P[x]['clase'] == 'tension']
        if not tension:
            return None, None
        b = min(tension)
        energia = [x for x in P if x < b and P[x]['clase'] == 'energia']
        return (max(energia) if energia else None), b

    def cerrado(a, b):
        if brecha(min(ln_sup(a), ln_sup(b)), P[a]['lnS']) <= tol_t:
            return 'carga'
        if (b - a) <= tol_l:
            return 'longitud'
        return None

    def cotas_por_celda():
        """[(ln de la cota inferior, u, v)] para cada celda entre puntos evaluados, o None.

        Si RE y DE no decrecen con la longitud, en [u, v] la energia disipada no baja de DE(u) y la liberada no
        sube de RE(v): t_CC(l) >= max(t_SC(u), sqrt(DE(u) / RE(v))). Con el margen, RE(v) puede ser hasta
        exp(2 eta) veces la observada, y la rama energetica lleva el factor exp(-eta).
        Devuelve None si los puntos evaluados son incompatibles con la hipotesis: DE decrece entre dos puntos, o
        la cota inferior de RE en algun punto anterior supera la cota superior en uno posterior. Se comparan todos
        los pares, no solo los vecinos. Que sean compatibles no prueba la hipotesis. Sin la hipotesis declarada
        (celdas=False) no hay cota por celdas.
        """
        if not celdas:
            return None
        xs = sorted(P)
        suelo = previa = -INF
        for x in xs:
            p = P[x]
            if p['lnD'] < previa:
                return None
            previa = p['lnD']
            ln_re = p['lnD'] - 2.0 * p['lnE']                   # -inf si t_EC es infinito
            if ln_re + 2.0 * p['eta'] < suelo - 1.0e-12:
                return None
            suelo = max(suelo, ln_re - 2.0 * p['eta'])
        cotas = []
        for u, v in zip(xs[:-1], xs[1:]):
            energetica = P[v]['lnE'] - P[v]['eta'] + 0.5 * (P[u]['lnD'] - P[v]['lnD'])
            cotas.append((max(P[u]['lnS'], energetica), u, v))
        if xs[-1] < l_fin:
            cotas.append((P[xs[-1]]['lnS'], xs[-1], l_fin))     # a la derecha del ultimo punto solo se conoce t_SC
        if not cotas:                                           # dominio de un solo punto
            cotas.append((max(P[xs[0]]['lnS'], P[xs[0]]['lnE'] - P[xs[0]]['eta']), xs[0], xs[0]))
        return cotas

    def resultado(motivo, respaldo=False, pendiente=()):
        out = salida(motivo, respaldo, pendiente)
        a, b = cruce()
        out.update(a=a, b=b, cierre=cruces.get((a, b)))
        candidatos = finitos()
        if not candidatos:
            return out
        w = ganador()
        # El punto devuelto es el ultimo que paso a ser el mejor: el ODB guardado en ese momento es el suyo.
        assert w == estado['mejor']
        o = min(candidatos, key=lambda x: (ln_obs(x), x != b, x))
        ln_u = ln_sup(w)
        out.update(l=w, t=max(P[w]['S'], P[w]['E']), t_sup=math.exp(ln_u), clase=P[w]['clase'],
                   l_obs=o, t_obs=max(P[o]['S'], P[o]['E']))
        if a is not None:
            out['brecha_cruce'] = brecha(ln_u, P[a]['lnS'])
        if estado['a0'] is not None:
            out['brecha_a0'] = brecha(ln_u, P[estado['a0']]['lnS'])
        if celdas:
            cotas = cotas_por_celda()
            out['re_compatible'] = cotas is not None
            if cotas:
                out['brecha_global'] = brecha(ln_u, min(cotas)[0])
        inciertos = any(P[x]['clase'] == 'incierto' for x in P if b is None or x < b)
        if b is not None and b == min(P):
            out['escenario'] = 'extremo inferior'
            out['brecha_global'] = brecha(ln_u, P[b]['lnS'])    # t_SC(l_min) acota todo el dominio, sin hipotesis
        elif respaldo or P[w]['clase'] == 'incierto' or (b is None and inciertos) or (b is not None and a is None):
            out['escenario'] = 'indeterminado'                  # busqueda sin terminar, o signo dentro del ruido
        elif b is None:
            out['escenario'] = 'sin cruce'
        elif w in (a, b):
            out['escenario'] = 'cruce'
        else:
            out['escenario'] = 'valle energetico'
        return out

    # ------------------------------------------------------------------------------------------------------
    # Fases
    # ------------------------------------------------------------------------------------------------------
    def refinar_cruce():
        """Estrecha [a, b] hasta cerrarlo. Devuelve 'carga', 'longitud', 'ruido' o 'numerico'.

        Mientras los signos son claros se usa Brent sobre h. Cuando aparece un punto de signo incierto, cerca del
        cruce h ya no se distingue del ruido y Brent deja de servir: se acercan a y b a los dos bordes de la banda
        de ruido por biseccion, entre a y el punto incierto mas corto y entre el mas largo y b. Se deja un lado
        cuando mide menos que tol_l o cuando t_SC cambia en el menos que tol_t; con los dos lados agotados, el
        cruce queda localizado hasta donde el ruido deja: 'ruido'.
        """
        estado['a0'], estado['b0'] = cruce()
        while True:
            a, b = cruce()
            fin = cerrado(a, b)
            if fin:
                return fin
            dentro = sorted(x for x in P if a < x < b and P[x]['clase'] == 'incierto')
            if dentro and not estrechar:
                return 'ruido'
            if dentro:
                lados = [(P[v]['lnS'] - P[u]['lnS'], u, v) for u, v in ((a, dentro[0]), (dentro[-1], b))
                         if (v - u) > tol_l and brecha(P[v]['lnS'], P[u]['lnS']) > tol_t]
                if not lados:
                    return 'ruido'
                _, u, v = max(lados)                            # el lado donde mas puede bajar la brecha
                m = 0.5 * (u + v)
                if not distinguible(m, u, v):
                    return 'ruido'
                punto(m)
                continue
            if not math.isfinite(h(a)) or h(a) >= 0.0:
                # En a no hay valor que interpolar: el factor energetico es infinito, o los dos logaritmos se
                # redondean al mismo numero. Biseccion en ln l.
                m = media(a, b)
                if not distinguible(m, a, b):
                    return 'numerico'
                punto(m)
                continue
            pasos = brent_pasos(a, h(a), b, h(b), tol_l)
            m = next(pasos, None)
            while m is not None and distinguible(m, a, b):
                x = punto(m)
                a, b = cruce()
                if (cerrado(a, b) or P[x]['clase'] == 'incierto' or not math.isfinite(h(x))
                        or (P[x]['clase'] == 'energia' and h(x) >= 0.0)):
                    break
                try:
                    m = pasos.send(h(x))
                except StopIteration:
                    m = None
            else:
                # Brent ha terminado sin cerrar el intervalo (raiz exacta, o su propio intervalo cerrado) o propone
                # un punto que no se distingue de un extremo. Se evalua un punto a tol_l de b, hacia el lado de la
                # energia. Si ahi manda la energia, el intervalo queda cerrado y se sale sin volver a medir su
                # ancho, que por redondeo puede salir mayor que tol_l. Si manda la tension, el cruce esta mas a la
                # izquierda y se sigue refinando.
                m = b - tol_l
                cierra = distinguible(m, a, b)
                if not cierra:
                    m = 0.5 * (a + b)
                if not distinguible(m, a, b):
                    return 'numerico'
                if P[punto(m)]['clase'] == 'energia' and cierra:
                    return 'longitud'

    def sondear_pendiente():
        """Asegura un punto evaluado a la izquierda de a, a una distancia entre tol_l y max(tol_l, 0.05 a).

        Sirve para ver si t_EC sube hacia el cruce: si sube, hay un valle pegado al cruce que el barrido no ha
        visto. Un punto mas cercano que tol_l no vale: por debajo de la resolucion la pendiente no se distingue.
        La sonda solo anade un punto; quien decide si hay valle es candidatos_valle().
        """
        a, _ = cruce()
        delta = max(tol_l, 0.05 * a)
        cercanos = [x for x in P if a - delta <= x <= a - tol_l]
        if cercanos:
            p = max(cercanos)
        else:
            objetivo = max(l_min, a - delta)
            if a - objetivo < tol_l:
                return                                          # no hay sitio a la izquierda de a
            p = punto(objetivo)
        estado['sonda'] = (p, a - p)

    def candidatos_valle():
        """Minimos locales entre los puntos evaluados de la zona donde manda la energia: [(valor, lo, m, hi)].

        Se comparan las cotas superiores, que son las que deciden el punto devuelto. Se descartan los valles ya
        cerrados, con los puntos vecinos que empatan con ellos (una meseta se refina una sola vez), y, si hay cota
        por celdas, los que no pueden mejorar el mejor valor en mas de tol_t.
        """
        a, b = cruce()
        xs = sorted(x for x in P if b is None or x <= a)
        if len(xs) < 2:
            return []
        vals = [ln_sup(x) for x in xs]
        ultimo = len(xs) - 1
        cotas = cotas_por_celda()
        ln_u = ln_sup(ganador())
        cerrados = set()
        for i, x in enumerate(xs):
            if x in valles:
                for paso in (-1, 1):
                    j = i
                    while 0 <= j <= ultimo and vals[j] == vals[i]:
                        cerrados.add(xs[j])
                        j += paso
        encontrados = []
        for i, x in enumerate(xs):
            if (b is not None and i == ultimo) or x in cerrados or not math.isfinite(vals[i]):
                continue                                        # a es el extremo del cruce, no un valle
            baja = i == 0 or vals[i] <= vals[i - 1]
            sube = i == ultimo or vals[i] < vals[i + 1]
            estricto = (i > 0 and vals[i] < vals[i - 1]) or (i < ultimo and vals[i] < vals[i + 1])
            if not (baja and sube and estricto):
                continue
            lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, ultimo)]
            if (hi - lo) <= tol_l:
                continue
            if cotas is not None:
                vecinas = [c for c, u, v in cotas if (u, v) in ((lo, x), (x, hi))]
                if vecinas and brecha(ln_u, min(vecinas)) <= tol_t:
                    continue
            encontrados.append((vals[i], lo, x, hi))
        return sorted(encontrados)

    def refinar_valle(lo, m, hi):
        """Seccion aurea sobre la terna (lo, m, hi): m es siempre el mejor punto evaluado de [lo, hi].

        Cada punto nuevo se compara con m por sus valores observados. Si es mejor, pasa a ser m; si no, se acerca
        ese extremo. Con margen de ruido, dos valores que no se separan mas que la suma de sus margenes no se
        pueden ordenar: el valle se deja ahi. Devuelve 'longitud', 'ruido', 'numerico' o 'tension' (ha aparecido
        un punto donde manda la tension a la izquierda de b: hay un cruce mas corto).
        """
        _, b_antes = cruce()
        while (hi - lo) > tol_l:
            nuevo = m - ORO * (m - lo) if (m - lo) > (hi - m) else m + ORO * (hi - m)
            if not distinguible(nuevo, lo, hi) or clave_cache(nuevo) == clave_cache(m):
                valles[m] = 'numerico'
                return 'numerico'
            x = punto(nuevo)
            if cruce()[1] != b_antes:
                return 'tension'
            diferencia = ln_obs(x) - ln_obs(m)
            separacion = P[x]['eta'] + P[m]['eta']
            if diferencia < -separacion:
                lo, m, hi = (lo, x, m) if x < m else (m, x, hi)
            elif diferencia > separacion or separacion == 0.0:
                lo, hi = (x, hi) if x < m else (lo, x)
            else:
                valles[m] = 'ruido'
                return 'ruido'
        valles[m] = 'longitud'
        return 'longitud'

    def certificar_celdas():
        """Evalua el centro de la celda con la cota mas baja. Devuelve False cuando no queda nada que refinar."""
        cotas = cotas_por_celda()
        if cotas is None:
            estado['cert'] = 'hipotesis'
            return False
        ln_l, u, v = min(cotas)
        if brecha(ln_sup(ganador()), ln_l) <= tol_t:
            estado['cert'] = 'cerrada'
            return False
        m = media(u, v) if v > u else u
        if (v - u) <= tol_l or not distinguible(m, u, v):
            estado['cert'] = 'anchura'                          # no se refina por debajo de la tolerancia en longitud
            return False
        punto(m)
        return True

    # ------------------------------------------------------------------------------------------------------
    # Busqueda
    # ------------------------------------------------------------------------------------------------------
    try:
        # Barrido inicial, de menor a mayor; se detiene en el primer punto donde manda la tension
        estado['fase'] = 'barrido'
        barrido = [l_min]
        if l_fin > l_min:
            barrido = [float(x) for x in np.exp(np.linspace(math.log(l_min), math.log(l_fin), n0))]
            barrido[0], barrido[-1] = l_min, l_fin
        for l in barrido:
            if P[punto(l)]['clase'] == 'tension':
                break
        a, b = cruce()
        if b is not None and b == l_min:
            return resultado('tolerancia')                      # el minimo esta en el extremo inferior
        if b is None and any(p['clase'] == 'incierto' for p in P.values()):
            return resultado('resolucion insuficiente')
        if not finitos():
            return resultado('sin candidato finito')

        while True:
            a, b = cruce()
            if b is not None and a is None:
                return resultado('resolucion insuficiente')     # a la izquierda de b no hay ningun punto de signo claro
            if b is not None and (a, b) not in cruces:
                estado['fase'] = 'cruce'
                fin = refinar_cruce()
                cruces[cruce()] = fin
                continue
            if b is not None and a not in sondas:
                estado['fase'] = 'sonda'
                sondas.add(a)
                sondear_pendiente()
                continue
            pendientes = candidatos_valle()
            if pendientes:
                estado['fase'] = 'valle'
                refinar_valle(*pendientes[0][1:])
                continue
            if certificar and estado['cert'] is None:
                # Cada punto nuevo vuelve al principio del bucle: si en el manda la tension y queda a la izquierda
                # de b, hay un cruce mas corto y se refina antes de seguir certificando.
                estado['fase'] = 'certificacion'
                if certificar_celdas():
                    continue
            break

        estado['fase'] = 'fin'
        a, b = cruce()
        w = ganador()
        inciertos = any(P[x]['clase'] == 'incierto' for x in P if b is None or x < b)
        if cruces.get((a, b)) == 'ruido' or P[w]['clase'] == 'incierto' or valles.get(w) == 'ruido' or (
                b is None and inciertos):
            motivo = 'resolucion insuficiente'
        elif cruces.get((a, b)) == 'numerico' or valles.get(w) == 'numerico':
            motivo = 'limite numerico'
        else:
            motivo = 'tolerancia'
        pendiente = ()
        if certificar and estado['cert'] != 'cerrada':
            pendiente = ('certificacion',)
            if motivo == 'tolerancia':
                motivo = 'certificacion sin cerrar'
        return resultado(motivo, pendiente=pendiente)
    except SinPresupuesto:
        # Agotar el presupuesto en el barrido, al refinar el cruce o al minimizar un valle deja la busqueda sin
        # terminar: otra estrategia puede seguir. Si se agota en la sonda de pendiente o al certificar, el punto
        # vale y solo queda dicho que falto por comprobar.
        fase = estado['fase']
        if fase in ('sonda', 'certificacion'):
            return resultado('presupuesto agotado', pendiente=('valle',) if fase == 'sonda' else ('certificacion',))
        return resultado('presupuesto agotado', respaldo=True)
    except NoAplicable:
        return salida('no aplicable', respaldo=True)


# ----------------------------------------------------------------------------
# Casos de comprobacion
# ----------------------------------------------------------------------------
def _num(x):
    return '—' if x is None else ('0' if x == 0.0 else '%.1e' % x)


_ESCENARIOS = {None: '—', 'cruce': 'Cruce', 'valle energetico': 'Valle energético', 'sin cruce': 'Sin cruce',
               'extremo inferior': 'Extremo inferior', 'indeterminado': 'Indeterminado'}
_MOTIVOS = {'tolerancia': 'Tolerancia', 'presupuesto agotado': 'Presupuesto agotado',
            'resolucion insuficiente': 'Resolución insuficiente', 'limite numerico': 'Límite numérico',
            'certificacion sin cerrar': 'Certificación sin cerrar', 'no aplicable': 'No aplicable',
            'camino no admisible en tension': 'Camino no admisible en tensión',
            'sin candidato finito': 'Sin candidato finito'}
_FASES = {'barrido': 'el barrido', 'cruce': 'el cruce', 'sonda': 'la sonda de pendiente', 'valle': 'un valle',
          'certificacion': 'la certificación'}
CLAVES = ('escenario', 'motivo', 'fase', 'converged', 'respaldo', 'pendiente', 'n', 'n_cache', 'l', 't', 't_sup',
          'clase', 'l_obs', 't_obs', 'a', 'b', 'a0', 'b0', 'cierre', 'sonda', 'valles', 'dominio_pedido', 'dominio',
          'brecha_cruce', 'brecha_a0', 'brecha_global', 're_compatible', 'evaluadas')


def _fila(nombre, res, t_ref=None):
    """Fila de la tabla del Anexo A, apartado A.7. Comprueba de paso que la salida trae todas las claves."""
    assert tuple(sorted(res)) == tuple(sorted(CLAVES)), sorted(set(CLAVES) ^ set(res))
    assert res['n'] == len(res['evaluadas']) == len(set(res['evaluadas']))
    assert res['converged'] == (res['motivo'] == 'tolerancia')
    assert not (res['respaldo'] and res['motivo'] not in ('presupuesto agotado', 'no aplicable'))
    error = None if (t_ref is None or res['t'] is None) else abs(res['t'] - t_ref) / t_ref
    carga = '—' if res['t'] is None else ('%.5f' if res['t'] < 1.0e6 else '%.4e') % res['t']
    longitud = '—' if res['l'] is None else '%.4f' % res['l']
    motivo = _MOTIVOS[res['motivo']]
    if res['motivo'] == 'presupuesto agotado':
        motivo += ' en ' + _FASES[res['fase']]
    print('| %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |' % (
        nombre, _ESCENARIOS[res['escenario']], motivo, res['n'], longitud, carga, _num(error),
        _num(res['brecha_cruce']), _num(res['brecha_a0']), _num(res['brecha_global'])))


def infimo_escalonado(t_sc, modelo, paso, forma, l_min, l_max):
    """Infimo de max(t_SC, t_EC) en [l_min, l_max] cuando la longitud efectiva es el multiplo de paso inmediatamente
    superior o igual.

    En cada escalon ((k-1) paso, k paso] las dos funciones no decrecen, asi que el valor mas bajo del escalon es
    el de su extremo izquierdo. En el escalon que contiene a l_min ese extremo es el propio l_min y el valor se
    alcanza. En los demas es el borde abierto del escalon: un limite por la derecha, que no se alcanza.
    """
    mejor = INF
    k = int(round(bench.longitud_efectiva(l_min, paso) / paso))
    while (k - 1) * paso < l_max:
        u = max(l_min, (k - 1) * paso)
        if forma == 'escalera':
            energetico = float(modelo.t_ec(k * paso))
        else:
            energetico = math.sqrt(bench.GC * u / float(modelo.energia(k * paso)))
        mejor = min(mejor, max(t_sc(u), energetico))
        k += 1
    return mejor


def main():
    modelo = bench.PlacaConTaladro()
    lc, tc = modelo.optimo(0.1, 5.0)
    tsc_m = lambda l: float(modelo.t_sc(l))
    tec_m = lambda l: float(modelo.t_ec(l))
    f_m = lambda l: max(tsc_m(l), tec_m(l))

    def escalera(paso):
        """Las dos energias con la longitud efectiva: t_EC es constante dentro de cada escalon."""
        def f(l):
            l_ef = bench.longitud_efectiva(l, paso)
            return float(modelo.t_ec(l_ef)), bench.GC * l_ef
        return f

    def sierra(paso):
        """Energia liberada con la longitud efectiva y disipada con la nominal, como haria el codigo actual."""
        def f(l):
            return math.sqrt(bench.GC * l / float(modelo.energia(bench.longitud_efectiva(l, paso))))
        return f

    print('| Caso | Escenario | Motivo de parada | Análisis | Longitud | Carga | Error relativo en la carga '
          '| Brecha en [a, fin] | Brecha en [a0, fin] | Brecha global por celdas |')
    print('|---|---|---|---|---|---|---|---|---|---|')

    # A. Modelo semianalitico (escenario A)
    for tol_t in (1.0e-2, 1.0e-3, 1.0e-4):
        r = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=0.01, tol_t=tol_t)
        _fila('A. Modelo semianalítico, tolerancia en carga %g' % tol_t, r, tc)
        assert r['escenario'] == 'cruce' and r['motivo'] == 'tolerancia'
        assert -1.0e-12 <= (r['t'] - tc) / tc <= r['brecha_cruce'] + 1.0e-12
        assert r['re_compatible'] and r['brecha_global'] >= (r['t'] - tc) / tc - 1.0e-12
        assert r['cierre'] == ('carga' if tol_t >= 1.0e-3 else 'longitud')
    completo = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=0.01, tol_t=1.0e-3)
    assert tol_l_de_la_sonda(completo) >= 0.01

    # B. Valle energetico pegado al cruce, entre dos puntos del barrido
    tsc = lambda l: 1.0 + 0.5 * l
    tec = lambda l: 1.6 + 0.3 * (l - 1.0) ** 2
    caso_b = crossing(tsc, tec, 0.1, 5.0, celdas=False)
    _fila('B. Valle energético junto al cruce', caso_b, 1.6)
    assert caso_b['escenario'] == 'valle energetico' and abs(caso_b['t'] - 1.6) < 2.0e-3 and caso_b['brecha_a0'] >= 0.0

    # C. Energia escalonada: la longitud efectiva se cuantiza a multiplos de un paso (hacia arriba).
    #    Escalera: sqrt(Gc*l_ef/RE(l_ef)), constante dentro de cada escalon.
    #    Diente de sierra: sqrt(Gc*l/RE(l_ef)), que es lo que daria el codigo actual, porque la energia
    #    disipada se mide con la longitud nominal: sube dentro del escalon y cae al pasar al siguiente.
    #    Margen constante: es un parametro de sensibilidad. Vale como cota del error junto al cruce, no en todo el
    #    intervalo. Margen local ln(1 + d/l): si acota el error del diente de sierra en todo el intervalo, siempre
    #    que RE(l)/l^2 no crezca, cosa que se comprueba aqui para la placa.
    rejilla = np.linspace(0.1, 5.0, 98001)
    cociente = modelo.energia(rejilla) / rejilla ** 2
    assert np.all(np.diff(cociente) <= 1.0e-12 * cociente[:-1])       # RE/l^2 no crece en [0.1, 5]
    infimos, costes = {}, {}
    for paso in (0.05, 0.04):
        local = lambda l, paso=paso: math.log(1.0 + paso / l)
        for x in rejilla[::37]:                                       # el margen local acota el error del diente
            desvio = 0.5 * math.log(float(modelo.energia(bench.longitud_efectiva(x, paso))) / float(modelo.energia(x)))
            assert 0.0 <= desvio <= local(x) + 1.0e-12
        for forma, tec_esc in (('escalera', escalera(paso)), ('diente de sierra', sierra(paso))):
            infimo = infimo_escalonado(tsc_m, modelo, paso, forma, 0.1, 5.0)
            infimos[(forma, paso)] = infimo
            margenes = [(0.0, 'margen 0', True), (0.01, 'margen 0.01', True),
                        (0.02, 'margen 0.02, parando en el primer punto incierto', False), (0.02, 'margen 0.02', True)]
            if forma == 'diente de sierra':
                margenes.append((local, 'margen local ln(1 + d/l)', True))
            for eta, etiqueta, estrechar in margenes:
                r = crossing(tsc_m, tec_esc, 0.1, 5.0, tol_l=0.01, tol_t=1.0e-3, eta=eta, estrechar=estrechar)
                _fila('C. %s de paso %.2f, %s' % (forma.capitalize(), paso, etiqueta), r, infimo)
                costes[(forma, paso, etiqueta)] = (r['n'], r['brecha_cruce'])
                assert r['t'] >= infimo - 1.0e-12                     # nada evaluado puede bajar del infimo
                assert r['re_compatible']                             # el escalonado no rompe la hipotesis de las celdas
                if eta == 0.02:
                    assert r['motivo'] == 'resolucion insuficiente' and r['cierre'] == 'ruido'
                if eta is local:
                    # con una cota del error valida en todo el intervalo, las brechas acotan el error respecto de
                    # la curva suave: el punto devuelto no queda por encima del optimo suave mas que la brecha
                    assert f_m(r['l']) <= r['t_sup'] * (1.0 + 1.0e-12)
                    assert (f_m(r['l']) - tc) / tc <= r['brecha_global'] + 1.0e-12
                    assert r['motivo'] == 'resolucion insuficiente'

    # D. Tres cruces dentro del tramo inicial (en l = 2, 3 y 4). El minimo esta en el primero.
    tsc = lambda l: 1.0 + 0.2 * l
    tec = lambda l: tsc(l) * math.exp(-0.8 * (l - 2.0) * (l - 3.0) * (l - 4.0))
    for (lo, hi) in ((1.5, 4.5), (1.2, 4.3)):
        r = crossing(tsc, tec, lo, hi, n0=2, celdas=False)
        real = min(max(tsc(x), tec(x)) for x in np.linspace(lo, hi, 300001))
        _fila('D. Tres cruces, intervalo [%.1f, %.1f]' % (lo, hi), r, 1.4)
        assert r['escenario'] == 'cruce'
        assert tsc(r['a0']) <= real + 1.0e-9                       # la cota garantizada es valida
        assert (r['t'] - real) / tsc(r['a0']) <= r['brecha_a0'] + 1.0e-9   # y acota el error

    # E. Manda la tension en el extremo inferior
    r = crossing(lambda l: 2.0 + 0.1 * l, lambda l: 1.0 / math.sqrt(l), 0.5, 5.0, celdas=False)
    _fila('E. Tensión en el extremo inferior', r)
    assert r['escenario'] == 'extremo inferior' and r['n'] == 1 and r['converged'] and r['brecha_global'] == 0.0

    # F. Sin cruce: manda siempre la energia
    r = crossing(lambda l: 0.1 + 0.01 * l, lambda l: 1.0 + (l - 2.0) ** 2, 0.1, 5.0, celdas=False)
    _fila('F. Sin cruce', r, 1.0)
    assert r['escenario'] == 'sin cruce' and abs(r['t'] - 1.0) < 1.0e-3 and r['converged']
    #    Sin cruce en el barrido, pero con dos cruces entre sus puntos (en l = 2 y 4). Minimizar solo t_EC
    #    llevaria al valle de t_EC en l = 3, donde manda la tension.
    tsc = lambda l: 1.0 + 0.2 * l
    tec = lambda l: tsc(l) * math.exp(0.5 * (l - 2.0) * (l - 4.0))
    r = crossing(tsc, tec, 0.1, 5.0, celdas=False)
    _fila('F. Dos cruces entre puntos del barrido', r, 1.4)
    assert r['escenario'] == 'cruce' and abs(r['t'] - 1.4) < 2.0e-3

    # G. Perfil de t_SC decreciente: la estrategia no es aplicable
    r = crossing(lambda l: 1.0 if l <= 1.0 else 1.0 / 5.5, lambda l: 0.9 / math.sqrt(l), 0.5, 2.0)
    _fila('G. Perfil de t_SC decreciente', r)
    assert r['motivo'] == 'no aplicable' and r['respaldo'] and r['n'] == 0
    #    Pasar de infinito a finito tambien es decrecer: no se recorta, se declara no aplicable
    r = crossing(lambda l: INF if l < 1.0 else 1.0 + 0.2 * l, lambda l: 0.9 / math.sqrt(l), 0.5, 2.0)
    _fila('G. t_SC infinito al principio y finito después', r)
    assert r['motivo'] == 'no aplicable' and r['n'] == 0
    #    Un descenso lento, que ningun par de vecinos delata por si solo, tambien se detecta
    r = crossing(lambda l: 2.0 - 1.0e-10 * (l - 1.0), lambda l: 0.1, 1.0, 2.0, n0=2)
    _fila('G. t_SC que baja muy despacio', r)
    assert r['motivo'] == 'no aplicable' and r['n'] == 0

    # H. Presupuesto: ninguna fase lo supera, y la salida dice en cual se agoto y si procede el respaldo
    r = crossing(tsc_m, tec_m, 0.1, 5.0, presupuesto=2)
    _fila('H. Presupuesto de 2: se agota en el barrido', r)
    assert r['motivo'] == 'presupuesto agotado' and r['fase'] == 'barrido' and r['n'] == 2 and r['respaldo']
    r = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=1.0e-6, tol_t=1.0e-9, presupuesto=6)
    _fila('H. Presupuesto de 6: se agota al refinar el cruce', r, tc)
    assert r['motivo'] == 'presupuesto agotado' and r['fase'] == 'cruce' and r['n'] == 6 and r['respaldo']
    r = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=0.01, tol_t=1.0e-3, presupuesto=completo['n'] - 1)
    _fila('H. Un análisis menos de los necesarios: se agota en la sonda de pendiente', r, tc)
    assert r['motivo'] == 'presupuesto agotado' and r['fase'] == 'sonda' and not r['respaldo']
    assert r['pendiente'] == ('valle',) and r['t'] == completo['t'] and r['brecha_cruce'] <= 1.0e-3
    tsc = lambda l: 1.0 + 0.5 * l
    tec = lambda l: 1.6 + 0.3 * (l - 1.0) ** 2
    r = crossing(tsc, tec, 0.1, 5.0, presupuesto=caso_b['n'] - 2, celdas=False)
    _fila('H. Caso B con dos análisis menos: se agota al minimizar el valle', r, 1.6)
    assert r['motivo'] == 'presupuesto agotado' and r['fase'] == 'valle' and r['respaldo']
    r = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=0.01, tol_t=1.0e-3, certificar=True, presupuesto=completo['n'] + 1)
    _fila('H. Certificación pedida con un análisis de margen: se agota al certificar', r, tc)
    assert r['motivo'] == 'presupuesto agotado' and r['fase'] == 'certificacion' and not r['respaldo']
    assert r['pendiente'] == ('certificacion',) and r['escenario'] == 'cruce' and r['brecha_global'] > 1.0e-3

    # I. Raiz exacta y redondeo desfavorable en el paso de cierre: b - (b - tol_l) > tol_l con b = 2.
    #    Sin la salida explicita tras el paso de cierre, este caso no termina.
    tsc = lambda l: 1.0 + 0.2 * l
    tec = lambda l: tsc(l) if abs(l - 2.0) < 1.0e-4 else tsc(l) * math.exp(-(l - 2.0))
    assert 2.0 - (2.0 - 0.01) > 0.01
    r = crossing(tsc, tec, 1.0, 3.0, n0=2, celdas=False)
    _fila('I. Raíz exacta con redondeo desfavorable', r, 1.4)
    assert r['escenario'] == 'cruce' and abs(r['l'] - 2.0) < 1.0e-3
    #    Raiz exacta en el extremo superior del intervalo
    r = crossing(lambda l: l, lambda l: 2.0, 1.0, 2.0, n0=2, celdas=False)
    _fila('I. Raíz exacta en el extremo superior', r, 2.0)
    assert r['escenario'] == 'cruce' and r['t'] == 2.0 and r['brecha_cruce'] <= 0.01

    # K. Un punto mejor a la izquierda del tramo inicial: la brecha de ese tramo no puede salir negativa
    r = crossing(lambda l: 0.8 + 0.2 * l, lambda l: 1.1 if l < 1.5 else 1.3, 1.0, 8.0, celdas=False)
    _fila('K. El mejor punto queda a la izquierda del tramo inicial', r, 1.1)
    assert r['escenario'] == 'valle energetico' and r['t'] == 1.1 and r['brecha_a0'] == 0.0
    assert r['l'] == 1.0                                           # meseta: de los puntos empatados, la grieta mas corta

    # L. Salto de t_EC junto al cruce: hay valles a la izquierda, pero quedan por encima del cruce
    tsc = lambda l: 1.0 + 0.5 * l
    tec = lambda l: 2.3 + 0.05 * (l - 2.2) if l < 2.2 else 1.0
    r = crossing(tsc, tec, 0.1, 5.0, celdas=False)
    _fila('L. Se busca un valle y gana el cruce', r, 2.1)
    assert r['escenario'] == 'cruce' and abs(r['t'] - 2.1) < 1.0e-2 and len(r['valles']) >= 1

    # M. Energia infinita: una grieta que no libera energia no es un candidato
    r = crossing(lambda l: 1.0 + 0.1 * l, lambda l: INF, 0.5, 5.0, celdas=False)
    _fila('M. Factor energético infinito en todo el intervalo', r)
    assert r['motivo'] == 'sin candidato finito' and r['l'] is None and r['n'] == 4 and not r['respaldo']
    r = crossing(lambda l: 1.0 + 0.1 * l, lambda l: INF if l < 1.0 else 3.0 / l, 0.5, 5.0, n0=2, celdas=False)
    _fila('M. Factor energético infinito a la izquierda', r, 1.0 + 0.1 * (-5.0 + math.sqrt(55.0)))
    assert r['escenario'] == 'cruce' and abs(r['t'] - (1.0 + 0.1 * (-5.0 + math.sqrt(55.0)))) < 1.0e-3

    # J. Entradas no validas y recorte del intervalo
    llamadas = []
    def negativo(l):
        llamadas.append(l)
        return -1.0
    for nombre, llamada in (('$l_{min}=0$', lambda: crossing(tsc_m, tec_m, 0.0, 5.0)),
                            ('tolerancia en longitud por debajo de la resolución',
                             lambda: crossing(lambda l: l, lambda l: 2.0, 1.0, 2.0, n0=2, tol_l=1.0e-20)),
                            ('presupuesto que no es un entero', lambda: crossing(tsc_m, tec_m, 0.1, 5.0, presupuesto=1.5)),
                            ('barrido que no es un entero', lambda: crossing(tsc_m, tec_m, 0.1, 5.0, n0=2.5)),
                            ('margen de ruido mayor que 1', lambda: crossing(tsc_m, tec_m, 0.1, 5.0, eta=710.0)),
                            ('$t_{SC}$ negativo', lambda: crossing(lambda l: -1.0, tec_m, 0.1, 5.0)),
                            ('$t_{EC}$ negativo', lambda: crossing(tsc_m, negativo, 0.1, 5.0))):
        try:
            llamada()
        except ValueError:
            print('| J. Entrada no válida: %s | — | Rechazado con un error claro | %d | — | — | — | — | — | — |' % (
                nombre, len(llamadas)))
        else:
            raise AssertionError('aceptado: ' + nombre)
    assert len(llamadas) == 1                                      # el factor negativo se descubre al evaluarlo
    #    Un lanzamiento que falla tambien gasta presupuesto
    contador = Evaluador(negativo, 1)
    for _ in range(2):
        try:
            contador(1.0)
        except ValueError:
            assert contador.lanzados == 1
        except SinPresupuesto:
            assert contador.lanzados == 1 and len(llamadas) == 2
    evaluadas = []
    def tec_registrada(l):
        evaluadas.append(l)
        return tec_m(l)
    r = crossing(lambda l: tsc_m(l) if l < 3.0 else INF, tec_registrada, 0.1, 5.0)
    _fila('J. $t_{SC}$ infinito a partir de $l=3$: intervalo recortado', r, tc)
    assert r['escenario'] == 'cruce' and abs(r['t'] - tc) / tc < 1.0e-3 and max(evaluadas) < 3.0
    assert 3.0 - r['dominio'][1] < 1.0e-12 and r['dominio_pedido'] == (0.1, 5.0)
    r = crossing(lambda l: INF, tec_m, 0.1, 5.0)
    _fila('J. $t_{SC}$ infinito en todo el intervalo', r)
    assert r['motivo'] == 'camino no admisible en tension' and r['n'] == 0 and not r['respaldo']
    #    La zona admisible acaba entre dos nudos de la malla auxiliar y el minimo esta en esa franja
    r = crossing(lambda l: 1.0 if l < 1.999 else INF, lambda l: 1.0 if l >= 1.998 else 5.0, 1.0, 2.0, n0=3,
                 tol_l=1.0e-4, tol_t=0.01)
    _fila('J. El mínimo está en la última franja admisible', r, 1.0)
    assert r['t'] == 1.0 and 1.998 <= r['l'] < 1.999 and r['brecha_global'] == 0.0
    #    Zona admisible de un solo punto
    r = crossing(lambda l: 1.0 if l <= 1.0 else INF, lambda l: 2.0, 1.0, 2.0, certificar=True)
    _fila('J. Zona admisible de un solo punto', r, 2.0)
    assert r['n'] == 1 and r['l'] == 1.0 and r['t'] == 2.0 and r['converged'] and r['brecha_global'] == 0.0
    #    Los extremos se evaluan en su valor exacto, no en la clave de la cache
    l_bajo = 1.000000000006
    assert clave_cache(l_bajo) != l_bajo
    r = crossing(lambda l: 1.0 if l < 1.000000000008 else 10.0, lambda l: 0.5, l_bajo, 2.0, n0=2)
    _fila('J. Extremo que no coincide con su clave de caché', r, 1.0)
    assert r['l'] == l_bajo and r['t'] == 1.0 and r['escenario'] == 'extremo inferior'
    def solo_dentro(l):
        assert 1.000000000004 <= l <= 2.000000000004
        return 2.0
    crossing(lambda l: 1.0, solo_dentro, 1.000000000004, 2.000000000004)

    # N. Ruido, valles y escala
    #    Dos candidatos con ruido acotado. El de menor valor observado puede valer en realidad un 10 % mas; se
    #    devuelve el de menor cota superior, y las brechas se refieren a ese punto.
    eta = 0.1
    tsc = lambda l: 1.0 + 0.001 * (l - 1.0)
    real = lambda l: 1.10 if l < 1.5 else 0.85
    r = crossing(tsc, lambda l: real(l) * (math.exp(-eta) if l < 1.5 else 1.0), 1.0, 2.0, n0=2, eta=eta)
    _fila('N. Ruido: el menor valor observado no es el punto devuelto', r, 1.0005)
    f_real = max(tsc(r['l']), real(r['l']))
    assert r['l'] == 2.0 and r['l_obs'] == 1.0 and f_real <= r['t_sup'] and r['motivo'] == 'resolucion insuficiente'
    assert (f_real - 1.0005) / 1.0005 <= r['brecha_global'] + 1.0e-12
    #    Ruido: los vecinos son compatibles con RE no decreciente, pero el primer punto y el ultimo no
    r = crossing(lambda l: 0.1, lambda l: l ** 0.7, 1.0, 2.0, eta=0.04, n0=7)
    _fila('N. Ruido: RE incompatible entre puntos no vecinos', r)
    assert r['re_compatible'] is False and r['brecha_global'] is None
    #    Un punto de signo incierto puede ser el mejor: no se le llama valle
    r = crossing(lambda l: l, lambda l: 3.0 if abs(l - 3.0) < 1.0e-6 else (5.0 if l < 4.0 else 0.5), 1.0, 9.0, n0=3,
                 eta=0.04, presupuesto=80, celdas=False)
    _fila('N. Ruido: gana un punto de signo incierto', r)
    assert r['clase'] == 'incierto' and r['escenario'] == 'indeterminado' and r['motivo'] == 'resolucion insuficiente'
    #    Minimizar un valle con ruido: dos valores solapados no se ordenan
    suave = lambda l: 1.0 + 0.002 * (l - 1.3) ** 2
    r = crossing(lambda l: 0.1, lambda l: suave(l) * math.exp(-0.02 * (l - 1.0) / 2.0), 1.0, 3.0, eta=0.02,
                 tol_t=1.0e-5, tol_l=0.001, presupuesto=60)
    _fila('N. Ruido: valle que no se puede refinar', r, 1.0)
    assert r['motivo'] == 'resolucion insuficiente' and suave(r['l']) <= r['t_sup'] * (1.0 + 1.0e-12)
    assert (suave(r['l']) - 1.0) / 1.0 <= r['brecha_global'] + 1.0e-12
    #    Un solo cruce y dos valles anchos a su izquierda: se refinan los dos, no solo el mejor del barrido
    nudos = np.geomspace(1.0, 3.0, 12)
    m1, m2 = 0.5 * (nudos[4] + nudos[5]), nudos[8]
    tec = lambda l: min(3.4, 1.2 + 2.2 * abs(l - m1) / 0.31, 1.4 + 2.0 * abs(l - m2) / 0.31)
    r = crossing(lambda l: 1.0 + 9.0 * max(0.0, l - 2.65), tec, 1.0, 3.0, n0=12, tol_l=1.0e-4, tol_t=1.0e-4,
                 presupuesto=90, celdas=False)
    _fila('N. Dos valles anchos a la izquierda del cruce', r, 1.2)
    assert r['escenario'] == 'valle energetico' and abs(r['t'] - 1.2) < 1.0e-3 and len(r['valles']) == 2
    #    Valle con hombros planos: la terna conserva el mejor punto del barrido
    r = crossing(lambda l: 0.2, lambda l: 1.0 + min(1.0, abs(l - 2.0) / 1.1), 1.0, 8.0, n0=8, tol_l=0.001,
                 tol_t=1.0e-4, celdas=False, presupuesto=80)
    _fila('N. Valle con hombros planos', r, 1.0)
    assert r['escenario'] == 'sin cruce' and abs(r['t'] - 1.0) < 1.0e-3
    #    Al certificar aparece una franja donde manda la tension: el resultado deja de ser «sin cruce»
    tec = lambda l: 1.2 if l < 1.1 else min(1.2, 0.98 * math.sqrt(l / 1.1))
    sin = crossing(lambda l: 1.0, tec, 1.0, 4.0, n0=2, tol_l=1.0e-5, tol_t=0.005, presupuesto=160)
    _fila('N. Franja de tensión entre dos puntos del barrido, sin certificar', sin, 1.0)
    assert sin['escenario'] == 'sin cruce' and sin['t'] == 1.2 and sin['brecha_global'] >= 0.2 - 1.0e-12
    r = crossing(lambda l: 1.0, tec, 1.0, 4.0, n0=2, tol_l=1.0e-5, tol_t=0.005, presupuesto=160, certificar=True)
    _fila('N. La misma, con certificación', r, 1.0)
    assert r['escenario'] == 'cruce' and r['t'] == 1.0 and r['brecha_global'] <= 0.005 and r['converged']
    #    Escala: multiplicar los dos factores por un numero representable no cambia el resultado
    base = crossing(lambda l: 1.0 + 0.2 * l, lambda l: 3.0 / math.sqrt(l), 1.0, 4.0, n0=2)
    for escala in (1.0e-200, 1.0e200):
        r = crossing(lambda l: escala * (1.0 + 0.2 * l), lambda l: escala * 3.0 / math.sqrt(l), 1.0, 4.0, n0=2)
        # los logaritmos se redondean de otra manera: las longitudes coinciden salvo en las ultimas cifras
        assert r['n'] == base['n'] and r['motivo'] == base['motivo'] and r['escenario'] == base['escenario']
        assert max(abs(u - v) for u, v in zip(r['evaluadas'], base['evaluadas'])) < 1.0e-6
        assert abs(r['l'] - base['l']) < 1.0e-6 and abs(r['brecha_cruce'] - base['brecha_cruce']) < 1.0e-6
    _fila('N. Los dos factores multiplicados por $10^{200}$', r)
    #    Dos factores casi iguales: el signo sale de comparar los valores, no sus logaritmos
    s = 1.0e100
    r = crossing(lambda l: s, lambda l: s * (1.0 + 8.0e-15) if l < 1.5 else 0.9 * s, 1.0, 2.0, n0=2)
    _fila('N. Factores que difieren en $10^{-14}$', r)
    assert r['escenario'] == 'cruce' and (r['a'], r['b']) == (1.0, 2.0) and r['t'] == s and r['brecha_cruce'] == 0.0
    #    Escalera sobre malla irregular: con DE de cada evaluacion la cota por celdas sigue siendo valida
    bordes = (1.00, 1.01, 1.21, 1.30)
    def escalera_irregular(l):
        l_ef = min(x for x in bordes if x >= l)
        return math.sqrt(l_ef / (1.25 * l_ef ** 0.8)), l_ef
    r = crossing(lambda l: 0.1, escalera_irregular, 0.9, 1.3, n0=5, tol_l=1.0e-3)
    _fila('N. Escalera sobre malla irregular, con su energía disipada', r, math.sqrt(1.0 / 1.25))
    assert r['re_compatible'] and (r['t'] - math.sqrt(1.0 / 1.25)) / math.sqrt(1.0 / 1.25) <= r['brecha_global'] + 1.0e-12

    # P. Brecha global por celdas, con refinamiento hasta cerrarla
    for tol_t in (1.0e-2, 1.0e-3):
        r = crossing(tsc_m, tec_m, 0.1, 5.0, tol_l=0.01, tol_t=tol_t, certificar=True, presupuesto=60)
        _fila('P. Modelo semianalítico con refinamiento de celdas, tolerancia %g' % tol_t, r, tc)
        assert r['escenario'] == 'cruce' and r['converged']
        assert r['brecha_global'] <= tol_t and (r['t'] - tc) / tc <= r['brecha_global'] + 1e-12
        costes[('celdas', tol_t)] = r['n']
    paso = 0.05
    r = crossing(tsc_m, sierra(paso), 0.1, 5.0, tol_l=0.01, tol_t=1.0e-2, certificar=True, presupuesto=60)
    infimo = infimos[('diente de sierra', paso)]
    _fila('P. Diente de sierra de paso 0.05 con refinamiento de celdas, tolerancia 0.01', r, infimo)
    assert r['re_compatible'] and (r['t'] - infimo) / infimo <= r['brecha_global'] + 1.0e-12
    costes[('celdas sierra', 1.0e-2)] = r['n']
    #    Minimo interior suave con RE = 4 l^2 / (1 + l^2), que no decrece: t_EC = sqrt((1 + l^2) / (4 l)), minimo en l = 1
    tec = lambda l: math.sqrt((1.0 + l * l) / (4.0 * l))
    sin = crossing(lambda l: 0.1 + 0.01 * l, tec, 0.1, 5.0, tol_t=1.0e-2, presupuesto=60)
    r = crossing(lambda l: 0.1 + 0.01 * l, tec, 0.1, 5.0, tol_t=1.0e-2, certificar=True, presupuesto=60)
    _fila('P. Mínimo interior suave con refinamiento de celdas, tolerancia 0.01', r, math.sqrt(0.5))
    assert r['escenario'] == 'sin cruce' and r['re_compatible'] and r['brecha_global'] <= 1.0e-2 and r['converged']
    assert (r['t'] - math.sqrt(0.5)) / math.sqrt(0.5) <= r['brecha_global'] + 1.0e-12
    costes[('celdas suave', 1.0e-2)] = (r['n'], sin['n'])

    # Sensibilidad al paso del escalonado: el coste sin margen depende de donde caen los puntos
    sin_margen, primero, con_margen, con_local, sesgos, agotados = [], [], [], [], [], 0
    for paso in (0.03, 0.04, 0.05, 0.06, 0.07):
        r0 = crossing(tsc_m, sierra(paso), 0.1, 5.0)
        r1 = crossing(tsc_m, sierra(paso), 0.1, 5.0, eta=0.02, estrechar=False)
        r2 = crossing(tsc_m, sierra(paso), 0.1, 5.0, eta=0.02)
        rl = crossing(tsc_m, sierra(paso), 0.1, 5.0, eta=lambda l, paso=paso: math.log(1.0 + paso / l))
        sin_margen.append(r0['n'])
        agotados += r0['motivo'] == 'presupuesto agotado'
        primero.append((r1['n'], r1['brecha_cruce']))
        con_margen.append((r2['n'], r2['brecha_cruce']))
        con_local.append((rl['n'], rl['brecha_cruce'], rl['brecha_global']))
        sesgos.append((r0['t'] - tc) / tc)
        assert r1['motivo'] == r2['motivo'] == 'resolucion insuficiente'
        assert (f_m(rl['l']) - tc) / tc <= rl['brecha_global'] + 1.0e-12

    print()
    print('Referencia del modelo: l_c = %.4f, t_c = %.5f' % (lc, tc))
    print('Modelo sin escalonar, tolerancia 0.001: %d analisis; sonda de pendiente a %.4f del cruce; brecha global sin '
          'refinar %.2f %% (equivale a un %.1f %% del valor devuelto)' % (
              completo['n'], completo['sonda'][1], 100.0 * completo['brecha_global'],
              100.0 * completo['brecha_global'] / (1.0 + completo['brecha_global'])))
    for (forma, paso), valor in sorted(infimos.items()):
        if forma == 'escalera':
            en_rejilla = min(max(tsc_m(x), float(modelo.t_ec(bench.longitud_efectiva(x, paso)))) for x in rejilla)
        else:
            en_rejilla = min(max(tsc_m(x), sierra(paso)(x)) for x in rejilla)
        print('Con %s de paso %.2f: infimo %.5f (%+.2f %% respecto de t_c); mejor punto de una rejilla fina %.5f' % (
            forma, paso, valor, 100.0 * (valor - tc) / tc, en_rejilla))
    def rango(pares, k, formato):
        return (formato + ' a ' + formato) % (min(p[k] for p in pares), max(p[k] for p in pares))
    escalera_02 = [costes[('escalera', p, 'margen 0.02')] for p in (0.05, 0.04)]
    escalera_p = [costes[('escalera', p, 'margen 0.02, parando en el primer punto incierto')] for p in (0.05, 0.04)]
    print('Escalera de paso 0.05 y 0.04: %s analisis sin margen; con margen 0.02, %s parando en el primer punto incierto '
          '(brecha en [a, fin] de %s %%) y %s estrechando hasta la banda de ruido (brecha de %s %%)' % (
              ' y '.join(str(costes[('escalera', p, 'margen 0')][0]) for p in (0.05, 0.04)),
              ' y '.join(str(c[0]) for c in escalera_p), rango([(0, 100.0 * c[1]) for c in escalera_p], 1, '%.1f'),
              ' y '.join(str(c[0]) for c in escalera_02), rango([(0, 100.0 * c[1]) for c in escalera_02], 1, '%.1f')))
    print('Diente de sierra con pasos de 0.03 a 0.07, sin margen: de %d a %d analisis (en %d de los 5 pasos se agota el '
          'presupuesto de 30) y una carga entre %+.2f %% y %+.2f %% respecto de t_c' % (
              min(sin_margen), max(sin_margen), agotados, 100.0 * min(sesgos), 100.0 * max(sesgos)))
    print('Con margen 0.02, parando en el primer punto incierto: de %s analisis; brecha en [a, fin] de %s %%' % (
        rango(primero, 0, '%d'), rango([(0, 100.0 * c[1]) for c in primero], 1, '%.1f')))
    print('Con margen 0.02, estrechando hasta la banda de ruido: de %s analisis; brecha en [a, fin] de %s %%' % (
        rango(con_margen, 0, '%d'), rango([(0, 100.0 * c[1]) for c in con_margen], 1, '%.1f')))
    print('Con el margen local ln(1 + d/l), estrechando: de %s analisis; brecha en [a, fin] de %s %%; '
          'brecha global de %s %%' % (
              rango(con_local, 0, '%d'), rango([(0, 100.0 * c[1]) for c in con_local], 1, '%.1f'),
              rango([(0, 100.0 * c[2]) for c in con_local], 1, '%.0f')))
    print('Analisis con refinamiento de celdas en el modelo: %d (tolerancia 0.01) y %d (0.001); respecto de los %d de '
          'la busqueda sin certificar, %.2f y %.2f veces' % (
              costes[('celdas', 1.0e-2)], costes[('celdas', 1.0e-3)], completo['n'],
              costes[('celdas', 1.0e-2)] / completo['n'], costes[('celdas', 1.0e-3)] / completo['n']))
    print('Diente de sierra de paso 0.05 con refinamiento de celdas, tolerancia 0.01: %d analisis' % (
        costes[('celdas sierra', 1.0e-2)]))
    print('Minimo interior suave, tolerancia 0.01: %d analisis, %d de ellos para encontrarlo' % costes[('celdas suave', 1.0e-2)])

    # Q. Regla del minimo de tension en un perfil lineal a trozos
    xs, sigmas = (0.0, 1.0, 2.0), (1.0, 3.0, 0.5)
    assert tension_minima(xs, sigmas, 1.5) == 1.0                  # interpolar los minimos acumulados daria 0.75
    assert tension_minima(xs, sigmas, 2.0) == 0.5 and tension_minima(xs, sigmas, 0.0) == 1.0
    print('Perfil de tensiones 1, 3, 0.5: minimo hasta la mitad del segundo tramo = %.2f '
          '(interpolando los minimos acumulados saldria 0.75)' % tension_minima(xs, sigmas, 1.5))
    #    El infimo de la escalera incluye el extremo cerrado del intervalo
    class _Unidad(object):
        def energia(self, l):
            return 1.0
        def t_ec(self, l):
            return math.sqrt(0.4 * l)
    assert abs(infimo_escalonado(lambda l: 0.1, _Unidad(), 1.0, 'escalera', 1.0, 1.5) - math.sqrt(0.4)) < 1.0e-15
    assert bench.longitud_efectiva(2.0, 0.05) == 2.0 and bench.longitud_efectiva(2.00000000002, 0.05) > 2.04
    print('Todas las comprobaciones superadas')


def tol_l_de_la_sonda(res):
    """Separacion entre el cruce y el punto con el que se ha comprobado la pendiente."""
    return res['sonda'][1]


if __name__ == '__main__':
    main()
