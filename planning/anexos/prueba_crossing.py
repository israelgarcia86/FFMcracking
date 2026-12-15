# -*- coding: utf-8 -*-
"""Pruebas de esfuerzo del prototipo de 'crossing' (anexos/prototipo_crossing.py). No usan Abaqus.

1. Casos aleatorios con solucion conocida. t_SC y t_EC son funciones analiticas a trozos en [1, 4]. El minimo
   exacto de cada tramo sale de sus extremos, de los limites laterales, de los puntos estacionarios y de los
   cruces, sin usar el prototipo. Seis familias: cruce unico suave; minimo interior suave; RE en escalones, con
   o sin tramo inicial nulo; RE potencial a trozos; varios valles y mesetas; escalones de t_EC con tramos
   infinitos. En las cuatro primeras RE no decrece. El valor observado lleva un error acotado por el margen.
   Se comprueba que:
     - el presupuesto no se supera y cada lanzamiento se cuenta;
     - los signos que se dan por claros lo son;
     - la cota superior del punto devuelto no queda por debajo de su valor real;
     - cada brecha acota el error real del punto devuelto en su tramo;
     - en un cruce unico sin ruido se alcanza una de las dos tolerancias;
     - en las familias con RE no decreciente los datos resultan compatibles con la hipotesis;
     - si se pidio certificar y la busqueda dice que ha convergido, la brecha global esta cerrada.
2. Matriz de terminacion. Diez parejas de funciones, presupuestos de 1 a 30, barridos de 2 a 12 puntos, con y
   sin certificacion, con y sin margen, y tolerancias de 1e-8. Toda ejecucion debe terminar sin pasar de su
   presupuesto y devolver todas las claves.

El oraculo de la primera prueba lo escribio uno de los revisores de la segunda ronda del 8 de diciembre de 2026
(Anexo C) para atacar la version anterior del prototipo. Aqui se usa contra la nueva.

Uso (desde la raiz del repositorio):
    python planning/anexos/prueba_crossing.py [numero de casos aleatorios; por defecto 6000]
"""
from __future__ import division, print_function

import bisect
import importlib.util
import itertools
import math
import os
import random
import sys
from collections import Counter

import numpy as np

sys.dont_write_bytecode = True      # no dejar __pycache__ en la carpeta del plan
_AQUI = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('prototipo_crossing', os.path.join(_AQUI, 'prototipo_crossing.py'))
proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proto)

Z = math.log(4.0)
NUDOS = np.linspace(0.0, Z, 9).tolist()
INF = float('inf')
SEMILLA = 6020817


def _raices(a2, a1, a0):
    """Raices reales de a2 z^2 + a1 z + a0."""
    if a2 == 0.0:
        return [] if a1 == 0.0 else [-a0 / a1]
    d = a1 * a1 - 4.0 * a2 * a0
    if d < 0.0:
        return []
    s = math.sqrt(d)
    return [(-a1 + s) / (2.0 * a2), (-a1 - s) / (2.0 * a2)]


class Caso(object):
    """ln t_SC = s z + b y ln t_EC = (A z + B) z + C en cada tramo, con z = ln l."""

    def __init__(self, j):
        g = random.Random(SEMILLA + j)
        self.g = g
        self.familia = familia = j % 6
        self.s = g.uniform(0.02, 0.7) if j % 7 else 0.0
        self.b = g.uniform(-0.3, 0.3)
        self.tramos = []
        self.criticos = []
        s, b = self.s, self.b
        medio = g.uniform(0.08 * Z, 0.92 * Z)
        q = g.uniform(0.15, 1.0)
        en_medio = s * medio + b
        liberada = [-2.0 * g.uniform(-0.2, 0.3)]
        filas = [g.uniform(-0.5, 0.9)]
        nulos = g.randrange(0, 3) if j % 9 == 2 else 0
        for i in range(8):
            liberada.append(liberada[-1] + g.uniform(0.0, 0.5))
            filas.append(g.uniform(-0.55, 0.9) if i % 4 != 3 else filas[-1])
        for i, (izq, der) in enumerate(zip(NUDOS, NUDOS[1:])):
            if familia == 0:                        # cruce unico suave
                A, B, C = 0.0, -q, en_medio + q * medio
            elif familia == 1:                      # minimo interior suave, RE no decrece
                A, B, C = 0.10, -0.20 * medio, 0.03 + 0.10 * medio * medio
            elif familia == 2:                      # RE en escalones; al principio puede ser nula
                A, B, C = 0.0, 0.5, (-liberada[i] / 2.0 if i >= nulos else INF)
            elif familia == 3:                      # RE potencial a trozos, no decrece
                ritmo = (liberada[i + 1] - liberada[i]) / (der - izq)
                A, B, C = 0.0, 0.5 * (1.0 - ritmo), -0.5 * (liberada[i] - ritmo * izq)
            elif familia == 4:                      # varios valles y mesetas, RE sin restriccion
                ritmo = (filas[i + 1] - filas[i]) / (der - izq)
                A, B, C = 0.0, ritmo, filas[i] - ritmo * izq
            else:                                   # escalones de t_EC, con tramos infinitos
                A, B, C = 0.0, 0.0, (INF if (i + j) % 11 == 0 else filas[i])
            self.tramos.append((A, B, C))
            puntos = []
            if math.isfinite(C):
                puntos = _raices(A, B - s, C - b) + ([-B / (2.0 * A)] if A else [])
            self.criticos.append([z for z in puntos if izq < z < der])

    def _tramo(self, z):
        return max(0, min(7, bisect.bisect_right(NUDOS, z) - 1))

    def t_sc(self, x):
        return math.exp(self.s * math.log(x) + self.b)

    def t_ec(self, x):
        z = math.log(x)
        A, B, C = self.tramos[self._tramo(z)]
        return math.exp((A * z + B) * z + C)

    def minimo(self, u, v):
        """Minimo exacto de max(t_SC, t_EC) en [u, v]."""
        zu, zv = math.log(u), math.log(v)
        mejor = INF
        for x in (u, v):
            mejor = min(mejor, max(self.t_sc(x), self.t_ec(x)))
        for i in range(self._tramo(zu), self._tramo(zv) + 1):
            izq, der = max(zu, NUDOS[i]), min(zv, NUDOS[i + 1])
            if not izq < der:
                continue
            A, B, C = self.tramos[i]
            for z in [izq, der] + [z for z in self.criticos[i] if izq < z < der]:
                mejor = min(mejor, math.exp(max(self.b + self.s * z, (A * z + B) * z + C)))
        return mejor


def casos_aleatorios(n):
    cuenta, motivos, escenarios = Counter(), Counter(), Counter()
    exceso = {'brecha_cruce': 0.0, 'brecha_a0': 0.0, 'brecha_global': 0.0}
    for j in range(n):
        caso = Caso(j)
        g = caso.g
        eta = (0.0, 0.02, 0.08)[(j // 6) % 3]
        fase, frecuencia, modo = g.uniform(0.0, 2.0 * math.pi), g.uniform(1.0, 40.0), g.randrange(3)
        observados, lanzados = {}, []

        def observado(x):
            lanzados.append(x)
            onda = math.sin(fase + frecuencia * math.log(x))
            observados[x] = caso.t_ec(x) * math.exp(eta * (onda if modo else math.copysign(1.0, onda)))
            return observados[x]

        presupuesto = (1 + ((j // 11) % 36)) if j % 4 else 100
        certificar = (j // 11) % 2 == 0
        tol_t, tol_l = 1.0e-3, 3.0e-4
        r = proto.crossing(caso.t_sc, observado, 1.0, 4.0, n0=2 + (j % 11), presupuesto=presupuesto, tol_t=tol_t,
                           tol_l=tol_l, eta=eta, certificar=certificar, celdas=caso.familia < 4,
                           estrechar=(j // 3) % 2 == 0)
        motivos[r['motivo']] += 1
        escenarios[r['escenario']] += 1
        assert r['n'] == len(lanzados) == len(set(lanzados)) <= presupuesto
        assert set(r['evaluadas']) == set(observados) and set(r) == set(proto.CLAVES)
        assert r['converged'] == (r['motivo'] == 'tolerancia')
        assert not r['respaldo'] or r['motivo'] in ('presupuesto agotado', 'no aplicable')
        cuenta['ejecuciones'] += 1
        w = r['l']
        if w is None:
            assert r['motivo'] in ('sin candidato finito', 'presupuesto agotado')
            continue
        real = max(caso.t_sc(w), caso.t_ec(w))
        assert max(caso.t_sc(w), observados[w]) == r['t']
        assert real <= r['t_sup'] * (1.0 + 1.0e-12)
        cuenta['cotas superiores'] += 1
        for x in observados:
            h_obs = math.log(caso.t_sc(x)) - math.log(observados[x])
            h_real = math.log(caso.t_sc(x)) - math.log(caso.t_ec(x))
            assert not (h_obs < -eta and h_real > 1.0e-12) and not (h_obs > eta and h_real < -1.0e-12)
        for clave, desde in (('brecha_cruce', r['a']), ('brecha_a0', r['a0']), ('brecha_global', 1.0)):
            if r[clave] is None or desde is None:
                continue
            optimo = caso.minimo(desde, 4.0)
            assert r['t_sup'] / (1.0 + r[clave]) <= optimo * (1.0 + 1.0e-10), (j, clave)
            assert real <= optimo * (1.0 + r[clave]) * (1.0 + 1.0e-10), (j, clave)
            cuenta[clave] += 1
            if math.isfinite(r[clave]):
                exceso[clave] = max(exceso[clave], real / optimo - 1.0 - r[clave])
        if caso.familia < 4 and r['re_compatible'] is not None:
            assert r['re_compatible'], j
            cuenta['compatibles'] += 1
        if caso.familia == 0 and eta == 0.0 and r['motivo'] == 'tolerancia':
            cruce = math.exp(next(z for zs in caso.criticos for z in zs))
            assert real / caso.minimo(1.0, 4.0) - 1.0 <= tol_t + 1.0e-10 or abs(w - cruce) <= tol_l + 1.0e-10, j
            cuenta['cruce unico sin ruido'] += 1
        if r['converged'] and certificar:
            assert r['brecha_global'] is not None and r['brecha_global'] <= tol_t + 1.0e-12
            cuenta['certificadas'] += 1
    print('Casos aleatorios: %d (semilla %d + j)' % (n, SEMILLA))
    print('  motivos de parada: %s' % ', '.join('%s %d' % par for par in sorted(motivos.items())))
    print('  escenarios: %s' % ', '.join('%s %d' % (k or 'sin punto', v) for k, v in sorted(
        escenarios.items(), key=lambda par: str(par[0]))))
    print('  comprobaciones hechas: %s' % ', '.join('%s %d' % par for par in sorted(cuenta.items())))
    print('  mayor exceso del error real sobre su brecha (debe ser cero salvo redondeo): %s' % ', '.join(
        '%s %.1e' % par for par in sorted(exceso.items())))
    assert max(exceso.values()) < 1.0e-12


def matriz_de_terminacion():
    funciones = [
        (lambda x: x, lambda x: 1.0), (lambda x: x, lambda x: 2.0), (lambda x: x, lambda x: 4.0),
        (lambda x: 2.0, lambda x: 2.0), (lambda x: 2.0, lambda x: INF),
        (lambda x: x, lambda x: 5.0 if x < 2.3 else 1.0), (lambda x: x, lambda x: INF if x < 2.2 else 1.5),
        (lambda x: 1.1, lambda x: 1.2 + 0.15 * (x - 2.0) ** 2),
        (lambda x: 1.0 + 0.2 * x, lambda x: (1.0 + 0.2 * x) * math.exp(-0.8 * (x - 2.0) * (x - 3.0) * (x - 3.6))),
        (lambda x: 0.2, lambda x: 1.0 + min(1.0, abs(x - 2.0) / 0.4)),
    ]
    motivos = Counter()
    n = 0
    for (t_sc, t_ec), presupuesto, n0, certificar, eta in itertools.product(
            funciones, range(1, 31), range(2, 13), (False, True), (0.0, 0.03)):
        lanzados = []

        def contada(x):
            lanzados.append(x)
            return t_ec(x)

        r = proto.crossing(t_sc, contada, 1.0, 4.0, n0=n0, presupuesto=presupuesto, tol_l=1.0e-8, tol_t=1.0e-8,
                           certificar=certificar, eta=eta)
        assert r['n'] == len(lanzados) == len(set(lanzados)) <= presupuesto and set(r) == set(proto.CLAVES)
        motivos[r['motivo']] += 1
        n += 1
    print('Matriz de terminacion: %d ejecuciones, todas terminan dentro de su presupuesto' % n)
    print('  motivos de parada: %s' % ', '.join('%s %d' % par for par in sorted(motivos.items())))


if __name__ == '__main__':
    casos_aleatorios(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
    matriz_de_terminacion()
    print('Todas las comprobaciones superadas')
