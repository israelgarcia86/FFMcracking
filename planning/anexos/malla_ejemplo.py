# -*- coding: utf-8 -*-
"""Tamano real de los elementos de la malla del ejemplo junto a la linea de la grieta (y = 0).

Lee el archivo de entrada del ejemplo 1 (solo lectura). No usa Abaqus ni importa nada de src/.
Requiere Python 3 con numpy.

Uso (desde la raiz del repositorio):
    python planning/anexos/malla_ejemplo.py

Cuatro medidas, porque cada una responde a una pregunta distinta:
  * raiz del area del elemento: un tamano medio, sin direccion;
  * cuerda de la recta y = 0 dentro de cada elemento que corta: es el escalon en el que cambiaria la
    longitud efectiva de la grieta XFEM si la punta queda siempre en un borde de elemento;
  * longitud de las aristas casi horizontales cercanas a y = 0;
  * mayor tramo vertical contenido en cada elemento: es su tamano en la direccion normal a una grieta
    horizontal, la que manda en phase field, porque el dano varia sobre todo en esa direccion.
Al final, la raiz del area y el tramo vertical en franjas mas anchas, del tamano de la banda de dano de phase field.
"""
from __future__ import division, print_function

import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(AQUI, os.pardir, os.pardir, 'samples', 'sample1_OpenHoleCrackFixed', 'OpenHoleLongDEF-fmesh-00.inp')
BANDA = 0.025                       # semiancho de la banda |y| < BANDA
TRAMOS = [(1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 6.0), (6.0, 10.0)]
PUNTA_EN_EL_CRUCE = (3.0, 3.2)      # la grieta nace en x = 1: longitudes de 2.0 a 2.2
FRANJAS_PHASE_FIELD = (0.025, 0.6, 1.8, 4.3)   # semianchos |y| para medir la malla en toda la banda de dano
ELEMENTOS_POR_LONGITUD = 5          # elementos que se piden dentro de la longitud interna de phase field
LONGITUDES_AT2 = (0.4, 0.5, 0.6)    # longitudes internas que se comprueban, con su banda de dano l * ln 20


def leer_malla(ruta):
    nodos, elementos, modo = {}, [], None
    with open(ruta, 'r') as fh:
        for linea in fh:
            s = linea.strip()
            if not s or s.startswith('**'):
                continue
            if s.startswith('*'):
                bajo = s.lower()
                if bajo.startswith('*end part'):
                    break
                modo = 'nodo' if bajo.startswith('*node') else ('elemento' if bajo.startswith('*element,') else None)
                continue
            p = s.split(',')
            if modo == 'nodo':
                nodos[int(p[0])] = (float(p[1]), float(p[2]))
            elif modo == 'elemento':
                elementos.append([int(v) for v in p[1:5]])
    etiquetas = sorted(nodos)
    indice = dict((k, i) for i, k in enumerate(etiquetas))
    xy = np.array([nodos[k] for k in etiquetas])
    conn = np.array([[indice[n] for n in e] for e in elementos])
    return xy, conn


def cuerdas(X, Y):
    """Centro y longitud del tramo de la recta y = 0 dentro de cada elemento que corta."""
    centros, largos = [], []
    for e in np.where((Y.min(1) < 0.0) & (Y.max(1) > 0.0))[0]:
        cortes = []
        for k in range(4):
            x1, y1, x2, y2 = X[e, k], Y[e, k], X[e, (k + 1) % 4], Y[e, (k + 1) % 4]
            if (y1 < 0.0) != (y2 < 0.0):
                cortes.append(x1 + (x2 - x1) * (0.0 - y1) / (y2 - y1))
        if len(cortes) >= 2 and max(cortes) - min(cortes) > 1.0e-12:
            centros.append(0.5 * (min(cortes) + max(cortes)))
            largos.append(max(cortes) - min(cortes))
    return np.array(centros), np.array(largos)


def tramo_vertical(X, Y):
    """Mayor tramo vertical contenido en cada elemento.

    En un cuadrilatero convexo de lados rectos ese tramo pasa por uno de los cuatro vertices: basta cortar el
    elemento con la vertical de cada vertice. No es la altura de la caja que lo envuelve, que es mayor o igual.
    """
    X1, Y1 = np.roll(X, -1, axis=1), np.roll(Y, -1, axis=1)
    mayor = np.zeros(len(X))
    for v in range(4):
        xv = X[:, v][:, None]
        corta = (np.minimum(X, X1) <= xv) & (xv <= np.maximum(X, X1)) & (X != X1)
        with np.errstate(divide='ignore', invalid='ignore'):
            yc = Y + (xv - X) * (Y1 - Y) / (X1 - X)
        mayor = np.maximum(mayor, np.where(corta, yc, -np.inf).max(1) - np.where(corta, yc, np.inf).min(1))
    return mayor


def resumen(v):
    return 'n = %3d, mediana %.3f, de %.3f a %.3f' % (len(v), np.median(v), v.min(), v.max()) if len(v) else 'sin datos'


def main():
    xy, conn = leer_malla(INP)
    X, Y = xy[conn, 0], xy[conn, 1]
    area = 0.5 * np.abs((X[:, 0] - X[:, 2]) * (Y[:, 1] - Y[:, 3]) - (X[:, 1] - X[:, 3]) * (Y[:, 0] - Y[:, 2]))
    lado = np.sqrt(area)
    cx, cy = X.mean(1), Y.mean(1)
    print('nodos: %d, elementos: %d, area: %.2f' % (len(xy), len(conn), area.sum()))
    print('raiz del area: media global %.4f, mediana %.4f, percentiles 5 y 95: %.3f y %.3f, maximo %.3f' % (
        np.sqrt(area.sum() / len(conn)), np.median(lado), np.percentile(lado, 5), np.percentile(lado, 95), lado.max()))
    sobre = xy[np.abs(xy[:, 1]) < 1.0e-9]
    print('nodos sobre y = 0: %d -> %s' % (len(sobre), ', '.join('(%.3f, %.3f)' % (p[0], p[1]) for p in sobre)))

    centros, largos = cuerdas(X, Y)
    print('la recta y = 0 corta %d elementos; suma de cuerdas %.4f (ligamento: 9)' % (len(largos), largos.sum()))
    print('cuerdas en todo el ligamento: ' + resumen(largos))

    aristas = set()
    for e in conn:
        for k in range(4):
            aristas.add((min(e[k], e[(k + 1) % 4]), max(e[k], e[(k + 1) % 4])))
    aristas = np.array(sorted(aristas))
    p1, p2 = xy[aristas[:, 0]], xy[aristas[:, 1]]
    largo_arista = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    xm = 0.5 * (p1[:, 0] + p2[:, 0])
    horizontal = (np.abs(p1[:, 1]) < BANDA) & (np.abs(p2[:, 1]) < BANDA) & (
        np.abs(p2[:, 0] - p1[:, 0]) > np.abs(p2[:, 1] - p1[:, 1]))

    print('\n| x | raiz del area, centro en la banda | cuerda de y = 0 | arista casi horizontal en la banda |')
    print('|---|---|---|---|')
    for lo, hi in TRAMOS + [PUNTA_EN_EL_CRUCE]:
        a = lado[(np.abs(cy) < BANDA) & (cx >= lo) & (cx < hi)]
        c = largos[(centros >= lo) & (centros < hi)]
        h = largo_arista[horizontal & (xm >= lo) & (xm < hi)]
        print('| %.1f a %.1f | %s | %s | %s |' % (lo, hi, resumen(a), resumen(c), resumen(h)))
    banda = lado[(np.abs(cy) < BANDA) & (cx >= 1.0)]
    print('\nmayor elemento con centro en la banda: %.3f; mayor arista casi horizontal: %.3f' % (
        banda.max(), largo_arista[horizontal].max()))

    # Phase field: la banda de dano es mucho mas ancha que la linea de la grieta. Para AT2 con l = 0.6,
    # d > 0.05 hasta 1.8 a cada lado (l * ln 20); para AT1 con l = 2.14, la banda mide 4 l: 4.3 a cada lado.
    print('\n| semiancho de la franja | elementos | raiz del area: mediana | percentil 95 | maximo |')
    print('|---|---|---|---|---|')
    for semiancho in FRANJAS_PHASE_FIELD:
        v = lado[(np.abs(cy) < semiancho) & (cx >= 1.0)]
        print('| %.3f | %d | %.3f | %.3f | %.3f |' % (semiancho, len(v), np.median(v), np.percentile(v, 95), v.max()))

    # La raiz del area no tiene direccion. Para una grieta horizontal importa el tamano vertical del elemento.
    vertical = tramo_vertical(X, Y)
    print('\n| longitud interna | semiancho de la banda | elementos | tramo vertical: mediana | percentil 95 | maximo '
          '| elementos que pasan de l/%d | longitud minima para %d elementos |' % (
              ELEMENTOS_POR_LONGITUD, ELEMENTOS_POR_LONGITUD))
    print('|---|---|---|---|---|---|---|---|')
    for longitud in LONGITUDES_AT2:
        semiancho = longitud * np.log(20.0)
        v = vertical[(np.abs(cy) < semiancho) & (cx >= 1.0)]
        print('| %.2f | %.3f | %d | %.3f | %.3f | %.4f | %d | %.3f |' % (
            longitud, semiancho, len(v), np.median(v), np.percentile(v, 95), v.max(),
            int(np.sum(v > longitud / ELEMENTOS_POR_LONGITUD)), ELEMENTOS_POR_LONGITUD * v.max()))
    k = int(np.argmax(np.where((np.abs(cy) < LONGITUDES_AT2[0] * np.log(20.0)) & (cx >= 1.0), vertical, 0.0)))
    print('\nmayor tramo vertical en la banda de l = %.2f: %.4f, en el elemento de centro (%.3f, %.3f); '
          'raiz de su area: %.3f' % (LONGITUDES_AT2[0], vertical[k], cx[k], cy[k], lado[k]))


if __name__ == '__main__':
    main()
