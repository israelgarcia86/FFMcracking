# -*- coding: utf-8 -*-
"""Figuras esquematicas del plan (carpeta planning/figuras).

Son ilustraciones de conceptos con funciones modelo, no resultados de Abaqus:
  1. escenarios-minimo.png        Donde cae el minimo de t_CC segun la forma de t_EC.
  2. concentradores-exponentes.png Tension y factores criticos segun el tipo de concentrador.
  3. crecimiento-esquema.png      Salto de iniciacion, tramo inestable, parada y tramo estable.
  4. phase-field-perfiles.png     Perfiles de dano y respuesta homogenea de los modelos AT1 y AT2.
  5. parametrizacion-grieta.png   Parametros de la grieta candidata y topologias.
  6. phase-field-trayectoria.png  Campo de fase sintetico, cresta, polilinea y prefijos.

Requiere Python 3 con numpy y matplotlib. No usa Abaqus ni importa codigo de src/.

Uso (desde la raiz del repositorio):
    python planning/anexos/figuras_esquematicas.py
"""

from __future__ import division, print_function

import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'figuras')


def _acumulado(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def _minimos_locales(y):
    return [i for i in range(1, len(y) - 1) if y[i] < y[i - 1] and y[i] <= y[i + 1]]


# ----------------------------------------------------------------------------
def figura_escenarios():
    l = np.linspace(0.08, 4.0, 2000)
    casos = [
        ('A. Mínimo en el cruce\n($G_{inc}$ creciente: $t_{EC}$ decrece)',
         1.0 + 2.2 * (1.0 - np.exp(-1.2 * l)),
         2.45 / l ** 0.45 + 0.35),
        ('B. Mínimo interior de $t_{EC}$\n($G_{inc}$ con máximo; manda la energía)',
         0.6 + 1.2 * (1.0 - np.exp(-0.8 * l)),
         1.2 / l ** 0.5 + 0.55 * l),
        ('C. Varios mínimos locales\n(función no unimodal)',
         1.0 + 0.55 * l,
         2.35 / l ** 0.6 + 0.95 * np.exp(-((l - 2.1) / 0.33) ** 2)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3), sharey=True)
    for ax, (titulo, tsc, tec) in zip(axes, casos):
        tcc = np.maximum(tsc, tec)
        ax.plot(l, tsc, color='tab:blue', lw=1.5, label='$t_{SC}$')
        ax.plot(l, tec, color='tab:red', lw=1.5, label='$t_{EC}$')
        ax.plot(l, tcc, color='k', lw=3.2, alpha=0.3, label='$t_{CC}$')
        minimos = _minimos_locales(tcc)
        mejor = min(minimos, key=lambda i: tcc[i])
        for i in minimos:
            if i == mejor:
                ax.plot(l[i], tcc[i], 'o', color='k', ms=8, zorder=5)
                ax.annotate('$(l_c, t_c)$', xy=(l[i], tcc[i]), xytext=(l[i] + 0.25, tcc[i] - 0.75),
                            arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=10)
            else:
                ax.plot(l[i], tcc[i], 'o', mfc='white', mec='k', ms=8, zorder=5)
                ax.annotate('mínimo local', xy=(l[i], tcc[i]), xytext=(l[i] - 0.2, tcc[i] + 0.9),
                            arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9, ha='center')
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel('longitud candidata  $l$')
        ax.set_ylim(0.0, 6.0)
        ax.set_xlim(0.0, 4.0)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('factor de carga crítico  $t$')
    axes[0].legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'escenarios-minimo.png'), dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------
def figura_concentradores():
    r = np.logspace(-3, 0, 400)
    lam = 0.6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Tension frente a distancia al concentrador
    kirsch = 1.0 + 0.5 / (1.0 + r) ** 2 + 1.5 / (1.0 + r) ** 4
    ax1.loglog(r, kirsch / 3.0, color='tab:green', lw=1.8, label='taladro: tensión finita ($K_t$ = 3)')
    ax1.loglog(r, 0.6 * r ** (lam - 1.0), color='tab:orange', lw=1.8,
               label=r'entalla en V: $\sigma\sim r^{\lambda-1}$,  $\lambda$ = %.1f' % lam)
    ax1.loglog(r, 0.35 * r ** (-0.5), color='tab:purple', lw=1.8, label=r'grieta: $\sigma\sim r^{-1/2}$')
    ax1.set_xlabel('distancia al concentrador  $r$  (escala arbitraria)')
    ax1.set_ylabel('tensión normal sin grieta (escala arbitraria)')
    ax1.set_title('Campo de tensiones según el concentrador', fontsize=10.5)
    ax1.grid(True, which='both', alpha=0.25)
    ax1.legend(fontsize=8.5, loc='upper right')

    # Factores criticos frente a la longitud candidata (leyes de potencia para l pequena)
    l = np.logspace(-3, 0, 400)
    estilos = [
        ('taladro', 'tab:green', np.full_like(l, 1.0), 0.20 * l ** (-0.5)),
        ('entalla en V', 'tab:orange', 1.6 * l ** (1.0 - lam), 0.28 * l ** (0.5 - lam)),
        ('grieta', 'tab:purple', 2.8 * l ** 0.5, np.full_like(l, 0.42)),
    ]
    for nombre, color, tsc, tec in estilos:
        ax2.loglog(l, tsc, color=color, lw=1.6, ls='-')
        ax2.loglog(l, tec, color=color, lw=1.6, ls='--')
        ax2.plot([], [], color=color, lw=1.6, label=nombre)
    ax2.plot([], [], color='k', lw=1.4, ls='-', label='$t_{SC}$ (trazo continuo)')
    ax2.plot([], [], color='k', lw=1.4, ls='--', label='$t_{EC}$ (trazo discontinuo)')
    ax2.text(1.4e-3, 1.25, r'$t_{SC}\to$ cte', color='tab:green', fontsize=8.5)
    ax2.text(1.4e-3, 9.0, r'$t_{EC}\sim l^{-1/2}$', color='tab:green', fontsize=8.5)
    ax2.text(1.4e-3, 0.062, r'$t_{SC}\sim l^{1-\lambda}$', color='tab:orange', fontsize=8.5)
    ax2.text(1.1e-1, 0.20, r'$t_{EC}\sim l^{1/2-\lambda}$', color='tab:orange', fontsize=8.5)
    ax2.text(1.2e-2, 0.17, r'$t_{SC}\sim l^{1/2}$', color='tab:purple', fontsize=8.5)
    ax2.text(1.4e-3, 0.30, r'$t_{EC}=$ cte (Griffith)', color='tab:purple', fontsize=8.5)
    ax2.set_xlabel('longitud candidata  $l$  (escala arbitraria)')
    ax2.set_ylabel('factor de carga crítico (escala arbitraria)')
    ax2.set_title('Comportamiento de $t_{SC}$ y $t_{EC}$ para grietas cortas', fontsize=10.5)
    ax2.set_ylim(3e-2, 3e1)
    ax2.grid(True, which='both', alpha=0.25)
    ax2.legend(fontsize=8.5, loc='lower right', ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'concentradores-exponentes.png'), dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------
def figura_crecimiento():
    """Modelo de juguete: G(a) con maximo, de modo que hay tramo inestable, parada y tramo estable."""
    gc = 1.0
    a = np.linspace(0.0, 10.0, 20001)
    g = 0.062 * a / (1.0 + (a / 3.2) ** 2.6)       # tasa diferencial a carga unitaria
    re = _acumulado(g, a)
    with np.errstate(divide='ignore', invalid='ignore'):
        ginc = np.where(a > 0, re / a, 0.0)
        tec = np.sqrt(gc * a / re)
    tsc = 1.9 + 2.0 * (1.0 - np.exp(-0.9 * a))
    tcc = np.maximum(tsc, tec)
    i_c = 200 + int(np.argmin(tcc[200:]))
    lc, tc = a[i_c], tcc[i_c]
    # Parada: primera longitud mayor que lc donde tc^2 G vuelve a Gc
    ratio = tc ** 2 * g / gc
    j = i_c + 1
    while j < len(a) - 1 and ratio[j] > 1.0:
        j += 1
    a_par = a[j]
    estable = a >= a_par
    with np.errstate(divide='ignore'):
        t_griffith = np.sqrt(gc / g)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax1.plot(a, tc ** 2 * g / gc, color='tab:purple', lw=1.8, label=r'diferencial  $t_c^2\,G(a)/G_c$')
    ax1.plot(a[1:], tc ** 2 * ginc[1:] / gc, color='tab:red', lw=1.8, label=r'incremental  $t_c^2\,G_{inc}(a)/G_c$')
    ax1.axhline(1.0, color='k', lw=0.8, ls='--')
    ax1.axvspan(lc, a_par, color='tab:orange', alpha=0.15)
    ax1.text(0.5 * (lc + a_par), 0.18, 'crecimiento\ninestable', ha='center', fontsize=9, color='0.25')
    ax1.plot([lc], [1.0], 'o', color='k', ms=7, zorder=5)
    ax1.plot([a_par], [1.0], 's', color='k', ms=7, zorder=5)
    ax1.annotate('salto de iniciación $l_c$', xy=(lc, 1.0), xytext=(lc - 0.3, 1.75),
                 arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9, ha='right')
    ax1.annotate('parada: $G = G_c$', xy=(a_par, 1.0), xytext=(a_par + 0.5, 1.5),
                 arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9)
    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 2.2)
    ax1.set_xlabel('longitud de grieta  $a$')
    ax1.set_ylabel('tasa de liberación de energía / $G_c$  (a la carga $t_c$)')
    ax1.set_title('Balance de energía a la carga de iniciación', fontsize=10.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc='upper right')

    ax2.plot([0.0, 0.0], [0.0, tc], color='0.5', lw=1.5)
    ax2.plot([0.0, lc], [tc, tc], color='tab:red', lw=2.2, label='salto finito (criterio acoplado)')
    ax2.plot([lc, a_par], [tc, tc], color='tab:orange', lw=2.2, ls='--', label='crecimiento inestable a carga constante')
    ax2.plot(a[estable], t_griffith[estable], color='tab:purple', lw=2.2, label=r'crecimiento estable: $t=\sqrt{G_c/G(a)}$')
    ax2.plot([lc], [tc], 'o', color='k', ms=7, zorder=5)
    ax2.plot([a_par], [tc], 's', color='k', ms=7, zorder=5)
    ax2.set_xlim(-0.3, 10.0)
    ax2.set_ylim(0.0, 1.6 * tc)
    ax2.set_xlabel('longitud de grieta  $a$')
    ax2.set_ylabel('factor de carga  $t$')
    ax2.set_title('Historia carga–longitud de grieta', fontsize=10.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc='upper left')
    fig.suptitle('Esquema con una función modelo: iniciación, tramo inestable, parada y tramo estable', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'crecimiento-esquema.png'), dpi=160)
    plt.close(fig)
    return lc, tc, a_par


# ----------------------------------------------------------------------------
def figura_phase_field():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # Perfil optimo del dano a traves de una grieta totalmente desarrollada
    x = np.linspace(-4.0, 4.0, 1601)
    d_at2 = np.exp(-np.abs(x))
    d_at1 = np.where(np.abs(x) <= 2.0, (1.0 - np.abs(x) / 2.0) ** 2, 0.0)
    ax1.plot(x, d_at1, color='tab:blue', lw=1.8, label=r'AT1:  $d=(1-|x|/2\ell)^2$,  soporte $4\ell$')
    ax1.plot(x, d_at2, color='tab:red', lw=1.8, label=r'AT2:  $d=e^{-|x|/\ell}$,  soporte infinito')
    ax1.set_xlabel(r'distancia a la grieta  $x/\ell$')
    ax1.set_ylabel('campo de fase  $d$')
    ax1.set_title('Perfil del campo de fase a través de la grieta', fontsize=10.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc='upper right')

    # Respuesta homogenea 1D con degradacion (1 - d)^2, en unidades de sqrt(Gc/(E*ell))
    e = np.linspace(0.0, 2.2, 1200)          # deformacion / sqrt(Gc/(E ell))
    s_at2 = e / (1.0 + e ** 2) ** 2          # tension / sqrt(E Gc/ell)
    e_c1 = np.sqrt(3.0 / 8.0)
    s_at1 = np.where(e <= e_c1, e, (3.0 / 8.0) ** 2 / np.maximum(e, 1e-12) ** 3)
    ax2.plot(e, s_at1, color='tab:blue', lw=1.8, label='AT1: tramo elástico hasta el umbral')
    ax2.plot(e, s_at2, color='tab:red', lw=1.8, label='AT2: daño desde el inicio de la carga')
    ax2.plot([e_c1], [e_c1], 'o', color='tab:blue', ms=6)
    e_c2 = 1.0 / np.sqrt(3.0)
    ax2.plot([e_c2], [9.0 / 16.0 / np.sqrt(3.0)], 'o', color='tab:red', ms=6)
    ax2.annotate(r'$\sigma_c=\sqrt{3EG_c/(8\ell)}$', xy=(e_c1, e_c1), xytext=(0.95, 0.52),
                 arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9.5, color='tab:blue')
    ax2.annotate(r'$\sigma_c=\frac{9}{16}\sqrt{EG_c/(3\ell)}$', xy=(e_c2, 9.0 / 16.0 / np.sqrt(3.0)),
                 xytext=(1.05, 0.38), arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9.5, color='tab:red')
    ax2.set_xlabel(r'deformación  $\varepsilon\,/\sqrt{G_c/(E\ell)}$')
    ax2.set_ylabel(r'tensión  $\sigma\,/\sqrt{EG_c/\ell}$')
    ax2.set_title('Respuesta homogénea 1D: la longitud $\\ell$ fija la resistencia', fontsize=10.5)
    ax2.set_ylim(0.0, 0.72)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'phase-field-perfiles.png'), dpi=160)
    plt.close(fig)


def figura_parametrizacion():
    """Parametros de la grieta candidata: borde, polilinea, interior y competencia entre una y dos grietas."""
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 4.4))
    gris = '0.85'

    def placa(ax, titulo):
        ax.add_patch(plt.Rectangle((-3.0, -3.0), 6.0, 6.0, fc=gris, ec='0.3', lw=1.0, zorder=0))
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-3.3, 3.3)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(titulo, fontsize=10)
        for lado in ('top', 'right', 'bottom', 'left'):
            ax.spines[lado].set_visible(False)

    # (a) grieta de borde recta: punto de inicio s, angulo theta, longitud l
    ax = axes[0]
    placa(ax, 'a) Grieta recta desde el contorno:\n$(s,\\ \\theta,\\ l)$')
    ax.add_patch(plt.Circle((0.0, 0.0), 1.0, fc='white', ec='0.3', lw=1.0, zorder=1))
    s = np.radians(25.0)
    p0 = np.array([np.cos(s), np.sin(s)])
    th = s + np.radians(-20.0)
    p1 = p0 + 1.5 * np.array([np.cos(th), np.sin(th)])
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color='tab:red', lw=2.5, zorder=3)
    ax.plot([0.0, 2.6 * np.cos(s)], [0.0, 2.6 * np.sin(s)], color='0.4', lw=0.8, ls='--', zorder=2)
    arco = np.linspace(0.0, s, 30)
    ax.plot(0.55 * np.cos(arco), 0.55 * np.sin(arco), color='tab:blue', lw=1.2)
    ax.plot([0.0, 0.9], [0.0, 0.0], color='0.4', lw=0.8, ls='--')
    ax.text(0.62, 0.10, '$s$', color='tab:blue', fontsize=11)
    ax.text(1.95, 1.15, r'$\theta$', color='0.25', fontsize=11)
    ax.text(1.65, -0.02, '$l$', color='tab:red', fontsize=12)
    ax.plot([p0[0]], [p0[1]], 'o', color='k', ms=4, zorder=4)

    # (b) polilinea: grieta actual consolidada y segmento candidato
    ax = axes[1]
    placa(ax, 'b) Polilínea: tramo consolidado\ny tramo candidato')
    ax.add_patch(plt.Circle((0.0, 0.0), 1.0, fc='white', ec='0.3', lw=1.0, zorder=1))
    pts = np.array([[1.0, 0.0], [1.8, 0.15], [2.3, 0.65]])
    ax.plot(pts[:2, 0], pts[:2, 1], color='k', lw=2.5, zorder=3, label='consolidado')
    ax.plot(pts[1:, 0], pts[1:, 1], color='tab:red', lw=2.5, zorder=3, label='candidato')
    ax.plot(pts[:, 0], pts[:, 1], 'o', color='k', ms=4, zorder=4)
    ax.legend(fontsize=8, loc='lower center', framealpha=0.9)

    # (c) grieta interior con dos puntas
    ax = axes[2]
    placa(ax, 'c) Grieta interior:\ndos puntas, longitud total $2a$')
    c0 = np.array([0.2, 0.1])
    d = 1.3 * np.array([np.cos(np.radians(35.0)), np.sin(np.radians(35.0))])
    ax.plot([c0[0] - d[0], c0[0] + d[0]], [c0[1] - d[1], c0[1] + d[1]], color='tab:red', lw=2.5, zorder=3)
    ax.plot([c0[0] - d[0], c0[0] + d[0]], [c0[1] - d[1], c0[1] + d[1]], 'o', color='k', ms=4, zorder=4)
    ax.plot([c0[0]], [c0[1]], '+', color='k', ms=8)
    ax.text(c0[0] + 0.15, c0[1] - 0.45, '$2a$', color='tab:red', fontsize=12)

    # (d) una grieta frente a dos simetricas
    ax = axes[3]
    placa(ax, 'd) Topología: ¿una grieta\no dos simétricas?')
    ax.add_patch(plt.Circle((0.0, 0.0), 1.0, fc='white', ec='0.3', lw=1.0, zorder=1))
    ax.plot([1.0, 2.2], [0.0, 0.0], color='tab:red', lw=2.5, zorder=3)
    ax.plot([-1.0, -2.2], [0.0, 0.0], color='tab:red', lw=2.5, ls=':', zorder=3)
    ax.plot([0.0, 0.0], [-3.0, 3.0], color='0.4', lw=0.8, ls='-.')
    ax.text(0.08, 2.45, 'plano de\nsimetría', fontsize=7.5, color='0.3')
    ax.text(-2.9, -1.0, 'sólo si el modelo\nno impone simetría', fontsize=7.5, color='tab:red')

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(os.path.join(FIG_DIR, 'parametrizacion-grieta.png'), dpi=160)
    plt.close(fig)


def _rdp(puntos, tol):
    """Simplificacion de polilineas de Ramer-Douglas-Peucker."""
    if len(puntos) < 3:
        return puntos
    a, b = puntos[0], puntos[-1]
    ab = b - a
    norma = np.hypot(ab[0], ab[1])
    if norma == 0.0:
        dist = np.hypot(puntos[:, 0] - a[0], puntos[:, 1] - a[1])
    else:
        dist = np.abs(ab[0] * (puntos[:, 1] - a[1]) - ab[1] * (puntos[:, 0] - a[0])) / norma
    i = int(np.argmax(dist))
    if dist[i] <= tol:
        return np.array([a, b])
    izq = _rdp(puntos[:i + 1], tol)
    der = _rdp(puntos[i:], tol)
    return np.vstack([izq[:-1], der])


def figura_pf_trayectoria():
    """Campo de fase SINTETICO alrededor de un taladro: banda, cresta, polilinea y prefijos."""
    ell = 0.22
    xs = np.linspace(0.0, 5.2, 521)
    ys = np.linspace(-1.6, 3.0, 461)
    X, Y = np.meshgrid(xs, ys)
    # Trayectoria de referencia: nace en el borde del taladro y se curva
    u = np.linspace(0.0, 1.0, 600)
    cx = 1.0 + 3.6 * u
    cy = 1.9 * u ** 1.8
    dist = np.full(X.shape, np.inf)
    for k in range(0, len(u), 3):
        dist = np.minimum(dist, np.hypot(X - cx[k], Y - cy[k]))
    d = np.exp(-dist / ell)
    hueco = np.hypot(X, Y) < 1.0
    d = np.ma.array(d, mask=hueco)

    # Cresta: maximo del campo en cada columna de la rejilla, dentro del tramo danado
    cresta = []
    for j in range(len(xs)):
        col = d[:, j]
        if col.count() == 0:
            continue
        i = int(np.ma.argmax(col))
        if col[i] > 0.85 and xs[j] >= 1.0:
            cresta.append((xs[j], ys[i]))
    cresta = np.array(cresta)
    poli = _rdp(cresta, 0.03)
    tramos = np.hypot(np.diff(poli[:, 0]), np.diff(poli[:, 1]))
    arco = np.concatenate([[0.0], np.cumsum(tramos)])

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    im = ax.pcolormesh(X, Y, d, cmap='YlOrRd', shading='auto', vmin=0.0, vmax=1.0)
    ax.add_patch(plt.Circle((0.0, 0.0), 1.0, fc='white', ec='0.3', lw=1.0, zorder=2))
    ax.plot(poli[:, 0], poli[:, 1], '-', color='tab:blue', lw=2.0, zorder=4,
            label='polilínea extraída de la cresta (%d vértices)' % len(poli))
    ax.plot(poli[:, 0], poli[:, 1], 'o', color='tab:blue', ms=4, zorder=5)
    for frac, nombre in ((0.3, '$s_1$'), (0.6, '$s_2$'), (0.9, '$s_3$')):
        s = frac * arco[-1]
        px = np.interp(s, arco, poli[:, 0])
        py = np.interp(s, arco, poli[:, 1])
        ax.plot([px], [py], 's', color='k', ms=7, zorder=6)
        ax.annotate(nombre, xy=(px, py), xytext=(px + 0.12, py - 0.32), fontsize=11, zorder=6)
    ax.plot([], [], 's', color='k', ms=7, label=r'prefijos $\Gamma(s)$ evaluados con el criterio acoplado')
    ax.set_xlim(0.0, 5.2)
    ax.set_ylim(-1.6, 3.0)
    ax.set_aspect('equal')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')
    ax.set_title('Campo de fase sintético: de la banda de daño a la familia de grietas candidatas', fontsize=10.5)
    ax.legend(fontsize=8.5, loc='lower right', framealpha=0.95)
    barra = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    barra.set_label('campo de fase  $d$')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'phase-field-trayectoria.png'), dpi=160)
    plt.close(fig)
    return len(cresta), len(poli), arco[-1]


def main():
    if not os.path.isdir(FIG_DIR):
        os.makedirs(FIG_DIR)
    figura_escenarios()
    figura_concentradores()
    lc, tc, a_par = figura_crecimiento()
    print('crecimiento (modelo de juguete): lc = %.3f, tc = %.3f, parada en a = %.3f' % (lc, tc, a_par))
    figura_phase_field()
    figura_parametrizacion()
    n_cresta, n_poli, longitud = figura_pf_trayectoria()
    print('trayectoria sintetica: %d puntos de cresta -> %d vertices, longitud %.3f' % (n_cresta, n_poli, longitud))
    print('Figuras guardadas en %s' % os.path.normpath(FIG_DIR))


if __name__ == '__main__':
    main()
