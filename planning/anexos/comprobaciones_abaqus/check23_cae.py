# -*- coding: utf-8 -*-
"""Comprobaciones 2 y 3 del 7 de diciembre de 2026 (Anexo B). Necesitan licencia de Abaqus/CAE.

Uso, desde esta carpeta:
    1. Copiar aqui los dos ODB del ejemplo 1 (samples/sample1_OpenHoleCrackFixed/compFiles) con los
       nombres intacto.odb (el -EC-without) y grieta.odb (el -EC-with). Se trabaja sobre copias.
    2. abaqus cae noGUI=check23_cae.py
    3. Leer resultado23.txt y borrar las copias y los archivos de los jobs.

Que hace:
2. La extraccion de tensiones y la energia disipada de FFMcracking, con el ODB abierto en solo lectura
   y, para comparar, en lectura y escritura. No resuelve nada.
3. Modelo minimo de dos piezas y dos materiales: que ocurre si el dano MAXPS se da a un material
   que no esta en el dominio enriquecido, o si le falta al que si lo esta. Del mismo resultado se lee
   como se relaciona NFORC con las fuerzas exteriores y el estado de los elementos enriquecidos.
Todo se escribe en esta carpeta. No se modifica nada mas del repositorio.
"""
from __future__ import print_function, division
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True            # no dejar __pycache__ en el repositorio
carpeta = os.getcwd()                     # se lanza desde la carpeta que contiene este script y las copias de los ODB
raiz_repo = carpeta
while not os.path.isfile(os.path.join(raiz_repo, 'src', '__init__.py')):
    padre = os.path.dirname(raiz_repo)
    if padre == raiz_repo:
        raise RuntimeError('Hay que lanzarlo desde una carpeta situada dentro del repositorio FFMcracking')
    raiz_repo = padre
if raiz_repo not in sys.path:
    sys.path.insert(0, raiz_repo)

# Las importaciones con asterisco van primero: traen miles de nombres (por ejemplo la constante LOG)
# y pisarian cualquier variable propia definida antes.
from abaqus import *
from abaqusConstants import *
from caeModules import *
from odbAccess import openOdb
import regionToolset
import mesh
import numpy as np
from src import FFMcracking as FFM

# Nombres propios y de la biblioteca estandar, definidos DESPUES de las importaciones con asterisco
import os, sys, time, traceback
import builtins as _bi
(open, sum, max, min, round, sorted, float, str, list, dict, len, abs, bool, range, any, all, repr, print) = (
    _bi.open, _bi.sum, _bi.max, _bi.min, _bi.round, _bi.sorted, _bi.float, _bi.str, _bi.list, _bi.dict,
    _bi.len, _bi.abs, _bi.bool, _bi.range, _bi.any, _bi.all, _bi.repr, _bi.print)

fichero_salida = open(os.path.join(carpeta, 'resultado23.txt'), 'w')


def anota(*partes):
    texto = ' '.join(str(p) for p in partes)
    fichero_salida.write(texto + '\n')
    fichero_salida.flush()
    try:
        print(texto)
    except Exception:
        pass


def seccion(titulo):
    anota('')
    anota('=' * 78)
    anota(titulo)
    anota('=' * 78)


anota('importaciones correctas; numpy', np.__version__, '; python', sys.version.split()[0])

sigma_c, g_c = 70.0, 0.4
mat_ffm = FFM.FFM_Material(sigmac=sigma_c, tauc=0.0, Gc1=g_c, Gc2=0.0)
modelo_ffm = FFM.FFM_InputModel('', '', 'Loading', '', mat_ffm)
p_ini, p_fin = (1.0, 0.0, 0.0), (4.5, 0.0, 0.0)          # grieta del ejemplo 1


def hay_lck(nombre):
    return os.path.exists(os.path.join(carpeta, nombre + '.lck'))


# ------------------------------------------------------------------------------------------
seccion('2. Extraccion de tensiones y energia disipada con el ODB en solo lectura')
resultados = {}
for etiqueta, solo_lectura in (('solo lectura', True), ('lectura y escritura (como hoy)', False)):
    try:
        t0 = time.time()
        odb = openOdb(os.path.join(carpeta, 'intacto.odb'), readOnly=solo_lectura)
        try:
            lck = hay_lck('intacto')
            stt, snn, stn = FFM.extractStressesBetween2points(session, odb, p_ini, p_fin)
            t_sc = FFM.evaluate_stress_criterion(stt, snn, stn, modelo_ffm)
            resultados[etiqueta] = (t_sc, np.array(snn, dtype=float))
            anota('%-32s t_SC = %r | puntos = %d | snn min = %.6f max = %.6f | .lck mientras esta abierto: %s | %.1f s' % (
                etiqueta, t_sc, len(snn), float(np.amin(snn)), float(np.amax(snn)), lck, time.time() - t0))
        finally:
            odb.close()
        anota('%-32s .lck tras cerrar: %s' % ('', hay_lck('intacto')))
    except Exception:
        anota(etiqueta, '-> EXCEPCION')
        anota(traceback.format_exc())
if len(resultados) == 2:
    (ta, sa), (tb, sb) = resultados['solo lectura'], resultados['lectura y escritura (como hoy)']
    iguales = (len(sa) == len(sb)) and bool(np.all(sa == sb))
    anota('mismo perfil de tensiones en los dos modos:', iguales, '| mismo t_SC:', ta == tb)
    anota('referencia del ejemplo 1 en AGENTS.md (t_CC): 3.9020145683789984')

grieta = FFM.FFM_Crack([p_ini, p_fin])
for etiqueta, solo_lectura in (('solo lectura', True), ('lectura y escritura (como hoy)', False)):
    try:
        odb = openOdb(os.path.join(carpeta, 'grieta.odb'), readOnly=solo_lectura)
        try:
            de = FFM.evaluate_DE(grieta, modelo_ffm, odb, session)
            anota('%-32s DE = %r (esperado Gc*3.5 = %r) | .lck mientras esta abierto: %s' % (etiqueta, de, g_c * 3.5, hay_lck('grieta')))
        finally:
            odb.close()
    except Exception:
        anota('evaluate_DE,', etiqueta, '-> EXCEPCION')
        anota(traceback.format_exc())


# ------------------------------------------------------------------------------------------
seccion('3. Modelo minimo de dos piezas: dano MAXPS y dominio enriquecido')
max_sigma, max_d = mat_ffm.maxsigma, mat_ffm.maxd


def construir(nombre, materiales_con_dano):
    m = mdb.Model(name=nombre)
    for mat_nombre, modulo, nu in (('MatA', 70000.0, 0.3), ('MatB', 3000.0, 0.35)):
        mat = m.Material(name=mat_nombre)
        mat.Elastic(table=((modulo, nu),))
        if mat_nombre in materiales_con_dano:
            mat.MaxpsDamageInitiation(table=((max_sigma,),))
            mat.maxpsDamageInitiation.DamageEvolution(type=DISPLACEMENT, table=((max_d,),))
    for pieza, mat_nombre in (('PA', 'MatA'), ('PB', 'MatB')):
        s = m.ConstrainedSketch(name='__profile__', sheetSize=40.0)
        s.rectangle(point1=(0.0, 0.0), point2=(10.0, 10.0))
        p = m.Part(name=pieza, dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
        p.BaseShell(sketch=s)
        del m.sketches['__profile__']
        m.HomogeneousSolidSection(name='Sec' + pieza, material=mat_nombre, thickness=None)
        p.SectionAssignment(region=regionToolset.Region(faces=p.faces), sectionName='Sec' + pieza)
        p.seedPart(size=1.0, deviationFactor=0.1, minSizeFactor=0.1)
        p.setElementType(regions=(p.faces,), elemTypes=(mesh.ElemType(elemCode=CPS4R, elemLibrary=STANDARD),
                                                        mesh.ElemType(elemCode=CPS3, elemLibrary=STANDARD)))
        p.generateMesh()
    a = m.rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    ia = a.Instance(name='A-1', part=m.parts['PA'], dependent=ON)
    ib = a.Instance(name='B-1', part=m.parts['PB'], dependent=ON)
    a.translate(instanceList=('B-1',), vector=(20.0, 0.0, 0.0))
    ia, ib = a.instances['A-1'], a.instances['B-1']

    def borde(inst, y):
        return inst.edges.getByBoundingBox(xMin=-1.0e3, xMax=1.0e3, yMin=y - 1.0e-6, yMax=y + 1.0e-6)

    a.Set(edges=borde(ia, 0.0), name='A_BOT')
    a.Set(edges=borde(ia, 10.0), name='A_TOP')
    a.Set(edges=borde(ib, 0.0), name='B_BOT')
    a.Set(edges=borde(ib, 10.0), name='B_TOP')
    a.Surface(side1Edges=borde(ib, 10.0), name='B_TOPSURF')
    esquina = ib.vertices.getByBoundingBox(xMin=30.0 - 1.0e-6, xMax=30.0 + 1.0e-6, yMin=10.0 - 1.0e-6, yMax=10.0 + 1.0e-6)
    a.Set(vertices=esquina, name='B_CORNER')

    m.StaticStep(name='Loading', previous='Initial')
    m.DisplacementBC(name='A_bot', createStepName='Initial', region=a.sets['A_BOT'], u1=SET, u2=SET)
    m.DisplacementBC(name='A_top', createStepName='Loading', region=a.sets['A_TOP'], u2=0.01)
    m.DisplacementBC(name='B_bot', createStepName='Initial', region=a.sets['B_BOT'], u1=SET, u2=SET)
    m.Pressure(name='B_p', createStepName='Loading', region=a.surfaces['B_TOPSURF'], magnitude=-10.0)
    m.ConcentratedForce(name='B_cf', createStepName='Loading', region=a.sets['B_CORNER'], cf1=5.0)
    m.DisplacementBC(name='B_corner', createStepName='Loading', region=a.sets['B_CORNER'], u2=0.002)

    # grieta XFEM en la pieza A, creada con las mismas llamadas que generate_crack; el dominio es solo A
    s = m.ConstrainedSketch(name='__profile__', sheetSize=10.0)
    s.Line(point1=(0.0, 5.03), point2=(3.2, 5.03))
    pc = m.Part(name='Crack', dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    pc.BaseWire(sketch=s)
    del m.sketches['__profile__']
    a.Instance(name='Crack-Instance', part=pc, dependent=ON)
    lugar = regionToolset.Region(edges=a.instances['Crack-Instance'].edges)
    try:
        dominio = regionToolset.Region(elements=a.instances['A-1'].elements)
        a.engineeringFeatures.XFEMCrack(name='Crack-1', crackDomain=dominio, crackLocation=lugar)
    except Exception as e:
        anota('    dominio por elementos rechazado (%s); se usa la cara de la pieza A' % str(e).strip()[:120])
        dominio = regionToolset.Region(faces=a.instances['A-1'].faces)
        a.engineeringFeatures.XFEMCrack(name='Crack-1', crackDomain=dominio, crackLocation=lugar)
    m.XFEMCrackGrowth(name='Int-1', createStepName='Initial', crackName='Crack-1')

    m.FieldOutputRequest(name='EC0', createStepName='Loading',
                         variables=('U', 'TF', 'NFORC', 'RF', 'CDISP', 'CSTRESS', 'CF', 'PHILSM'))
    m.FieldOutputRequest(name='XF', createStepName='Loading', variables=('PHILSM', 'PSILSM', 'STATUSXFEM'))
    return m


def avisos(job):
    """Lineas de error y aviso de los archivos del job."""
    out = []
    for ext in ('.dat', '.msg'):
        ruta = os.path.join(carpeta, job + ext)
        if not os.path.isfile(ruta):
            continue
        with open(ruta, 'r') as fh:
            lineas = fh.read().splitlines()
        i = 0
        while i < len(lineas):
            if '***ERROR' in lineas[i] or '***WARNING' in lineas[i]:
                bloque = [lineas[i].strip()]
                j = i + 1
                while j < len(lineas) and lineas[j].strip() and '***' not in lineas[j] and len(bloque) < 6:
                    bloque.append(lineas[j].strip())
                    j += 1
                out.append(ext + ': ' + ' '.join(bloque))
                i = j
            else:
                i += 1
    return out


def terminado(job):
    ruta = os.path.join(carpeta, job + '.sta')
    return os.path.isfile(ruta) and 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in open(ruta).read()


def lanzar(nombre, materiales_con_dano):
    anota('')
    anota('--- job %s: dano MAXPS en %s; dominio enriquecido = solo la pieza A (MatA)' % (nombre, list(materiales_con_dano)))
    t0 = time.time()
    try:
        construir(nombre, materiales_con_dano)
        mdb.Job(name=nombre, model=nombre, description='', type=ANALYSIS, atTime=None, waitMinutes=0, waitHours=0,
                queue=None, memory=90, memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True, explicitPrecision=SINGLE,
                nodalOutputPrecision=FULL, echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF,
                userSubroutine='', scratch='', multiprocessingMode=DEFAULT, numCpus=1)
        mdb.jobs[nombre].submit(consistencyChecking=OFF)
        mdb.jobs[nombre].waitForCompletion()
    except Exception as e:
        anota('excepcion al construir o lanzar:', type(e).__name__, str(e).strip()[:300])
    ok = terminado(nombre)
    anota('terminado correctamente segun el .sta:', ok, '| %.0f s' % (time.time() - t0))
    lista = avisos(nombre)
    anota('errores y avisos (%d):' % len(lista))
    for linea in lista[:14]:
        anota('   ', linea[:420])
    return ok


def nodos_del_conjunto(odb, nombre):
    """Claves (instancia, etiqueta) de un conjunto de nodos del ensamblaje."""
    claves = []
    ns = odb.rootAssembly.nodeSets[nombre]
    for bloque in ns.nodes:
        try:
            for n in bloque:
                claves.append((n.instanceName, n.label))
        except TypeError:
            claves.append((bloque.instanceName, bloque.label))
    return claves


def leer(nombre):
    """Resumen del resultado de un job."""
    r = {}
    odb = openOdb(os.path.join(carpeta, nombre + '.odb'), readOnly=True)
    try:
        paso = odb.steps['Loading']
        fr = paso.frames[-1]
        r['claves'] = list(fr.fieldOutputs.keys())
        for nombre_region, region in paso.historyRegions.items():
            if 'ALLSE' in region.historyOutputs.keys():
                r['ALLSE'] = region.historyOutputs['ALLSE'].data[-1][1]
        u, rf, cf = {}, {}, {}
        for v in fr.fieldOutputs['U'].values:
            if v.instance is not None:
                u[(v.instance.name, v.nodeLabel)] = np.array(v.dataDouble)
        for v in fr.fieldOutputs['RF'].values:
            if v.instance is not None:
                rf[(v.instance.name, v.nodeLabel)] = np.array(v.dataDouble)
        if 'CF' in r['claves']:
            for v in fr.fieldOutputs['CF'].values:
                if v.instance is not None:
                    cf[(v.instance.name, v.nodeLabel)] = np.array(v.dataDouble)
        nf = {}
        precision_nforc = None
        for comp, var in ((0, 'NFORC1'), (1, 'NFORC2')):
            for v in fr.fieldOutputs[var].values:
                if v.instance is None:
                    continue
                if precision_nforc is None:
                    precision_nforc = str(v.precision)
                clave = (v.instance.name, v.nodeLabel)
                nf.setdefault(clave, np.zeros(2))
                nf[clave][comp] += v.dataDouble
        r.update(u=u, rf=rf, cf=cf, nf=nf, precision_nforc=precision_nforc)
        r['conjuntos'] = dict((c, nodos_del_conjunto(odb, c)) for c in ('A_BOT', 'A_TOP', 'B_BOT', 'B_TOP', 'B_CORNER'))
        # estado de los elementos enriquecidos
        if 'STATUSXFEM' in r['claves']:
            inst = odb.rootAssembly.instances['A-1']
            xy = dict((n.label, (n.coordinates[0], n.coordinates[1])) for n in inst.nodes)
            centro = {}
            for e in inst.elements:
                pts = [xy[k] for k in e.connectivity]
                centro[e.label] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            estado = []
            for v in fr.fieldOutputs['STATUSXFEM'].values:
                if v.instance is not None and v.instance.name == 'A-1':
                    dato = v.dataDouble if str(v.precision) == 'DOUBLE_PRECISION' else v.data
                    estado.append((centro[v.elementLabel][0], centro[v.elementLabel][1], float(dato)))
            r['statusxfem'] = sorted(estado)
        for var in ('PHILSM', 'PSILSM'):
            if var in r['claves']:
                campo = {}
                for v in fr.fieldOutputs[var].values:
                    if v.instance is not None and v.instance.name == 'A-1':
                        dato = v.dataDouble if str(v.precision) == 'DOUBLE_PRECISION' else v.data
                        campo[v.nodeLabel] = float(dato)
                inst = odb.rootAssembly.instances['A-1']
                r[var] = dict(((round(n.coordinates[0], 6), round(n.coordinates[1], 6)), campo.get(n.label)) for n in inst.nodes)
    finally:
        odb.close()
    return r


completados = {}
for nombre, mats in (('mxambos', ('MatA', 'MatB')), ('mxsoloa', ('MatA',)), ('mxsolob', ('MatB',))):
    try:
        completados[nombre] = lanzar(nombre, mats)
    except Exception:
        completados[nombre] = False
        anota(traceback.format_exc())

datos = {}
for nombre, ok in completados.items():
    if ok:
        try:
            datos[nombre] = leer(nombre)
        except Exception:
            anota('lectura de', nombre, '-> EXCEPCION')
            anota(traceback.format_exc())

seccion('3a. Comparacion entre variantes')
for nombre in ('mxambos', 'mxsoloa', 'mxsolob'):
    if nombre in datos:
        d = datos[nombre]
        rf_a = sum(d['rf'][k][1] for k in d['conjuntos']['A_TOP'])
        anota('%-8s ALLSE = %r | suma RF2 en el borde superior de A = %.12g | precision de NFORC: %s' % (
            nombre, d['ALLSE'], rf_a, d['precision_nforc']))
    else:
        anota('%-8s sin resultado' % nombre)
if 'mxambos' in datos and 'mxsoloa' in datos:
    a_, b_ = datos['mxambos'], datos['mxsoloa']
    dif = max(float(np.max(np.abs(a_['u'][k] - b_['u'][k]))) for k in a_['u'])
    umax = max(float(np.max(np.abs(a_['u'][k]))) for k in a_['u'])
    anota('diferencia maxima de desplazamientos entre "ambos" y "solo A": %.3e (desplazamiento maximo %.3e)' % (dif, umax))

seccion('3b. Relacion de NFORC con las fuerzas exteriores (job mxambos, pieza B, sin grieta)')
if 'mxambos' in datos:
    d = datos['mxambos']
    anota('salidas de campo:', d['claves'])
    cero = np.zeros(2)
    esquina = d['conjuntos']['B_CORNER'][0]
    arriba = [k for k in d['conjuntos']['B_TOP'] if k != esquina]
    abajo = d['conjuntos']['B_BOT']
    s_nf = sum(d['nf'][k] for k in arriba)
    anota('nodos solo cargados (borde superior de B, %d nodos, presion de traccion 10 sobre 10 de largo):' % len(arriba))
    anota('    suma de -NFORC = (%.6f, %.6f) | carga de presion que les corresponde: (0, 95) ; suma de RF = (%.3e, %.3e)' % (
        -s_nf[0], -s_nf[1], sum(d['rf'][k][0] for k in arriba), sum(d['rf'][k][1] for k in arriba)))
    s_nf = sum(d['nf'][k] for k in abajo)
    s_rf = sum(d['rf'][k] for k in abajo)
    anota('nodos solo apoyados (borde inferior de B, %d nodos):' % len(abajo))
    anota('    suma de -NFORC = (%.6f, %.6f) | suma de RF = (%.6f, %.6f)' % (-s_nf[0], -s_nf[1], s_rf[0], s_rf[1]))
    nf, rf, cf = d['nf'][esquina], d['rf'][esquina], d['cf'].get(esquina, cero)
    anota('nodo con carga y desplazamiento impuesto a la vez (esquina de B: CF1 = 5, presion, U2 impuesto):')
    anota('    -NFORC = (%.6f, %.6f) | RF = (%.6f, %.6f) | CF = (%.6f, %.6f)' % (-nf[0], -nf[1], rf[0], rf[1], cf[0], cf[1]))
    anota('    fuerza exterior total en y = RF2 + carga de presion (5) = %.6f' % (rf[1] + 5.0))
    anota('    lo que calcula hoy el codigo en y: RF2 + (-NFORC2) = %.6f' % (rf[1] - nf[1]))

seccion('3c. Estado de los elementos enriquecidos (job mxambos; grieta de (0, 5.03) a (3.2, 5.03), malla de lado 1)')
if 'mxambos' in datos and 'statusxfem' in datos['mxambos']:
    d = datos['mxambos']
    fila = [(x, y, s) for (x, y, s) in d['statusxfem'] if abs(y - 5.5) < 0.01]
    anota('STATUSXFEM en la fila de elementos que corta la grieta (centro x: valor):')
    anota('   ', ', '.join('%.1f: %.3f' % (x, s) for (x, y, s) in fila))
    otros = [(x, y, s) for (x, y, s) in d['statusxfem'] if abs(y - 5.5) >= 0.01 and s != 0.0]
    anota('elementos fuera de esa fila con estado distinto de cero:', len(otros))
    for var in ('PHILSM', 'PSILSM'):
        if var in d:
            anota(var, 'en los nodos de y = 5 y de y = 6, x de 0 a 6:')
            for yy in (6.0, 5.0):
                anota('    y = %.0f: ' % yy + ', '.join('%s' % ('%.3f' % d[var][(float(x), yy)] if d[var].get((float(x), yy)) is not None else 'None') for x in range(0, 7)))
else:
    anota('sin datos de STATUSXFEM')

anota('')
anota('FIN')
fichero_salida.close()
