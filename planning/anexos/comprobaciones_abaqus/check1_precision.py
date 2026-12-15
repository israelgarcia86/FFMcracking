# -*- coding: utf-8 -*-
"""Comprobacion 1 del 7 de diciembre de 2026 (Anexo B): precision con la que Abaqus guarda U, RF, NFORC y S.

Uso, desde esta carpeta:
    1. Copiar aqui los dos ODB del ejemplo 1 (samples/sample1_OpenHoleCrackFixed/compFiles) con los
       nombres intacto.odb (el -EC-without) y grieta.odb (el -EC-with). Se trabaja sobre copias.
    2. abaqus python check1_precision.py
Abre las copias en modo solo lectura. No resuelve nada.
"""
from __future__ import print_function
import os
import sys
import traceback

from odbAccess import openOdb, isUpgradeRequiredForOdb

AQUI = os.path.dirname(os.path.abspath(__file__))
STEP = 'Loading'


def lck(path):
    return os.path.exists(os.path.splitext(path)[0] + '.lck')


def revisar(nombre):
    path = os.path.join(AQUI, nombre)
    print('=' * 70)
    print('ODB:', nombre, ' tamano:', os.path.getsize(path))
    print('requiere actualizacion:', isUpgradeRequiredForOdb(upgradeRequiredOdbPath=path))
    print('.lck antes de abrir:', lck(path))
    odb = openOdb(path, readOnly=True)
    try:
        print('.lck con el ODB abierto en solo lectura:', lck(path))
        try:
            print('version de Abaqus que lo escribio:', odb.jobData.version, '| precision del job:', odb.jobData.precision)
        except Exception as e:
            print('jobData no disponible:', e)
        step = odb.steps[STEP]
        frame = step.frames[-1]
        print('frames en', STEP, ':', len(step.frames))
        claves = list(frame.fieldOutputs.keys())
        print('salidas de campo:', claves)
        for var in ('U', 'RF', 'CF', 'TF', 'NFORC1', 'NFORC2', 'S', 'PHILSM', 'PSILSM', 'STATUSXFEM'):
            if var not in claves:
                print('  %-10s no esta en el ODB' % var)
                continue
            fo = frame.fieldOutputs[var]
            pos = [str(loc.position) for loc in fo.locations]
            v = fo.values[0]
            linea = '  %-10s posicion=%s  precision=%s' % (var, ','.join(pos), v.precision)
            for attr in ('data', 'dataDouble'):
                try:
                    val = getattr(v, attr)
                    linea += '  | %s -> %r' % (attr, val)
                except Exception as e:
                    linea += '  | %s -> EXCEPCION %s: %s' % (attr, type(e).__name__, str(e).strip()[:70])
            print(linea)
        # historia: energia de deformacion
        try:
            for nombre_region, region in step.historyRegions.items():
                if 'ALLSE' in region.historyOutputs.keys():
                    datos = region.historyOutputs['ALLSE'].data
                    print('  ALLSE en', nombre_region, ': ultimo valor =', repr(datos[-1][1]), ' (', len(datos), 'puntos )')
        except Exception as e:
            print('  historia no disponible:', e)
    finally:
        odb.close()
    print('.lck tras cerrar:', lck(path))


for nombre in ('intacto.odb', 'grieta.odb'):
    try:
        revisar(nombre)
    except Exception:
        traceback.print_exc()
sys.stdout.flush()
