# -*- coding: utf-8 -*-
"""Unit tests for the helpers of src/FFMcracking.py that do not need an Abaqus solver.

The Abaqus modules are replaced by empty stubs, so the tests run with the Python
embedded in Abaqus (which provides numpy) and without a license:

    abaqus python -m unittest discover -s test -v
"""

import os
import shutil
import sys
import tempfile
import types
import unittest

# The solver module starts with wildcard imports of the Abaqus modules
for _name in ('abaqus', 'abaqusConstants', 'odbAccess', 'caeModules'):
    sys.modules.setdefault(_name, types.ModuleType(_name))
# Symbolic constants used by generate_crack
for _name in ('STANDALONE', 'TWO_D_PLANAR', 'DEFORMABLE_BODY', 'ON', 'OFF'):
    setattr(sys.modules['abaqusConstants'], _name, _name)

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

from src import FFMcracking as FFM


def _model(sigmac=70.0, Gc1=0.4):
    material = FFM.FFM_Material(sigmac=sigmac, tauc=0.0, Gc1=Gc1, Gc2=0.0)
    return FFM.FFM_InputModel('in', 'model.inp', 'Loading', 'out', material)


class StressCriterionTest(unittest.TestCase):

    def evaluate(self, snn):
        import numpy as np
        return FFM.evaluate_stress_criterion(None, np.array(snn), None, _model())

    def test_tensile_path_uses_minimum_stress(self):
        self.assertAlmostEqual(self.evaluate([140.0, 100.0, 35.0]), 2.0)

    def test_path_entering_compression_cannot_initiate(self):
        # Before the fix this returned 70/(-10) = -7
        self.assertEqual(self.evaluate([140.0, 20.0, -10.0]), float('inf'))

    def test_path_reaching_zero_stress_cannot_initiate(self):
        self.assertEqual(self.evaluate([140.0, 0.0]), float('inf'))

    def test_compressive_path_cannot_initiate(self):
        self.assertEqual(self.evaluate([-5.0, -20.0]), float('inf'))

    def test_failed_extraction_returns_infinity(self):
        # extractStressesBetween2points returns this array after a VisError
        self.assertEqual(self.evaluate([[0.0, 0.0], [0.0, 0.0]]), float('inf'))


class _Anything(object):
    """Accepts any attribute access, call or item access used by the CAE scripting API."""

    def __getattr__(self, name):
        return _Anything()

    def __call__(self, *args, **kwargs):
        return _Anything()

    def __getitem__(self, key):
        return _Anything()

    def __delitem__(self, key):
        pass


class _ElementArray(list):
    """Stands for MeshElementArray: Region() only accepts the array type, not a plain list."""

    def __add__(self, other):
        return _ElementArray(list(self) + list(other))


class _Instance(object):
    def __init__(self, elements, edges=()):
        self.elements = _ElementArray(elements)
        self.edges = list(edges)


class _Assembly(_Anything):
    def __init__(self, instances):
        self.instances = instances

    def Instance(self, name, part, dependent):
        # The crack wire must stay out of the enriched domain
        self.instances[name] = _Instance(['wire'], ['edge'])


class _Model(_Anything):
    def __init__(self, instances):
        self.rootAssembly = _Assembly(instances)


class _RegionToolset(object):
    def __init__(self):
        self.calls = []

    def Region(self, **kwargs):
        if 'elements' in kwargs and not isinstance(kwargs['elements'], _ElementArray):
            raise TypeError('elements; found {}, expecting MeshSequence'.format(
                type(kwargs['elements']).__name__))
        self.calls.append(kwargs)
        return kwargs


class GenerateCrackTest(unittest.TestCase):

    def test_domain_contains_elements_of_all_instances(self):
        # Before the fix only the elements of the last instance were enriched
        model = _Model({
            'Plate-1': _Instance(['p1', 'p2']),
            'Plate-2': _Instance(['q1', 'q2', 'q3']),
        })
        regionToolset = _RegionToolset()

        crack = FFM.FFM_Crack([(1.0, 0.0, 0.0), (4.5, 0.0, 0.0)])
        FFM.generate_crack(crack, model, _Anything(), regionToolset)

        self.assertEqual(sorted(regionToolset.calls[0]['elements']),
                         ['p1', 'p2', 'q1', 'q2', 'q3'])
        self.assertEqual(regionToolset.calls[1], {'edges': ['edge']})


class UncrackedCacheTest(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.inp = os.path.join(self.directory, 'model.inp')
        self.write_inp('*Boundary\nSet-3, 2, 2, 0.01\n')
        self.odb = os.path.join(self.directory, 'model-EC-without.odb')
        self.key = os.path.join(self.directory, 'model-EC-without.key')

    def tearDown(self):
        shutil.rmtree(self.directory)

    def write_inp(self, text):
        with open(self.inp, 'w') as f:
            f.write(text)

    def store(self, key):
        open(self.odb, 'w').close()
        with open(self.key, 'w') as f:
            f.write(key)

    def test_key_is_reproducible(self):
        self.assertEqual(FFM.uncracked_job_key(self.inp, 'Loading'),
                         FFM.uncracked_job_key(self.inp, 'Loading'))

    def test_matching_results_are_reused(self):
        key = FFM.uncracked_job_key(self.inp, 'Loading')
        self.store(key)
        self.assertTrue(FFM.is_uncracked_job_valid(self.odb, self.key, key))

    def test_changed_input_invalidates_results(self):
        self.store(FFM.uncracked_job_key(self.inp, 'Loading'))
        self.write_inp('*Boundary\nSet-3, 2, 2, 0.02\n')
        key = FFM.uncracked_job_key(self.inp, 'Loading')
        self.assertFalse(FFM.is_uncracked_job_valid(self.odb, self.key, key))

    def test_changed_step_invalidates_results(self):
        self.store(FFM.uncracked_job_key(self.inp, 'Loading'))
        key = FFM.uncracked_job_key(self.inp, 'Loading-2')
        self.assertFalse(FFM.is_uncracked_job_valid(self.odb, self.key, key))

    def test_results_without_key_are_not_reused(self):
        # ODBs created before the fingerprint existed are recomputed once
        open(self.odb, 'w').close()
        key = FFM.uncracked_job_key(self.inp, 'Loading')
        self.assertFalse(FFM.is_uncracked_job_valid(self.odb, self.key, key))

    def test_key_without_results_is_not_reused(self):
        key = FFM.uncracked_job_key(self.inp, 'Loading')
        with open(self.key, 'w') as f:
            f.write(key)
        self.assertFalse(FFM.is_uncracked_job_valid(self.odb, self.key, key))

    def test_completed_job_is_detected_from_status_file(self):
        sta = os.path.join(self.directory, 'model-EC-without.sta')
        self.assertFalse(FFM.job_completed(sta))
        with open(sta, 'w') as f:
            f.write(' STEP  INC ATT SEVERE EQUIL TOTAL\n')
        self.assertFalse(FFM.job_completed(sta))
        with open(sta, 'a') as f:
            f.write(' THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n')
        self.assertTrue(FFM.job_completed(sta))


class RemoveFilesTest(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        for name in ('m-EC-with.odb', 'm-EC-with.sta', 'm-EC-without.odb'):
            open(os.path.join(self.directory, name), 'w').close()
        os.mkdir(os.path.join(self.directory, 'old-with.results'))

    def tearDown(self):
        shutil.rmtree(self.directory)

    def test_directory_without_trailing_separator(self):
        FFM.remove_files(self.directory, 'with.')
        self.assertEqual(sorted(os.listdir(self.directory)),
                         ['m-EC-without.odb', 'old-with.results'])

    def test_directory_with_trailing_separator(self):
        FFM.remove_files(self.directory + '/', 'without.')
        self.assertEqual(sorted(os.listdir(self.directory)),
                         ['m-EC-with.odb', 'm-EC-with.sta', 'old-with.results'])


if __name__ == '__main__':
    unittest.main()
