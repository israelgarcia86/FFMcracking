# Tests

`test_ffmcracking.py` checks the helpers of `src/FFMcracking.py` that do not need a solver:

- `evaluate_stress_criterion` returns `sigmac / min(snn)` only when the whole path is in tension, and `inf` otherwise.
- `generate_crack` builds the XFEM domain from the elements of every instance in the assembly.
- `uncracked_job_key` and `is_uncracked_job_valid` reuse the uncracked ODB only for the same `.inp` contents and load step, and `job_completed` reads the completion message from the `.sta` file.
- `remove_files` accepts directories with or without a trailing separator.

The Abaqus modules are replaced by stubs, so no license is needed. Run the tests from the repository root with the Python embedded in Abaqus, which provides `numpy`:

```text
abaqus python -m unittest discover -s test -v
```

The end-to-end check is running both examples in Abaqus, as described in their README files.
