# 01. Troubleshooting and FAQ

Navigation: [Wiki Home](../index.md) > [05. FAQ and Development](01-troubleshooting-faq.md) > Troubleshooting and FAQ

================================================================================
1. FREQUENTLY ASKED QUESTIONS AND DIAGNOSTICS
================================================================================

1.1. Lock File Error (.lck)
--------------------------------------------------------------------------------
Symptom:
Abaqus halts reporting that the output database or job cannot be opened because a `.lck` file already exists in the output directory.

Cause:
If a previous simulation was interrupted abruptly (Ctrl+C, syntax error, or crash), Abaqus leaves a `.lck` lock file that prevents concurrent file access.

Solution:
First confirm that no Abaqus job or session is using the ODB. Only if the lock is stale after an interruption, close the relevant sessions and remove the specific `.lck` file before retrying.

1.2. Multiplier t_SC Returns 'inf'
--------------------------------------------------------------------------------
Symptom:
The stress criterion, and therefore the coupled criterion, returns `inf`.

Causes and fixes:
- `evaluate_stress_criterion` returns `inf` when `min(snn) <= 0`: at least one point of the candidate path is not in tension. If the whole path is in compression, no tensile stress exists to drive a Mode I crack; check the loading directions in your `.inp` file and the orientation of the path. If the path starts in tension near the notch but penetrates into a compressive region, that length cannot initiate under the pointwise criterion; restrict the search upper bound so the candidate crack stays within the tensile zone.
- `inf` is also returned if Abaqus cannot extract the stresses along the path (`VisError`), for example when the path lies outside the model.
- Earlier versions divided by a negative `min(snn)` in the second case and returned a negative factor.

1.3. Uncracked Model Recomputed After Modifying the .inp File
--------------------------------------------------------------------------------
Behavior:
FFMcracking stores a SHA-256 fingerprint of the `.inp` file contents and the load step name in `<jobName>-without.key`, next to `<jobName>-without.odb` in `outRoute`. The uncracked ODB is reused only if the stored fingerprint matches. After a change to the mesh, geometry, loads or step name, the previous `-without` files are deleted and the uncracked job is solved again.

Notes:
- The fingerprint is written only after the uncracked job completes, which is read from `THE ANALYSIS HAS COMPLETED SUCCESSFULLY` in the `.sta` file. An ODB without a matching `.key` file, such as one produced by an earlier version or by an aborted job, is recomputed.
- The fingerprint covers the `.inp` file itself. Files included through `*INCLUDE` are not hashed; clean `compFiles/` after modifying them.

1.4. Numerical Sensitivity in Betti RE Evaluation
--------------------------------------------------------------------------------
Symptom:
For extremely short crack lengths (l < 0.05 mm), RE or t_EC exhibits oscillations or unexpected signs.

Cause:
Reciprocal work RE computes differences between cracked and uncracked boundary reactions and displacements. For tiny cracks, both states are nearly identical and subtraction loses numerical precision.

Solution:
- Ensure minimum search bounds (L_min) are at least as large as one element size at the crack root.
- Study mesh and numerical-precision sensitivity and check the solver configuration for the case. The current code requests `nodalOutputPrecision=FULL`, which does not by itself set solver precision.

1.5. CAE Viewport or Session Collisions
--------------------------------------------------------------------------------
Symptom:
Errors invoking `session.Path` or `session.viewports` indicating elements already exist or are unavailable.

Cause:
Interactive session crashes may leave orphaned objects in Abaqus GUI session memory.

Solution:
A new Abaqus session, including a `abaqus cae noGUI=...` run, can help isolate residual session objects. Also check that files are not open in another session.

================================================================================
Navigation: [Previous: Example 2](../04-guides-and-examples/03-example-2-length-optimization.md) | [Wiki Home](../index.md) | [Next: Developer Guide](02-development-and-extensions.md)
================================================================================
