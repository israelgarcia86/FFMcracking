# 03. XFEM Modeling and EC

Navigation: [Wiki Home](../index.md) > [03. Modules](01-module-ffmcracking.md) > XFEM Modeling and EC

================================================================================
1. ROLE OF XFEM IN THE FRAMEWORK
================================================================================

To calculate potential energy release (-Delta Pi), the elastic response of the body after crack initiation must be determined.

Conventional finite element methods require conformal remeshing for each candidate crack length. FFMcracking uses the Extended Finite Element Method (XFEM) to represent the crack without a mesh conforming to its faces.

Through Partition of Unity, XFEM enriches nodal degrees of freedom in elements cut by the crack:
- Heaviside jump functions: represent discontinuous displacement jumps across crack faces.
- Asymptotic tip functions: capture the elasto-static singularity at the crack tip.

Conceptual role of XFEM:
The code sets high damage initiation and evolution thresholds (`maxsigma = 5000e10 * sigmac`). The intent is for the predefined crack to act as a discontinuity during the analysis, while the coupled criterion is evaluated in post-processing. This approximation, including crack-face tractions and the absence of damage, must be checked for the model and loads used.

================================================================================
2. CRACK INSERTION: generate_crack
================================================================================

Signature:
  `generate_crack(crackObject, modelObject, session, regionToolset)`

Operations in Abaqus CAE:
1. `ConstrainedSketch`: Draws 2D straight segment between `point1` and `point2`.
2. `BaseWire`: Creates a 1D deformable wire part representing the crack.
3. Assembly Instance: Instantiates `Crack-Instance` in `rootAssembly`.
4. Enriched Domain (`crackDomain`): Selects mesh elements to receive XFEM enrichment.
5. Engineering Feature: Calls `a.engineeringFeatures.XFEMCrack(name='Crack-1', crackDomain=crackDomain, crackLocation=crackLocation)`.

Multi-instance note:
`crackDomain` accumulates the elements of every instance that existed before the crack wire was added (`elements1`). `regionToolset.Region` only accepts a `MeshElementArray`, not a Python list, so the arrays of the instances are concatenated with `+`. Earlier versions used only the elements of the last iterated instance (`e1`), which left the other instances of a multi-instance assembly without enrichment.

================================================================================
3. BETTI'S RECIPROCAL WORK THEOREM AND RE
================================================================================

The term RE represents released elastic energy under unit applied load:
  RE = -Delta Pi(1)

3.1. Mathematical Foundation
--------------------------------------------------------------------------------
In linear elastic bodies, incremental potential energy variation between uncracked state 1 and cracked state 2 can be formulated via Betti's Reciprocal Work boundary integral (Garcia, 2014, chap. 3):

  RE = 0.5 * integral_{boundary} [ u_i^(2) * T_i^(1) - u_i^(1) * T_i^(2) ] dS

where u denotes displacement and T denotes surface traction.

Because tractions vanish on traction-free boundaries (T = 0), and internal equilibrium holds everywhere, the boundary integral vanishes everywhere except at nodes with applied boundary conditions (prescribed displacements or reaction forces).

3.2. Nodal Implementation: evaluate_RE
--------------------------------------------------------------------------------
The function `extractDespForcefromNodes()` reads nodal displacements (U) and reaction forces (RF / NFORC) at boundary condition nodes from both ODB files.

Then `evaluate_RE()` evaluates discretely:

  RE = 0.5 * sum_{i in BCs} [ Ux2(i)*Fx1(i) + Uy2(i)*Fy1(i) - Ux1(i)*Fx2(i) - Uy1(i)*Fy2(i) ]

Computational benefits:
- Eliminates integrating strain energy density across thousands of mesh elements.
- Execution is instantaneous (operates on boundary nodes only).
- Yields high accuracy governed only by global mesh resolution.

Numerical sensitivity:
For very short cracks (l << lc), displacements and forces between states 1 and 2 are almost identical. RE is obtained from subtracting nearly equal numbers, so the stored nodal results must keep full precision. The job option `explicitPrecision` (including `DOUBLE_PLUS_PACK`) applies only to Abaqus/Explicit, not to Abaqus/Standard. What controls the stored precision here is `nodalOutputPrecision=FULL` in both jobs, under which Abaqus/Standard writes nodal and element field outputs (`U`, `RF`, `TF`, `NFORC1`, `NFORC2`, `S`) in double precision (history outputs remain single precision). In `extractDespForcefromNodes`, `U` and `RF` are read from `dataDouble`, while `NFORC1` and `NFORC2` are still read via `.data` (a known limitation for models with applied loads, tracked in issue #17).

================================================================================
4. DISSIPATED ENERGY AND t_EC FACTOR
================================================================================

4.1. Dissipated Energy: evaluate_DE
--------------------------------------------------------------------------------
The function `evaluate_DE(crackObject, Gc1, ...)` calculates the energy cost of opening the new fracture surface:

  DE = Gc1 * effective_length

An inspection path sampled along results fields verifies geometric extent within the physical boundary.

4.2. Energy Criterion Critical Factor
--------------------------------------------------------------------------------
With DE and RE determined:

  t_EC = sqrt(DE / |RE|) = sqrt((Gc1 * effective_length) / |RE|)

================================================================================
Navigation: [Previous: Stress Extraction](02-stress-extraction.md) | [Wiki Home](../index.md) | [Next: Optimization Module](04-optimization-module.md)
================================================================================
