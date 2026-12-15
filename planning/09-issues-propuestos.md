# 09. Issues propuestos

[← Índice del plan](README.md) · Anterior: [08 Cronograma](08-cronograma-hitos-y-riesgos.md) · Siguiente: [10 Referencias →](10-referencias.md)

Borradores para llevar la discusión con Israel a GitHub, como él pidió. **Los issues y comentarios se publicaron en GitHub el 2026-12-10 (`#17`–`#21` y comentarios en `#5`, `#6`, `#7`, `#9`, `#10`, `#12`); el PR del borrador 1 (`#22`) ya está abierto desde `fix/core-robustness-f0-t1` hacia `main` cerrando `#18`.** Están en inglés porque los issues del repositorio lo están; se pueden publicar en español si se prefiere. Los issues nuevos siguen las plantillas *Bug Report* y *Feature Request* del repositorio.

## Qué hacer con cada uno

| # | Borrador | Acción | Fase | Decisiones que busca | GitHub |
|---|---|---|---|---|---|
| 1 | Recuperar los arreglos de robustez | Pull request a `main` desde `fix/core-robustness-f0-t1` | 0 | — | [#22](https://github.com/israelgarcia86/FFMcracking/pull/22) (`Closes #18`) |
| 2 | Estrategia de optimización seleccionable | Issue nuevo (`enhancement`) | 1 | D1, D2, D3 | [#19](https://github.com/israelgarcia86/FFMcracking/issues/19) |
| 3 | Generalizar la grieta y los criterios | Issue nuevo (`enhancement`) | 2 | D4, D7 | [#20](https://github.com/israelgarcia86/FFMcracking/issues/20) |
| 4 | Crecimiento tras la iniciación | Comentario en el issue #5 | 3 | D5 | [#5](https://github.com/israelgarcia86/FFMcracking/issues/5#issuecomment-7587543828) |
| 5 | Predecir la trayectoria | Issue nuevo (`enhancement`) | 4 | D6 | [#21](https://github.com/israelgarcia86/FFMcracking/issues/21) |
| 6 | Notas breves | Comentarios en #6, #7, #9, #10 y #12 | — | — | `#12`, `#9`, `#7`, `#6`, `#10` |
| 7 | Nodos de contorno por instancia y etiqueta, y lectura de `NFORC` | Issue nuevo (`bug`); después, pull request | 0 | — | [#17](https://github.com/israelgarcia86/FFMcracking/issues/17) |
| 8 | Defectos de robustez del núcleo (`F0-T1`) | Issue nuevo (`bug`); lo cierra el PR #1 | 0 | — | [#18](https://github.com/israelgarcia86/FFMcracking/issues/18) |

Orden sugerido: el 1, el 2 y el 7 ya; el 3 y el 4 al cerrar el hito H2; el 5 cuando F4-T1 haya dicho qué vía es posible.

Antes de publicar: revisar las cifras contra el estado del repositorio ese día y adjuntar las figuras que se citan.

---

## 1. Pull request: recuperar los arreglos de robustez (F0-T1)

Los arreglos se retiraron de `visualizacion` el 4 de diciembre y hoy no están en GitHub. Antes de abrir el pull request hay que volver a publicarlos en la rama que Manuel decida. Como `src/` no ha cambiado en `main` desde entonces, basta traer el commit con `git cherry-pick` a una rama nueva creada desde `main`, y la validación del día 4 sigue valiendo como antecedente. Aun así, antes de abrir el pull request se lanzan las pruebas unitarias, los ejemplos 1 y 2 en copias limpias (con las longitudes registradas o estado RNG en el 2) y la comprobación N4 de proporcionalidad en ambas ramas (`t_SC`, `t_EC`, `RE`, `DE`) con carga doble sobre la rama recuperada, y se sustituye `<result>` por la salida real ([02b](02b-fase0-correcciones.md), apartado 4.6). Antes, conviene protegerlo con una etiqueta local. El texto vale si se recupera el commit `66ec51b` tal cual; si los cambios se rehacen, hay que repetir la validación y actualizar las cifras.

Sigue la plantilla de pull request del repositorio. Las casillas se marcan al lanzar las pruebas.

```markdown
## Summary of the Pull Request

Fixes four of the known defects listed in section 6 of AGENTS.md and adds unit
tests that run without a solver:

- the stress criterion returned a negative factor for paths entering compression;
- the XFEM enriched domain only contained the elements of the last instance;
- the uncracked ODB was reused by file name, even after the input deck changed;
- paths were built by string concatenation and needed a trailing separator.

## References

Follow-up of #16. Covers #18.

## PR Checklist
* [x] Closes #18
* [x] Tests added/passed
* [x] Documentation updated
* [ ] Schema updated.
* [ ] I've discussed this with core contributors already.

## Detailed Description of the Pull Request / Additional comments

- `evaluate_stress_criterion` requires `min(snn) > 0` along the whole path and
  returns `inf` otherwise.
- `generate_crack` builds the enriched domain from the elements of every instance.
- The uncracked job is fingerprinted with a SHA-256 hash of the `.inp` contents
  and the step name, stored in `<job>-without.key`. The key is written only after
  the uncracked job's `.sta` reports successful completion. On reuse, the code
  checks that the ODB exists and the saved key matches; it does not recheck the
  `.sta` (and the completion phrase is searched anywhere in `.sta`).
- Paths use `os.path.join`.
- New `test/test_ffmcracking.py`; README, AGENTS.md and both wiki languages updated.
- AGENTS.md and both wiki XFEM pages must not assert universally that
  Abaqus/Standard always solves in double precision, and no longer recommend
  `DOUBLE_PLUS_PACK` (the Abaqus documentation describes `explicitPrecision` for
  Abaqus/Explicit). What matters for RE is already in place:
  `nodalOutputPrecision=FULL` and reading `U` and `RF` from `dataDouble`.

Known limitations, not addressed here:

- boundary nodes are still identified by label only, so RE is not yet reliable
  for multi-instance models, and NFORC is still read with `.data`, which fails
  for models with applied loads (see #17);
- files pulled in through `*INCLUDE` are not hashed, and neither are the output
  requests that the code itself adds to the model;
- the input and output folders must be absolute paths: the working directory
  is changed before they are joined (both samples pass absolute paths);
- the cracked job is not checked for completion before its ODB is read, and the
  uncracked ODB is opened even if its job failed;
- every instance of the assembly is enriched, which is wrong for an assembly
  with a rigid body or a part that must not crack;
- the stress criterion returns `inf` both for a compressed path and for a failed
  stress read, without telling them apart (an all-`+inf` stress profile gives
  factor 0, and the legacy Bayesian optimizer still receives non-finite factors
  (`inf`) unfiltered);
- the model name is the file name minus four characters.

None of them is reached by the two samples.

## Validation Steps Performed

Abaqus 2024, noGUI, clean copies of both samples (2026-12-04):

- Example 1 returned 3.9020145683789984, identical to the reference. A second
  run reused the uncracked ODB. After changing U2 from 0.01 to 0.02 the uncracked
  job was solved again and the factor was 1.9510072841894992.
- Example 2 completed 15 evaluations with a single uncracked solve and returned
  3.768753961923839 at L = 2.178787878787879.
- Re-run on recovered branch `fix/core-robustness-f0-t1` (Abaqus 2024, noGUI, clean copies under `samples/`, 2026-12-10):
  - Example 1 (L = 3.5) + doubled-load N4 proportionality on both branches
    (t_SC, t_EC, RE, DE):
    - `U2 = 0.01`: `t_CC = 3.9020145683789984`, `t_SC = 3.9020145683789984`,
      `t_EC = 3.27549655527813`, `RE = 0.130488782638816`, `DE = 1.3999981880188`
      (`ALLSE_wo = 0.864692091941833`, `ALLSE_w = 0.734193801879883`,
      `ALLAE_wo = 4.92260143758472e-09`, `ALLAE_w = 9.49873628997011e-06`).
    - After changing `U2` to `0.02` in `.inp`, the SHA-256 key changed and the
      uncracked job re-solved: `t_CC = 1.9510072841894992`,
      `t_SC = 1.9510072841894992`, `t_EC = 1.63774827763907`,
      `RE = 0.521955130555262`, `DE = 1.3999981880188`
      (`ALLSE_wo = 3.45876836776733`, `ALLSE_w = 2.93677520751953`,
      `ALLAE_wo = 1.96904057503389e-08`, `ALLAE_w = 3.79949451598804e-05`).
    - Exact ratios (`U2=0.02 / U2=0.01`): `t_CC = 0.5`, `t_SC = 0.5`,
      `t_EC = 0.5`, `RE = 4`, `DE = 1`.
    - Exported `crack-s22.png` and `crack-opening-s22.png`.
  - Example 2 (15 evaluations, 13 distinct lengths): returned
    `3.7600172775626506` at `L = 2.1292929292929297` in 824.98 s (~51.5 s/solve),
    exporting `crack-s22.png`, `crack-opening-s22.png`, and `length-optimization.png`.
    - `xtrain = [3.07821333047174, 3.16398546785043, 3.06089974982045, 3.24419568067227, 2.06295647927757, 0.1, 5.0, 4.307070707070707, 1.7333333333333336, 2.1292929292929297, 0.990909090909091, 2.07979797979798, 2.07979797979798, 4.703030303030303, 2.07979797979798]`
    - `ytrain = [3.8744796527890166, 3.88081816172684, 3.8730555129908257, 3.88623442468627, 3.76075885752604, 7.94905205958803, 3.958615711558611, 3.9375931754404694, 3.94848316486183, 3.7600172775626506, 4.37704361848247, 3.77607813422999, 3.77607813422999, 3.950169953437709, 3.77607813422999]`
- A script with two meshed instances confirmed that both are enriched.
- Unit tests:
  - `abaqus python -m unittest discover -s test -v`: `Ran 15 tests in 0.231s`, `OK`.
  - `python -m unittest discover -s test -v`: `Ran 15 tests in 1.446s`, `OK`.
```

---

## 2. Issue nuevo: estrategia de optimización seleccionable (Fase 1)

**Título:** `Selectable optimization strategy, keeping the current Bayesian optimizer as fallback`

```markdown
# Feature Request

**Is your feature request related to a problem?**

The crack-length optimization of example 2 works, but:

- It is not reproducible. Two Abaqus 2024 runs with the same input returned
  3.74112289746173 at L = 2.0303 and 3.7688 at L = 2.1788 (0.7 % apart in load,
  7 % in length). The second one is therefore at least 0.738 % above the minimum.
- It has no stop criterion (#9) and always spends 15 cracked-model analyses.
  In the first run 4 of the 15 lengths were repeats.
- A rough semi-analytical model of the sample (Kirsch stresses, Newman's
  tabulated stress intensity factors, finite width, displacement control) puts
  the minimum at t = 3.753, l = 2.02. At equal length its t_CC is within
  0.35–0.40 % of Abaqus across the three recorded lengths, with the stress branch
  directly confirmed at L = 3.5. Compared with it, both runs seem to sit on the
  stress branch, the first one just past the crossing. This is only a hypothesis,
  because the runs did not keep t_SC and t_EC separately, but neither run is
  confirmed as the minimum.
- Example 1 (L = 3.5) is governed by stress, and this one is confirmed: t_SC read
  from its ODB is exactly the reported 3.9020145683789984, while the strain-energy
  difference (ALLSE) gives t_EC = 3.2754. So the reference value of example 1
  checks the stress extraction, not the energy.

**Describe the solution you'd like:**

1. A configuration module, `src/modConfig.py`, with upper-case flags and a small
   `FFMConfig` class that validates them. One flag, `OPTIMIZER`, selects the
   strategy; `OPTIMIZER_FALLBACK` names the strategy used when a result field
   explicitly recommends fallback (budget exhausted before completing the search,
   or strategy not applicable — not merely `not converged`).
2. A single entry point, `modOptimization.minimize_cc(objective, bounds, config)`.
   `bayesian_optimization` is not modified: it becomes the `'bayesian'` strategy
   and the fallback.
3. A new 1D strategy, `'crossing'`, that uses the structure of the problem:
   - t_SC is known for every length from the uncracked analysis and, with the
     pointwise criterion, never decreases along a fixed path;
   - if t_SC(l0) >= t_EC(l0), no longer crack can do better, so everything to
     the right of such a point is discarded;
   - the crossing is the root of h(l) = ln t_SC - ln t_EC, bracketed and refined
     with Brent's method; if t_EC has a valley left of the crossing, the valley
     is refined too and the lower of the two is returned;
   - t_SC at the left end of the bracket is a lower bound of the minimum to
     the right of that point, which gives a stop criterion in terms of the
     load error. Points further left are covered by the scan, not by the bound.
     If RE never decreases with length, as it should, every cell between two
     evaluated lengths has a lower bound too, and the gap on the left can be
     closed at the cost of more analyses (optional).
   On the smooth semi-analytical model this needs 8 cracked-model evaluations
   (7 for standalone Brent). Without a noise margin, on a staircase energy model
   it uses 10 evaluations, and on a sawtooth energy model (5 step sizes from 0.03
   to 0.07) it uses 12 to 30 evaluations (1 of the 5 cases exhausts the
   30-evaluation budget) and returns loads 0.30 to 0.74 % below the smooth
   minimum. With a local noise margin of 0.02 on the sawtooth (sensitivity test,
   not a global envelope), it stops early at the first uncertain point in 7 to 10
   evaluations (6.6 to 7.8 % gap) or narrows both edges of the noise band in 18
   to 22 evaluations (1.2 to 1.6 % gap). It is deterministic and returns a
   bracket. It has not been run in Abaqus yet.
4. An evaluation cache and a JSON trace, so that no length is solved twice and
   optimizers can be tested offline by replaying a recorded run.
5. Before all this, a dense sweep of t_EC(l) in Abaqus to measure how smooth the
   objective really is. Tolerances and the gradient study depend on it. In a toy
   XFEM model the status output marks the element containing the tip as fully
   cracked, while the dissipated energy uses the nominal length. That output is
   an indicator, not a measurement of the length the model represents. If the
   sample does behave that way, t_EC is a sawtooth in l and its minimum is
   biased low; the sweep has to confirm or discard this with RE and the crack
   opening. The sweep also gives the reference to judge any
   optimizer: the lowest t_CC observed over the whole interval, which is the
   crossing only if t_EC has no valley to its left. Analyses would be compared
   under equal conditions: the reference run made 15 requests on 11 distinct
   lengths, so a cache alone already saves 4.

About gradients: dRE/dl is the energy release rate G at the tip, so the physics
does provide a derivative. As far as I can tell from the Abaqus documentation,
contour integrals with XFEM are only available for 3D stationary cracks, so in
our 2D model G would have to come from differences of RE or from the XFEM/VCCT
output ENRRTXFEM. I propose to study this and to use it only if it agrees with
the measured slope.

**Describe alternatives you've considered.**

- Golden-section search on t_CC: robust, but ignores the structure (15 evaluations).
- Applying a gradient method directly to t_CC: the optimum is usually at the kink.
- Improving the Bayesian optimizer instead (model only the energy, exact expected
  improvement with t_SC known, seed, stop criterion). Proposed as a later,
  separate strategy; it would also close #9.
- Sequential node release on a conforming mesh, which gives the whole curve from
  one mesh but needs the path on element edges.

## Additional Context

Questions:

Design

1. Default value of `OPTIMIZER`. Proposal: keep `'bayesian'` until the new
   strategy passes the Abaqus checks, then switch and leave `'bayesian'` as fallback.
2. Is `src/modConfig.py`, with upper-case flags and a small validating class, the
   form you want for the configuration, or do you prefer another name or layout?
3. May `Compute_crit_factor_FFM` take three optional keyword arguments, `config`,
   `stress_profile` (one stress read reused for every length) and `details` (a
   dictionary filled with RE with its sign, DE and the measured length), remove
   `math.fabs` on `DE/RE` (turning RE within zero tolerance into `inf` with a
   warning, and clearly negative RE into an evaluation error), and may the
   uncracked solve be split into a public helper? Without the new arguments it
   behaves as today and it still returns the three factors.

Numerics

4. Which gradient method did you try, and on which problem? It would make a
   good test case.
5. Is the data behind the theoretical k_EC curve of the paper available?
6. If the sweep shows steps in t_EC: keep XFEM with a noise margin, or also
   build a conforming-mesh reference with node release? As far as I can tell
   from the documentation, the stationary XFEM crack with tip enrichment is only
   available for 3D elements.
7. If the effective XFEM crack length moves element by element, should the
   dissipated energy use that length instead of the nominal one?
8. Closing the global bound on the smooth case took 19 evaluations at 1 %
   (2.38x of 8) and 27 at 0.1 % (3.38x). Which tolerance, if any, is worth that
   cost, or is it enough to report the bound?

Scope and data

9. Is the Abaqus/CAE model, or the meshing script, behind
   `OpenHoleLongDEF-fmesh-00.inp` available? It is needed for a three-mesh
   convergence study.
10. Is parallel evaluation of interest now, or later?
11. Which Abaqus versions must keep working (is Abaqus 2023 or older, with
    Python 2.7, still in use?), and which tolerances on the critical load do you
    consider acceptable: against the reference, between meshes and between runs?

Related: #9, #7.
```

Figuras que conviene adjuntar: `cc-curvas-placa-taladro.png` y `convergencia-metodos-escalares.png`.

---

## 3. Issue nuevo: generalizar la grieta y los criterios (Fase 2)

**Título:** `Generalize the crack definition and the criteria beyond a straight crack of variable length`

```markdown
# Feature Request

**Is your feature request related to a problem?**

The library is tied to the sample: one straight crack given by two points, with
the length as the only variable. Some assumptions are also hard-coded:

- the dissipated energy ignores the thickness;
- the sign of RE is checked in F1-T3 (removing `fabs`) and verified on general
  models here;
- the dissipated energy is measured by tracing a path on the cracked ODB, which
  does not extend to several segments or to cracks with two tips (it should
  integrate Gc * B along the new in-material candidate segments from the
  stress-path element cuts);
- only the pointwise normal-stress criterion is available, and `tauc`, `Gc2`
  are not used;
- the half-plate sample represents two symmetric cracks, and a single crack
  cannot be compared with them.

**Describe the solution you'd like:**

In this order:

1. A robust core for general 2D models: thickness, verifying the signed-energy
   rule on general models, a check that the step is linear, models loaded with
   forces validated (a point load and a pressure), ODBs opened read-only and
   always closed. Boundary nodes keyed by instance and label are not part of
   this issue: they are covered by #17.
2. `FFM_Crack` as a list of segments, following the design of the branch
   `5-calculate-advancing-cracks` (consolidated and candidate segments). The
   two-point constructor keeps working, so examples 1 and 2 do not change. The
   dissipated energy integrates Gc * B over the new in-material candidate
   segments from the stress-path element cuts, not a cracked-ODB query.
3. Stresses along any polyline: read the global components once along the whole
   path and rotate them to the normal of each segment.
4. Crack families in a new `modCrackGeometry.py` that turn a parameter vector
   (start point, angle, length) into segments. Angle and length are optimized
   with a nested search: the 1D strategy in length inside a scalar search in
   angle. t_SC is free, so it is also used to discard candidates without solving.
5. Selectable stress criteria in a new `modCriteria.py`: pointwise, averaged and
   combined normal-shear.
6. One crack versus two symmetric cracks on a full-plate model.
7. Validation cases: V-notch in mode I, start point and angle recovered by
   symmetry at the open hole, and the open-hole PMMA plates tested by the group,
   as a reproduction of the linear predictions in A. Leite's thesis.

Later, if useful: mode-dependent toughness, residual stresses and
non-proportional loading, interface cracks, a 3D feasibility study.

**Describe alternatives you've considered.**

- Keeping straight cracks and adding only the angle. It would not serve crack
  growth (#5) or path prediction.
- A conforming mesh with node release instead of XFEM. A conforming mesh is
  proposed for interface cracks and, separately, as a possible reference for the
  2D XFEM energy study (and J-integral benchmark in Phase 3).

## Additional Context

Questions:

1. Which geometries matter most for the thesis? Proposal: V-notch and angle
   optimization first.
2. Symmetric half models by default, and a full-plate model only to compare one
   crack with two symmetric ones? The result would state how many cracks the
   model represents.
3. Is there group data, besides the open-hole PMMA plates, that you would like
   as validation?
4. For those plates, which table/property pair should be used: the standard-test
   values of the thesis (sigma_c = 63.4 MPa, G_Ic = 496 J/m2), with which the
   thesis reports a poor fit of the failure loads, or the pair fitted there to
   the same tests (150 MPa, 300 J/m2, Fig. 6.107 plane-stress linear elastic)?
   Also note that for 4.25 mm Table 4.22 (48.39 MPa, 4 specimens) and Table 6.17
   (46.0 MPa, 5 specimens) differ by ~5 %. With the fitted pair the comparison is
   not an independent validation.
5. For interface cracks, XFEM or a conforming mesh with duplicated nodes?
6. Is the averaged stress criterion of interest, or only the pointwise one?

The integration of the branch `5-calculate-advancing-cracks` is asked in #5.

Related: #7, #5.
```

Figuras que conviene adjuntar: `parametrizacion-grieta.png` y `concentradores-exponentes.png`.

---

## 4. Comentario en el issue #5: crecimiento tras la iniciación (Fase 3)

```markdown
A proposal for the remaining tasks of this issue, building on the branch
`5-calculate-advancing-cracks`.

What the branch already has: `FFM_Crack` with current and added segments, a
method to append a segment (`consolidade_crack_extension`, which does not yet move
or clear candidates), and `generate_crack` drawing all segments. What it still
needs before it can be merged: Python 3 hits `SyntaxError` first on function-local
wildcard imports and `FFM_Crack.__init__` fails with `NameError` when evaluated
in isolation, the reference state is still the uncracked model, and two helpers
still use the two-point definition.

Proposed algorithm, one growth step:

1. Solve the reference state: the model with the current crack, at unit load.
2. Generate candidate increments from the tip.
3. Incremental coupled criterion: t_SC from the stresses of the reference state
   along the increment; t_EC from the energy released between the two cracked
   states (Betti on the boundary nodes, as now). The XFEM crack that Abaqus lets
   propagate has no tip functions, so the stress next to the tip is not singular:
   the one or two elements next to the tip are skipped, and the smallest
   increment is a few elements long.
4. Minimize over the increment with the same optimizer used for initiation.
   This gives the lowest load among the tested increments, t*. Below the
   smallest increment there is a second threshold, the Griffith load of the tip,
   t_G, estimated separately. If the minimum sits at the lower bound, stays there
   when the bound is reduced and agrees with t_G, growth is continuous.
5. With the current load t there are four outcomes. If a tested increment is
   admissible at t, the load is kept and the increment is chosen with a jump
   rule. If no tested increment is admissible, that alone does not establish
   arrest: the load is raised to the lower of t* and t_G (applying the active
   jump rule at t = t* when t* <= t_G, or recording equilibrium at t_G before
   taking a numerical step on a stable Griffith branch) only if t_G is resolved
   above t and a lower bound rules out an admissible increment between samples.
   If t_G <= t with no tested increment admissible, it is either arrest inside the minimum step (when G
   decreases and energy blocks) or lower-limit unresolved. If the state between
   samples or t_G is inconclusive, the step is recorded as unresolved and the
   loop does not raise the load. Two jump rules would be implemented and
   compared: the smallest admissible increment, and the minimum of total energy
   subject to the stress condition (PMTE-SC), searched over the whole remaining
   ligament.
6. Consolidate the increment, record the step, check the stop conditions,
   including "no progress".

Every initiation result would also report t_c^2 G(l_c) / Gc. For the open-hole
sample the semi-analytical model gives 1.46; if Abaqus confirms it, the crack
keeps growing right after the jump.

Abaqus' own XFEM propagation (VCCT from the initiated crack, cohesive segments
from the uncracked solid) would be used as an independent comparison, not as
the engine: neither is the coupled criterion.

Validation: centre crack in tension (Griffith limit, including the zirconia case
used in the group's PMTE-SC work), the open-hole sample, a double cantilever
beam for stable growth.

Questions:

1. Do you agree that FFMcracking should drive the growth loop and that Abaqus
   XFEM-VCCT should be a comparator (standalone script) rather than a second
   engine? Within the FFM loop, should we compare the local jump rule with
   PMTE-SC?
2. Branch integration: would you rather update `5-calculate-advancing-cracks` in
   place, or have its design ported onto a clean branch from `main`? My proposal
   is the second.
3. Is the group's PMTE-SC code available for a comparison on the Griffith case?
4. Should the results go to an ODB (#6) in this phase?
5. Which curved-path case would you prefer as a demonstration?
```

Figura que conviene adjuntar: `crecimiento-esquema.png`.

---

## 5. Issue nuevo: predecir la trayectoria (Fase 4)

**Título:** `Predict the crack path instead of prescribing it: phase-field path generator + coupled criterion`

```markdown
# Feature Request

**Is your feature request related to a problem?**

The coupled criterion needs the crack path as input. For a hole under tension
the path is obvious; for mixed loading or several stress raisers it is not.

**Describe the solution you'd like:**

Use phase field only to propose the shape, and the coupled criterion to decide
the load and the jump length:

1. Phase-field analysis of the uncracked model until a connected damage band appears.
2. Extract the ridge of the band, simplify it to a polyline, parametrize by arc length.
3. Candidate family: the prefixes of that polyline, plus the straight candidates.
4. Coupled criterion on the family: stresses of the uncracked model along the
   polyline, multi-segment XFEM crack for the energy, minimum over arc length.
5. Sensitivity to the regularization length, the mesh and the extraction threshold.

A cheap baseline would come first: the trajectory normal to the maximum
principal stress of the uncracked model (note that principal-stress trajectories
+ CC is already published by Li et al. 2019 using nonlocal damage and element
elimination; the proposal here is phase field for the path + non-cohesive XFEM
CC for the load). It needs no phase field and gives a result even if the rest
cannot be completed.

The minimum over a proposed family is an upper bound of the coupled-criterion
load, which is why the straight candidates are always kept.

For the sample, matching the regularization length to sigma_c gives 2.14 (AT1)
or 0.60 (AT2) against a hole radius of 1, so the length is not small and the
sensitivity study is the core of the work (on the sample mesh, the smallest
length meeting 5 elements normal to the crack across the AT2 band is 0.483,
about 0.5).

Implementation depends on the environment. With a Fortran compiler linked to
Abaqus: a UMAT based on the heat-transfer analogy. Without it: an external
FEniCSx tool outside `src/`, exchanging a file. Inside `src/` there would only
be numpy code for path extraction. Either code would be validated on simple
cases before use: the examples shipped with the public UMAT are plane strain
(`CPE4T`), and reading `UMATg.f` shows both energy splits (`KDriFor`) assume
`eps_33 = 0` and 3D constants in plane stress even in hybrid mode (only
no-split handles plane stress cleanly), while anisotropic `kflagH=2` drops
shear and lags strain — splits must be fixed and validated before use.

**Describe alternatives you've considered.**

- Taking the failure load from phase field as well. Its strength is tied to the
  regularization length in the classical models, and nucleation is still debated.
- A simultaneous XFEM-phase-field hybrid. Too complex for this work.
- Coding phase field in numpy. Not viable at this mesh size.

## Additional Context

Questions:

1. Which phase-field formulation did we see in the tutorial: AT1, AT2 or PF-CZM,
   and with which energy split?
2. Is there a group code that should be used instead of a public one?
3. Principal-stress trajectories + CC is already published (Li et al. 2019,
   element elimination); do you know a published work that already uses phase
   field for the path and non-cohesive XFEM CC for the load?
4. Is a Fortran compiler available on a department machine?
5. Which curved-path case is most interesting?
6. Is quasi-static phase field enough, given that growth after the jump is unstable?
```

Figura que conviene adjuntar: `phase-field-trayectoria.png`.

---

## 6. Comentarios breves en issues existentes

**#12 · Incompatibility with new versions of Abaqus**

```markdown
The wildcard imports were moved to module scope in #14 and both examples run in
Abaqus 2024. I think this can be closed.
```

**#9 · Add stop criterion to the Bayesian Optimization**

```markdown
Covered by the optimization proposal in #19. The new 1D strategy stops
on an interval tolerance. For the Bayesian route I would add a separate strategy
with a stop criterion (expected improvement below a threshold for several
iterations, resolution reached, or budget), leaving `bayesian_optimization`
untouched as the fallback.
```

**#7 · Add an unlimited amount of variables to define the crack geometry**

```markdown
Proposed in two parts: the objective takes a sequence of parameters and a crack
family turns it into segments (#20); the optimizer uses a
nested search for two parameters and a composite Bayesian strategy for more
(#19). t_SC is free for every candidate and is used as a filter.
```

**#6 · Save the results of the different steps in an ODB**

```markdown
The JSON trace and figures are the minimum deliverable; an ODB with one frame
per iteration is an optional extension (Phase 3, #5).
```

**#10 · Improve code readability following PEP8**

```markdown
The new modules would follow the current naming (`modConfig`, `modCrackGeometry`,
...). If a rename is wanted, I suggest one dedicated pull request for all modules.
Is there a preferred moment for it?
```

---

## 7. Issue nuevo: nodos de contorno por instancia (F0-T4)

**Respuesta recibida el 10 de diciembre.** Israel aprobó la corrección y propuso evitar que las instancias auxiliares XFEM entren en la extracción cuando ya hay grietas, por ejemplo mediante el prefijo `crack`. En el plan se adopta la exclusión por identidad y función para preservar las piezas físicas que tengan ese prefijo. F0-T4 cubre la extracción, el #20 cubre el dominio y el registro de geometrías auxiliares en F2-T1/F2-T2 y el #5 comprueba la referencia ya agrietada en F3-T1. El texto de abajo conserva la consulta publicada. [Comentario de Israel](https://github.com/israelgarcia86/FFMcracking/issues/17#issuecomment-7590945146) · [Diseño de F0-T4](02b-fase0-correcciones.md#5-f0-t4-nodos-de-contorno-por-instancia-y-etiqueta).

**Título:** `Boundary-node helpers: nodes matched by label only, and NFORC cannot be read (both affect RE)`

```markdown
# Bug report

**Describe the bug**

`extractNodesForce` and `extractNodesDesp` store only the node label of every node
with a load or boundary condition. `extractDespForcefromNodes` then walks over all
the values of U, RF, NFORC1 and NFORC2 in the ODB and keeps those whose label is in
the list. Node labels are only unique within an instance, so in a model with
several instances:

- a node of another instance with the same label overwrites U and RF, or adds its
  NFORC contribution;
- two boundary nodes of different instances with the same label collapse into one
  entry.

No error is raised and RE, the energy released computed with Betti's theorem, can
be wrong. The result depends on the order of the instances in the ODB. Both
samples have a single instance and are not affected.

**A second problem in the same helper**

For nodes with applied loads, `extractDespForcefromNodes` subtracts NFORC1 and
NFORC2 read with `.data`. With `nodalOutputPrecision=FULL`, Abaqus/Standard 2024
stores them in double precision and for element-connected loaded nodes in the
full-precision 2024 ODBs we checked, `.data` raises
`OdbError: Data is double precision. Use dataDouble()`. The samples only have
prescribed displacements and never reach that line. Checked on the ODBs of
example 1 and on a small two-part model.

On that small model, minus the sum of NFORC at a node equals the total external
force on it: the applied load, also when it comes from a pressure, plus the
reaction if there is one. So for a node with both a load and a prescribed
displacement the current code counts the reaction twice. It only matters when
that prescribed displacement is not zero.

**Proposed fix**

Use the pair (instance name, label) as the node key in the four helpers, with a
dictionary from key to index instead of `list.index`. Check effective load and
boundary-condition states in `nameStep` (keeping propagated `'Initial'` BCs and
excluding suppressed/deactivated ones) and resolve regions by owner, type, and
name (rejecting body loads by type). In the ODBs I read the instance names are
upper case; the documentation does not promise it, so the names would be matched
explicitly. Assembly-level nodes need their own key. A later option is to read
only the boundary sets with `getSubset(region=...)`.

Read each `FieldValue` (`U`, `RF`, `NFORC1`, `NFORC2`) according to its stored
precision (`dataDouble` or `data`), or reject unsupported ODB precision, and for
loaded nodes take minus the sum of NFORC alone as the external force.

**Out of scope for now, but worth an explicit error**

`evaluate_RE` only adds the work of the x and y forces. A model driven through a
coupled reference point is not covered: a moment or a prescribed rotation needs
the work of the rotation, and a force or prescribed translation applied through a
reference-point region (`referencePoints`, no `nodes`) either has no NFORC
because that node belongs to no element or is missed by node-only region
extraction. I would detect these cases (checking region types) and stop with a
clear message.

Two more cases are untested and would be checked on minimal models: a loaded
node that is also tied by a constraint, and a crack that reaches a loaded or
constrained boundary.

**How to validate it**

- Unit test with stubbed modules: two instances whose boundary nodes share labels,
  run with both instance orders. The current code must fail in at least one order.
- Abaqus: two copies of the sample plate as two instances of the same part, apart
  and not in contact, each with its own boundary conditions. Generate both states
  with the XFEM domain already fixed (verifying that copy A is cut and copy B
  is not), then run the old (label-only) and new (`(instance, label)`)
  extractors on the same frames. Copy B does not change between states, so the
  new extractor must give RE_A = RE_ref > 0, RE_B ~ 0, and match the single-
  instance RE, t_SC and t_EC, while the old extractor fails numerically on at
  least one order (a solver/no-cut error does not count).
- Compare RE itself, not only the coupled factor: when stress governs, a wrong RE
  does not change the coupled factor.
- Unit test for a node with a load and a non-zero prescribed displacement (with
  non-zero differential work, e.g. u_1=u_2=1, P=5, R_1=3, R_2=1 -> 1 vs 2), and
  a small Abaqus model with an applied load: a point load with homogeneous
  supports must run without the read error and match `ALLSE` (+ `ALLAE` if
  applicable, or full-integration elements); distributed pressure and mixed
  control (comparing Betti's result with the change in total potential energy,
  including the work of prescribed forces) are deferred to F2-T1.

**Question**

This changes `Compute_crit_factor_FFM` and its helpers. Do you agree with the
approach before I implement it?
```

---

## 8. Issue nuevo: defectos de robustez del núcleo (F0-T1)

Cubre los cuatro defectos conocidos del núcleo (`AGENTS.md`, apartado 6, y [02b](02b-fase0-correcciones.md#4-f0-t1-recuperar-los-arreglos-de-robustez)) corregidos en el commit `66ec51b`, para que el pull request del borrador 1 cierre un issue explícito y quede trazabilidad completa en GitHub.

**Título:** `Core robustness bugs: compression in stress criterion, multi-instance XFEM domain, uncracked ODB cache invalidation, and path portability`

```markdown
# Bug Report

## Symptom

Four core robustness defects remain active in `src/FFMcracking.py` and `samples/` (documented in `AGENTS.md` §6 and follow-up of #16):

1. **Compression handling in `evaluate_stress_criterion` (`src/FFMcracking.py`)**
   - *Expected behavior:* The pointwise stress criterion requires $t\,\sigma_{nn}(x) \ge \sigma_c$ along the entire candidate path; if any point has $\sigma_{nn} \le 0$, $t_{SC}$ must be $+\infty$.
   - *Actual behavior:* The function checks `if max(snn) > 0:` and divides `sigmac` by `min(snn)`. When a path starts in tension and enters compression, `min(snn) < 0` produces a negative load factor, which `max(t_SC, t_EC)` discards in favor of `t_EC` alone.

2. **Incomplete XFEM enriched domain in multi-instance assemblies (`generate_crack`, `src/FFMcracking.py`)**
   - *Expected behavior:* `crackDomain` includes the elements of all meshed instances in the assembly.
   - *Actual behavior:* The loop accumulates `elements1`, but the domain is built from `elements = e1` (only the last iterated instance), leaving earlier instances unenriched.

3. **Stale uncracked ODB caching (`Compute_crit_factor_FFM`, `src/FFMcracking.py`)**
   - *Expected behavior:* `<job>-without.odb` is reused only when the input deck (`.inp`), step name (`nameStep`), and successful completion status match.
   - *Actual behavior:* Reuse checks only the ODB filename, silently returning stale results after `.inp` or loading changes.

4. **Non-portable path construction and missing solver-free unit tests (`src/FFMcracking.py`, `samples/`, `test/`)**
   - *Expected behavior:* Paths are joined with `os.path.join` / `os.makedirs` regardless of trailing separators, and `test/` provides solver-free unit tests for core helpers.
   - *Actual behavior:* Paths are built by string concatenation expecting a trailing separator, and `test/` only contains an empty `README.md`.

## Reproduce

1. **Compression in `evaluate_stress_criterion`:** Evaluate a crack path whose normal stress `snn` starts positive and becomes negative before the tip; `evaluate_stress_criterion` returns a negative number instead of `inf`.
2. **Multi-instance XFEM domain:** Run `generate_crack` on an assembly with two meshed instances; inspect the generated `.inp` or `crackDomain` region — only the last instance's elements are enriched.
3. **Uncracked ODB cache:** Run `example1.py`, modify `U2` in `OpenHoleLongDEF-fmesh-00.inp` without cleaning `compFiles/`, and re-run; the cached `-without.odb` is reused without re-solving.
4. **Paths:** Call `Compute_crit_factor_FFM` with `inpFilePath` or `outRoute` without a trailing separator.

## Additional Context

Follow-up of #16. This issue tracks the Phase 0 (`F0-T1`) robustness fixes (originally validated in Abaqus 2024 on 2026-12-04 in local commit `66ec51b` before being reverted for branch-workflow review), so the upcoming PR closes an explicit issue.

Related: #17 (covers boundary-node `(instance, label)` keys and `NFORC` double-precision reading affecting `RE`).

Proposed fix (Python 2.7 / 3.x compatible, zero external dependencies):
- `evaluate_stress_criterion`: require `min(snn) > 0` and return `float('inf')` otherwise.
- `generate_crack`: concatenate each instance's `MeshElementArray` with `+` before passing to `regionToolset.Region`.
- Uncracked cache: store a SHA-256 fingerprint of `.inp` + `nameStep` in `<job>-without.key`, written only after `.sta` reports successful completion.
- Paths & tests: use `os.path.join` / `os.makedirs`, add solver-free unit tests in `test/test_ffmcracking.py` (manual stubs, no `unittest.mock`), and update `AGENTS.md`, `README.md`, and both wiki languages (including removing the `DOUBLE_PLUS_PACK` recommendation for Abaqus/Standard).
```

---

## Decisiones y dónde se preguntan

| Decisión o pregunta | Borrador |
|---|---|
| D1 Optimizador por defecto | 2, pregunta 1 |
| D2 Módulo de configuración | 2, pregunta 2 |
| D3 Representación de la punta para la energía | 2, pregunta 6, tras el barrido de F1-T1 |
| D4 Geometrías prioritarias | 3, pregunta 1 |
| D5 Motor de crecimiento | 4, pregunta 1 |
| D6 Implementación de *phase field* | 5, preguntas 1, 2 y 4 |
| D7 Modelos con simetría o completos | 3, pregunta 2 |
| P5 Qué hacer con la rama de Israel | 4, pregunta 2. Sólo ahí |
| Argumentos nuevos de la función central | 2, pregunta 3 |
| Longitud efectiva en la energía disipada y cota por celdas ([03](03-fase1-optimizacion.md), apartado 13) | 2, preguntas 7 y 8 |
| Modelo de Abaqus/CAE o familia de mallas ([07](07-validacion-y-pruebas.md), apartado 11) | 2, pregunta 9 |
| Versiones de Abaqus y tolerancias ([07](07-validacion-y-pruebas.md), apartado 11) | 2, pregunta 11 |
| Propiedades de las placas de PMMA ([04](04-fase2-generalizacion.md), apartado 11) | 3, pregunta 4 |
| Cambio en el cálculo de la energía liberada | 7 (#17), enfoque aprobado con observación sobre las instancias auxiliares XFEM |
| Defectos de robustez del núcleo (F0-T1) | 8 (#18) |
