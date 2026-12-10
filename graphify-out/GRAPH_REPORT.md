# Graph Report - FFMcracking  (2026-12-10)

## Corpus Check
- 56 files · ~30,202 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 235 nodes · 328 edges · 31 communities (23 shown, 8 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS · INFERRED: 1 edges (avg confidence: 0.5)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `005be8ca`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- FFMcracking.py
- FFMcracking: Coupled Criterion for Crack Initiation in Abaqus
- modOptimization.py
- FFM_InputModel
- PULL_REQUEST_TEMPLATE.md
- Bug Report
- Sample 1: Calculating required load factor for a crack onset according to the coupled criterion
- Sample 2: Calculating optimal crack length and critical factor for a crack onset according to the coupled criterion
- Feature Request
- Question
- en/index.md
- es/index.md
- test/README.md
- 📚 Table of Contents
- 📚 Estructura Temática
- 📦 Component Overview
- AGENTS.md — Guidelines for AI Coding Agents in FFMcracking
- 01. Core Module: FFMcracking.py
- 02. Stress Extraction & Stress Criterion
- 03. XFEM Modeling & Energy Criterion
- 04. Bayesian Optimization Module
- 📦 Descripción de Componentes

## God Nodes (most connected - your core abstractions)
1. `Compute_crit_factor_FFM()` - 15 edges
2. `UncrackedCacheTest` - 12 edges
3. `CrackResults` - 11 edges
4. `_Anything` - 10 edges
5. `FFM_InputModel` - 7 edges
6. `StressCriterionTest` - 7 edges
7. `_ElementArray` - 6 edges
8. `FFMcracking: Coupled Criterion for Crack Initiation in Abaqus` - 6 edges
9. `expected_improvement()` - 5 edges
10. `_Instance` - 5 edges

## Surprising Connections (you probably didn't know these)
- None detected - all connections are within the same source files.

## Import Cycles
- None detected.

## Communities (31 total, 8 thin omitted)

### Community 0 - "FFMcracking.py"
Cohesion: 0.14
Nodes (20): Compute_crit_factor_FFM(), evaluate_DE(), evaluate_RE(), evaluate_stress_criterion(), extractDespForcefromNodes(), extractNodesDesp(), extractNodesForce(), extractStresses_crackpath() (+12 more)

### Community 1 - "FFMcracking: Coupled Criterion for Crack Initiation in Abaqus"
Cohesion: 0.12
Nodes (15): Contact, Current Features, Features, FFMcracking: Coupled Criterion for Crack Initiation in Abaqus, How It Works, How to Cite FFMcracking, How to contribute, Prerequisites (+7 more)

### Community 2 - "modOptimization.py"
Cohesion: 0.52
Nodes (6): bayesian_optimization(), expected_improvement(), gaussian_process(), norm_cdf(), norm_pdf(), rbf_kernel()

### Community 4 - "PULL_REQUEST_TEMPLATE.md"
Cohesion: 0.33
Nodes (5): Detailed Description of the Pull Request / Additional comments, PR Checklist, References, Summary of the Pull Request, Validation Steps Performed

### Community 5 - "Bug Report"
Cohesion: 0.40
Nodes (4): Additional Context, Bug Report, Reproduce, Symptom

### Community 6 - "Sample 1: Calculating required load factor for a crack onset according to the coupled criterion"
Cohesion: 0.10
Nodes (12): list, _Anything, _Assembly, _ElementArray, GenerateCrackTest, _Instance, _model(), object (+4 more)

### Community 7 - "Sample 2: Calculating optimal crack length and critical factor for a crack onset according to the coupled criterion"
Cohesion: 0.40
Nodes (4): Contributing, License, Sample 2: Calculating optimal crack length and critical factor for a crack onset according to the coupled criterion, Usage

### Community 10 - "en/index.md"
Cohesion: 0.12
Nodes (16): 01. Overview and Motivation, 02. Finite Fracture Mechanics and Coupled Criterion, 01. General System Design, 02. Simulation Lifecycle in Abaqus, 01. Central Module: FFMcracking.py, 02. Stress Extraction and SC, 03. XFEM Modeling and EC, Bayesian optimization (+8 more)

### Community 11 - "es/index.md"
Cohesion: 0.12
Nodes (17): 01. Vision General y Motivacion, 02. Mecanica de Fractura Finita y Criterio Acoplado, 01. Diseno General del Sistema, 02. Ciclo de Simulacion en Abaqus, 01. Modulo Central: FFMcracking.py, 02. Extraccion de Tensiones y Criterio SC, 03. Modelado XFEM y Criterio de Energia, Modelo y función de adquisición (+9 more)

### Community 22 - "📚 Table of Contents"
Cohesion: 0.18
Nodes (6): CrackResults, _point_curve(), object, Abaqus post-processing for the FFMcracking examples., Keep and display the cracked ODB for the lowest factor recorded so far., Export the figures and leave the cracked contour visible in CAE.

### Community 26 - "01. Core Module: FFMcracking.py"
Cohesion: 0.50
Nodes (4): Calculation, Example 1: fixed crack, Setup and execution, Visualizing the result

### Community 27 - "02. Stress Extraction & Stress Criterion"
Cohesion: 0.50
Nodes (4): Example 2: crack-length optimization, Optimization and interpretation, Setup and execution, Visualizing the result

### Community 28 - "03. XFEM Modeling & Energy Criterion"
Cohesion: 0.50
Nodes (4): Ejemplo 1: grieta fija, Preparación y ejecución, Qué calcula, Visualización del resultado

### Community 29 - "04. Bayesian Optimization Module"
Cohesion: 0.50
Nodes (4): Ejemplo 2: optimización de la longitud de grieta, Optimización e interpretación, Preparación y ejecución, Visualización del resultado

## Knowledge Gaps
- **67 isolated node(s):** `Symptom`, `Reproduce`, `Additional Context`, `Additional Context`, `Additional Context` (+62 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `UncrackedCacheTest` connect `📚 Estructura Temática` to `Sample 1: Calculating required load factor for a crack onset according to the coupled criterion`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **What connects `Symptom`, `Reproduce`, `Additional Context` to the rest of the system?**
  _67 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `FFMcracking.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1422924901185771 - nodes in this community are weakly interconnected._
- **Should `FFMcracking: Coupled Criterion for Crack Initiation in Abaqus` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._
- **Should `Sample 1: Calculating required load factor for a crack onset according to the coupled criterion` be split into smaller, more focused modules?**
  _Cohesion score 0.0960591133004926 - nodes in this community are weakly interconnected._
- **Should `en/index.md` be split into smaller, more focused modules?**
  _Cohesion score 0.11827956989247312 - nodes in this community are weakly interconnected._
- **Should `es/index.md` be split into smaller, more focused modules?**
  _Cohesion score 0.11742424242424243 - nodes in this community are weakly interconnected._