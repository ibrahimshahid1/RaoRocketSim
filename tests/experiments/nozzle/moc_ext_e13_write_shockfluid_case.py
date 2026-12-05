"""E13 (prototype pending user decision D1): write-only OpenFOAM Foundation v13
foamRun/shockFluid wedge case writer, template version 2 (rev2 work package B1; v2 = the CFD0 failure fixes
F1-F6 of rev2/opus_c_fix: swirl-free directionMixed inlet U, maxCo 0.2 with the shockFluid half-CFL time-step
model, quasi-1-D isentropic initial fields, per-step monitors with the uniform-ex pEx chain, dirname-based run
scripts and a per-case numerics_decisions record).

Never runs OpenFOAM or any other process; writes text files and runs static
checks only.  Not library code.  Runtime compatibility of the generated cases
is PENDING the user's CFD0 dry run (decisions D1, D12).

.venv-jax/bin/python tests/experiments/nozzle/moc_ext_e13_write_shockfluid_case.py
"""
from __future__ import annotations

from lrekit.paths import repository_root as _repository_root

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
import zipfile

import numpy as np

ROOT = str(_repository_root())
PLAN = os.path.join(ROOT, "builds", "moc_extensions_plan_2026-11-21")
PKG_DIR = os.path.join(PLAN, "rev2", "opus_b_B1")
OUT_DEFAULT = os.path.join(PKG_DIR, "e13")
T19_PKL_DIR = os.path.join(ROOT, "builds", "moc_audit_2026-11-19", "sol_b", "t19_refinement")
T19_EVID_DIR = os.path.join(ROOT, "docs", "subsystems", "S06-rao-moc-bvp-contour", "audit_2026-11-19",
                            "evidence", "validation", "t19_refinement")
POLICY_PATH = os.path.join(PLAN, "rev2", "opus_a", "revision_spec.json")

STATUS_LABEL = "prototype pending user decision D1"
TEMPLATE_ID = "raosim.moc_ext.e13.shockfluid_nozzle_wedge"
TEMPLATE_VERSION = 2
MANIFEST_SCHEMA = "raosim.moc_ext.e13.case_manifest.v2"
MANIFEST_NAME = "raosim_shockfluid_manifest.json"
WALL_FACES_NAME = "raosim_wall_faces.npz"
RUNTIME_STATUS = ("PENDING per-case runtime verification (template v2; this generator runs no OpenFOAM). Runs of "
                  "earlier v2 renderings (XPS, 2026-12-04/05): CFD0 dry run 12/12 PASS; nozzleB_fullconv L2 to 2.5 T_ft "
                  "(chained restarts) and L1 to 10 T_ft (see the opus_c_fix report, fix-up pass); every other family "
                  "and every L3 only the 10-step dry run (decision D-production-gate)")
OF = dict(distribution="OpenFOAM Foundation", major_version=13, tag="version-13",
          commit="65eda17ad4caa916bfd0606039db92509670f9f7", runner="foamRun", module="shockFluid",
          source_url="https://github.com/OpenFOAM/OpenFOAM-13/tree/version-13", bib=["openfoam13", "openfoam13src"])
R_UNIVERSAL = 8314.46261815324

DEFAULTS = dict(
    wedge_total_deg=5.0, turn_limit_deg=0.125, convergent_half_angle_deg=45.0, contraction_ratio=2.5,
    coarse_dx_rt=0.01, coarse_nr=32, size_ratio_limit=1.25,
    p0_pa=1.0e6, T0_k=3000.0, mol_weight=28.96, p_init_over_p0=0.02, n_flow_through=10.0,
    surface_write_fraction=0.05, rt_m=1.0, decompose_subdomains=(4, 8, 16, 32), source="refined",
    max_co=0.2, monitor_every_steps=10,
)
# p_init_over_p0 is kept for the record only: since template v2 the interior starts from the Q1D isentropic state
# (q1d_initial_fields) and no field uses it.
LEVELS = (("L1_coarse", 1, None), ("L2_medium", 2, None), ("L3_fine", 4, None), ("L3_fine_wedge0p2", 4, 0.2))
V13_REFS_DIRS = (os.path.join(PLAN, "opus_b", "e13", "v13_refs"), os.path.join(PKG_DIR, "of13_refs"))
PATCHES = ("inlet", "outlet", "wall", "wedgeFront", "wedgeBack")
INK, TEAL, MUTED, ACCENT = "#19333C", "#176D76", "#51616B", "#C26A2E"

FORBIDDEN_WHEN_MU_ZERO = ("forces", "forcesCompressible", "forceCoeffs", "forceCoeffsCompressible", "wallShearStress")
KNOWN_INCLUDE_FUNCS = {"patchFlowRate", "patchIntegrate", "MachNo", "grad", "writeCellCentres", "graphUniform"}
KNOWN_FO_TYPES = {"surfaces", "uniform", "multiply", "surfaceFieldValue", "components", "magSqr", "volFieldValue"}
THERMO_TYPE_KEYS = ("type", "mixture", "transport", "thermo", "equationOfState", "specie", "energy")

# Log strings at the pinned commit (applications/utilities/mesh/manipulation/checkMesh/checkMesh.C:303-311,
# 334-342, 346, 348; error.C:245; IOerror.C:321; blockMesh.C:403; foamRun.C:200; janafThermoI.H:117-120).
CHECKMESH_OK_ERE = r"^Mesh OK\.$"
CHECKMESH_FAILED_ERE = r"^Failed [0-9]+ mesh checks\.$"
END_ERE = r"^End$"
FOAM_FATAL = "FOAM FATAL"
JANAF_CLAMP = "out of temperature range"

STATIONARITY = dict(
    mass_imbalance_max=1e-4, cf_drift_max=1e-5, window="last flow_through_integral_s",
    definitions=dict(
        mass_imbalance=("time average over the last flow-through window [t_end - T_ft, t_end] of |mdot_in,raw + "
                        "mdot_out,raw| / |mdot_out,raw| < 1e-4 (raw patchFlowRate values, outward S_f)"),
        cf_drift=("max over the surface-output times in the last flow-through window of |C_F,vac(t) - "
                  "C_F,vac(t_end)| / |C_F,vac(t_end)| < 1e-5 (at least as strict as the end-point change)"),
        T_ft="integral of dx/u along the Q1D state of the case geometry; L/U_exit also reported"),
    role="necessary conditions for every CFD1 family case; they do not replace the per-observable rules",
    failure="a case that fails either condition makes every GCI that uses it UNAVAILABLE_ITERATIVE_CONTAMINATION",
    policy="revision_spec.preregistered_policy.stationarity (rev2.1); values unchanged from rev1 (E13 v0 :1077-1079, "
           ":1207-1208)")

_C = "OpenFOAM-13@65eda17 "
# Evidence classes: V13_SOURCE = read in a .C/.H file fetched at the pinned commit (rev2/opus_b_B1/of13_refs,
# sha256 in every manifest); V13_TUTORIAL = read in a tutorial file at the commit; V13_ETC_TEMPLATE = read in an
# etc/caseDicts template at the commit; UNVERIFIED = not confirmed; listed in the CFD0 dry-run checklist.
ENTRY_EVIDENCE = [
    ("system/controlDict", "solver shockFluid", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/LadenburgJet60psi/system/controlDict:17"),
    ("system/controlDict", "startFrom/startTime/stopAt/endTime/deltaT/writeControl/writeInterval/cycleWrite/"
     "writeFormat/writePrecision/writeCompression/timeFormat/timePrecision/adjustTimeStep/maxCo/maxDeltaT",
     "V13_TUTORIAL", _C + "tutorials/shockFluid/LadenburgJet60psi/system/controlDict:19-49"),
    ("system/controlDict", "adjustTimeStep no, writeControl timeStep (CFD0 dry-run copies only)", "UNVERIFIED",
     "Switch value 'no' and timeStep write control for the run time not read; exercised by the dry run itself"),
    ("system/controlDict", "numeric endTime = n_ft x integral flow-through time; field writeInterval = one "
     "integral flow-through", "UNVERIFIED", "run-control choice; stationarity is assessed from the outputs"),
    ("system/fvSchemes", "fluxScheme Kurganov; ddt Euler; grad Gauss linear; div none; laplacian Gauss linear "
     "corrected; interpolation linear + reconstruct(rho|U|T) vanLeer/vanLeerV/vanLeer; snGrad corrected",
     "V13_TUTORIAL", _C + "tutorials/shockFluid/LadenburgJet60psi/system/fvSchemes:17-51"),
    ("system/fvSolution", "solvers (rho|rhoU|rhoE).* diagonal; U.* smoothSolver GaussSeidel; e.* $U; PIMPLE {}",
     "V13_TUTORIAL", _C + "tutorials/shockFluid/LadenburgJet60psi/system/fvSolution:17-42"),
    ("system/blockMeshDict", "convertToMeters; vertices; blocks hex (...) (nx nr 1) simpleGrading (1 1 1); "
     "collapsed axis vertices; boundary patch/wedge; defaultPatch type empty", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/LadenburgJet60psi/system/blockMeshDict:16, 34-35, 38-40, 84, 94"),
    ("system/blockMeshDict", "boundary type wall", "V13_SOURCE",
     _C + "src/OpenFOAM/meshes/polyMesh/polyPatches/derived/wall/wallPolyPatch.H:56 TypeName(\"wall\"); "
     "wallPolyPatch.C:33-36"),
    ("system/blockMeshDict", "patch faces in dictionary (topology-face) order; within a block face, x-min/x-max "
     "faces ordered by radial index j, y-max (wall) faces by axial index i; duplicate vertex labels collapsed "
     "(axis-adjacent inlet/outlet faces become triangles; axis faces of fewer than 3 points dropped)", "V13_SOURCE",
     _C + "src/mesh/blockMesh/blockMesh/blockMeshCreate.C:306-379; src/mesh/blockMesh/blocks/block/"
     "blockCreate.C:383-465"),
    ("system/blockMeshDict", "points of a straight-edged block with simpleGrading (1 1 1) lie at fractions i/n "
     "along straight edges (wall-face table and static volume checks assume it)", "UNVERIFIED",
     "blockCreate.C:46-130 transfinite edge interpolation read; uniform-grading weights (lineDivide) not read; the "
     "CFD0 checker compares the written polyMesh wall faces with raosim_wall_faces.npz"),
    ("constant/physicalProperties", "thermoType assembled from type, mixture, transport, thermo, equationOfState, "
     "specie, energy (all seven required)", "V13_SOURCE",
     _C + "src/thermophysicalModels/basic/basicThermo/basicThermoTemplates.C:69-78"),
    ("constant/physicalProperties", "hePsiThermo, pureMixture, const, hConst|janaf, perfectGas, specie, "
     "sensibleInternalEnergy instantiated for psiThermo", "V13_SOURCE",
     _C + "src/thermophysicalModels/specie/include/forGases.H:54-66"),
    ("constant/physicalProperties", "shockFluid requires energy sensibleInternalEnergy (validate 'e')", "V13_SOURCE",
     _C + "applications/modules/shockFluid/shockFluid.C:190; basicThermo.C:307-320"),
    ("constant/physicalProperties", "transport const { mu 0; Pr 1; } (v1 choice: const mu 0, inviscid)",
     "V13_TUTORIAL", _C + "tutorials/shockFluid/forwardStep/constant/physicalProperties:21, 42-46; "
     "src/thermophysicalModels/specie/transport/const/constTransport.C:42-53 (mu required; exactly one of Pr, kappa)"),
    ("constant/physicalProperties", "inviscid path selected iff max(mu) <= 0; no momentumTransport model is built",
     "V13_SOURCE", _C + "applications/modules/shockFluid/shockFluid.C:148-166"),
    ("constant/physicalProperties", "v0 used sutherland As 0: mu = As sqrt(T)/(1 + Ts/T) = 0 (also inviscid)",
     "V13_SOURCE", _C + "src/thermophysicalModels/specie/transport/sutherland/sutherlandTransportI.H:114"),
    ("constant/physicalProperties", "hConst Cp; hf 0; molWeight", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/forwardStep/constant/physicalProperties:31-41"),
    ("constant/physicalProperties", "janaf thermodynamics: Tlow, Thigh, Tcommon, lowCpCoeffs (7), highCpCoeffs (7); "
     "Tlow < Thigh, Tlow < Tcommon <= Thigh; coefficients multiplied by R (cp/R basis); T < Tcommon uses the low "
     "set; Cp polynomial; out-of-range T clamped with a warning", "V13_SOURCE",
     _C + "src/thermophysicalModels/specie/thermo/janaf/janafThermo.C:34-53, 67-77; janafThermoI.H:33-46, 110-123, "
     "168-175; janafThermo.H:49-64; perfectGasI.H:73-76 (no Cp departure)"),
    ("constant/physicalProperties", "OpenFOAM universal gas constant equals 8314.46261815324 J/(kmol K)",
     "UNVERIFIED", "fundamentalConstants.C:137-161 defaults are overridable from etc/controlDict (not read); used "
     "only to derive Cp from gamma for constant-gamma cases; janaf cases use cp/R and are unaffected"),
    ("constant/momentumTransport", "simulationType laminar (not constructed when inviscid)", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/LadenburgJet60psi/constant/momentumTransport:17; shockFluid.C:155-166"),
    ("0/p", "totalPressure: rho none; psi psi; gamma; p0; value (psi with gamma > 1 law)", "V13_SOURCE",
     _C + "totalPressureFvPatchScalarField.C:43-44, 95-106; dynamicPressureFvPatchScalarField.C:68-78, 121-123; "
     "tutorial LadenburgJet60psi/0/p:1271-1275"),
    ("0/p", "waveTransmissive: psi (default psi); gamma (required); value; 'field p' is not read (tutorial extra)",
     "V13_SOURCE", _C + "waveTransmissiveFvPatchField.C:45-46; tutorial LadenburgJet60psi/0/p:1233-1236"),
    ("0/T", "totalTemperature: gamma (required); T0; value", "V13_SOURCE",
     _C + "totalTemperatureFvPatchScalarField.C:42-46; tutorial LadenburgJet60psi/0/T:1242-1244"),
    ("0/U", "inletOutlet: inletValue; value", "V13_SOURCE",
     _C + "inletOutletFvPatchField.C:56-59; tutorial LadenburgJet60psi/0/U:1233-1234"),
    ("0/U", "inlet directionMixed (refValue 0, refGradient 0, valueFraction (0 0 0 0 0 1)): U_z fixed to 0, U_x and "
     "U_y zeroGradient; value optional (template v2, fix F1 of the swirl drift)", "UNVERIFIED",
     "installed /opt/openfoam13 (build 13-18870c24d21c, not the pinned commit) directionMixedFvPatchField.C:54-56, "
     "149-166; runtime-exercised in /scratch/rrs/exp/L1r_dmz, L1fix*, L2fix, L2fixR and the opus_c_fix V2/V3 runs"),
    ("0/U", "slip (no entries) on the wall", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/forwardStep/0/U:47; slipFvPatchField.H:35"),
    ("0/*", "wedge (no entries) on paired wedge patches; empty on defaultFaces", "V13_TUTORIAL",
     _C + "tutorials/shockFluid/LadenburgJet60psi/0/p:1344-1352, 0/T:1313-1321, 0/U:1271-1279"),
    ("0/*", "supersonic-plane inflow: p, T, U fixedValue with value nonuniform List<scalar|vector> N ( ... ); N must "
     "equal the patch face count, list in patch face order", "V13_SOURCE",
     _C + "src/OpenFOAM/fields/Fields/Field/Field.C:217-233; fvPatchField.C:89-103; tutorials wedge15Ma5/0/p:22-25 "
     "(fixedValue inlet), LadenburgJet60psi/0/p:1239-1241 (list layout)"),
    ("Allrun", "RunFunctions runApplication returns the application's exit status, and skips (status 0) when "
     "log.<app> exists", "V13_SOURCE", _C + "bin/tools/RunFunctions:72-121"),
    ("Allrun", "checkMesh prints 'Mesh OK.' or 'Failed N mesh checks.' and returns 0 either way; 'End' at exit",
     "V13_SOURCE", _C + "applications/utilities/mesh/manipulation/checkMesh/checkMesh.C:303-311, 334-342, 346, 348"),
    ("Allrun", "checkMesh options -allTopology -allGeometry", "V13_SOURCE",
     _C + "applications/utilities/mesh/manipulation/checkMesh/checkMesh.C:103-108, 158-159"),
    ("Allrun", "blockMesh and foamRun print 'End' on normal exit; fatal errors print '--> FOAM FATAL ERROR' or "
     "'--> FOAM FATAL IO ERROR'", "V13_SOURCE",
     _C + "blockMesh.C:403; foamRun.C:200; src/OpenFOAM/db/error/error.C:245; IOerror.C:321"),
    ("Allrun", "WM_PROJECT_VERSION environment check", "UNVERIFIED", "environment convention, not read at the tag"),
    ("system/decomposeParDict", "numberOfSubdomains; method scotch", "UNVERIFIED",
     "decomposePar dictionary syntax not read (Slurm runner only)"),
    ("run_slurm.sbatch", "Slurm template and parallel commands (decomposePar, foamRun -parallel, reconstructPar)",
     "UNVERIFIED", "site-specific template; not read at the tag"),
    ("system/controlDict", "runTimeModifiable yes: controlDict is re-read during the run, so the chained Slurm job can "
     "set stopAt writeNow before its wall-time limit (the v13 default is false)", "V13_SOURCE",
     _C + "src/OpenFOAM/db/Time/Time.C:342 (runTimeModifiable_(false)); TimeIO.C:116-118 (stopAt read), 194 "
     "(readIfPresent runTimeModifiable), 200-217 (readModifiedObjects)"),
    ("run_slurm.sbatch", "restart: startFrom latestTime reads processor*/<latest>; blockMesh, checkMesh and "
     "decomposePar are skipped when processor0/ exists", "UNVERIFIED",
     "local chained-restart test documented in the fix-up report; Slurm itself not exercised"),
    ("system/functions", "file read without a controlDict reference; #includeFunc <template>(name=..., key=value) "
     "named arguments", "V13_SOURCE", _C + "src/OpenFOAM/db/dictionary/functionEntries/includeFuncEntry/"
     "includeFuncEntry.H:45-57; tutorials/incompressibleFluid/pitzDailySteady/system/functions (name=)"),
    ("system/functions", "function objects with executeAtStart execute and write before the first step",
     "V13_SOURCE", _C + "src/OpenFOAM/db/functionObjects/functionObjectList/functionObjectList.C:374-391"),
    ("system/functions", "forces-family objects removed: forcesBase calls devTau() unconditionally unless "
     "directForceDensity, and devTau() fatals without a momentumTransport model, which shockFluid does not build "
     "when mu = 0", "V13_SOURCE",
     _C + "src/functionObjects/forces/forcesBase/forcesBase.C:838, 250-254; shockFluid.C:148-166"),
    ("system/functions", "forces pressure reference pRef defaults to 0 (absolute pressure); the offline wall "
     "integral W_x = sum p S_f,x uses the same convention", "V13_SOURCE", _C + "forcesBase.C:686-687"),
    ("system/functions", "patchFlowRate(patch): sum of phi (writeControl timeStep, writeInterval 1); shockFluid phi = "
     "interpolate(rho U) & Sf is a mass flux, outward S_f, so inflow is negative", "V13_ETC_TEMPLATE",
     _C + "etc/caseDicts/functions/surfaceFieldValue/patchFlowRate:15-21, surfaceValue.cfg:9-15; shockFluid.C:143"),
    ("system/functions", "patchIntegrate(patch, fields): operation areaIntegrate (scalar integral of p|dA|)",
     "V13_ETC_TEMPLATE", _C + "etc/caseDicts/functions/surfaceFieldValue/patchIntegrate:13-19"),
    ("system/functions", "surfaces object: type surfaces; libs libsampling.so; surfaceFormat vtk; "
     "interpolationScheme cellPoint; fields; surfaces { <name> { type patch; patches (...); interpolate false; } }",
     "V13_ETC_TEMPLATE", _C + "etc/caseDicts/functions/surface/surface.cfg:9-16, patchSurface.cfg:11-19; "
     "sampledSurfaces.C:199-205; sampledSurface.C:175; sampledPatch.C:67-68 (triangulate default false)"),
    ("system/functions", "surfaces writeFormat ascii (default ASCII when absent)", "V13_SOURCE",
     _C + "src/sampling/sampledSurface/writers/surfaceWriter.C:122-125"),
    ("system/functions", "writeControl/executeControl adjustableRunTime|timeStep|writeTime with "
     "writeInterval/executeInterval in a function object", "V13_SOURCE",
     _C + "src/OpenFOAM/db/functionObjects/timeControl/timeControl.C:34-42, 92-93; timeControlFunctionObject.C:62-63"),
    ("system/functions", "surface output postProcessing/<object>/<time>/<surface>.vtk; surface faces in patch face "
     "order", "V13_SOURCE", _C + "sampledSurfaces.C:168-173, 357, 376; writeFile.C:32-35; vtkSurfaceWriter.C:70; "
     "sampledPatch.C:153-165"),
    ("system/functions", "MachNo (executeControl and writeControl writeTime) writes field Ma", "V13_SOURCE",
     _C + "etc/caseDicts/functions/fields/MachNo:13-20; src/functionObjects/field/MachNo/MachNo.C:87"),
    ("system/functions", "grad(field=p, result=gradp) writes field gradp at write times", "V13_SOURCE",
     _C + "etc/caseDicts/functions/fields/grad:13-19; grad.C:68; fieldExpression.C:53-56"),
    ("system/functions", "writeCellCentres writes C, Ccx, Ccy, Ccz at write times (template v2; v1 declared "
     "Cx, Cy, Cz, which the opus_c_fix V1 dry run found absent)", "V13_SOURCE",
     _C + "etc/caseDicts/functions/fields/writeCellCentres:15-19; writeCellCentres.C:71-114"),
    ("system/functions", "graphUniform(start, end, nPoints, fields, axis): sets, setFormat raw, writeControl writeTime",
     "V13_ETC_TEMPLATE", _C + "etc/caseDicts/functions/graphs/graphUniform:15-25, graphUniform.cfg:9-21, "
     "graph.cfg:9-16; sampledSets.C:96-100, 249-250"),
    ("system/functions", "output file names surfaceFieldValue.dat and the raw set file extension", "UNVERIFIED",
     "fieldValue/writeFile file naming and raw setWriter not read; confirmed on the CFD0 dry-run output"),
    ("system/functions", "every copy (template v2): uniform(fieldType volVectorField, field ex, value (1 0 0)) "
     "before multiply(fields (ex p), result pEx) + surfaceFieldValue(patch wall, fields (pEx), operation "
     "areaNormalIntegrate) every step; replaces the v1 readFields probe, which reloads ex every step and fails "
     "(10,930 per-step warning pairs in /scratch/rrs/exp/L2map s2)", "UNVERIFIED",
     "installed /opt/openfoam13 uniform.C:137-140, readFields.C:83-109, multiply.C, surfaceFieldValue.C; "
     "runtime-exercised in /scratch/rrs/exp/L2map s3/s4, L2fixR (0 warnings; CF_wall equal to the VTK form to 1e-6)"),
    ("system/functions", "inletJ/outletJ surfaceFieldValue sum weightField phi fields (U) and inletP/outletP "
     "areaIntegrate (p), every step: momentum and pressure fluxes for CF_wall = (J_in - W_x)/(p0 A*)", "UNVERIFIED",
     "installed surfaceFieldValue.C; runtime-exercised in /scratch/rrs/exp/L1cf, L2fixR"),
    ("system/functions", "UzComponents (components U), UzSqr (magSqr Uz) executed every monitor interval, "
     "writeControl writeTime; swirlMax/swirlMeanSqr/Tmin volFieldValue with cellZone all; inletU areaAverage U",
     "UNVERIFIED", "installed generatedCellZone.C:156 (volFieldValue is FATAL without a cellZone entry); "
     "timeControl.C:262-268 (timeIndex % interval, so equal intervals execute on the same steps); "
     "functionObjectList.C:394-408 (execute then write per object, in list order); runtime-exercised in L2fixR"),
    ("run_controls", "shockFluid Courant number from sum(amaxSf)/V", "V13_SOURCE",
     _C + "applications/modules/shockFluid/shockFluid.C:50-62"),
    ("run_controls", "wedge faces enter fvc::surfaceSum(amaxSf); at W = 0 amaxSf = c|Sf|/2 on a wedge face, "
     "(|u|+c)|Sf|/2 on a subsonic face, |u||Sf| on a supersonic face, so Co is half the classical CFL",
     "UNVERIFIED", "installed /opt/openfoam13 fvcSurfaceIntegrate.C:194-210, shockFluid fluxPredictor.C:92-125"),
    ("system/controlDict", "maxCo 0.2 (template v2): EMPIRICAL; maxCo 0.5 is linearly unstable in the throat-arc "
     "cells (L1 serial and L2 6-rank crash with SIGFPE in fluxPredictor sqrt)", "UNVERIFIED",
     "MEASURED /scratch/rrs/exp/L1orig (rc 136 at 7.374e-4 s), job_29 L2; L2co02, L1orig_co02, L2fix/L2fixR "
     "stable at 0.2; see the manifest numerics_decisions"),
    ("0/p, 0/T, 0/U", "internalField nonuniform List<scalar|vector> in blockMesh cell order (block by block, axial "
     "index fastest inside a block)", "UNVERIFIED", "blockCreate.C cell ordering not re-read; checked by the "
     "cell-centre fixture test (tests/components/nozzle/fixtures/cellcentres_*.npz from blockMesh + "
     "writeCellCentres)"),
]

BC_REQUIRED = {"totalPressure": {"p0"}, "totalTemperature": {"gamma", "T0"}, "waveTransmissive": {"gamma"},
               "inletOutlet": {"inletValue"}, "fixedValue": {"value"}, "zeroGradient": set(), "slip": set(),
               "wedge": set(), "empty": set(), "calculated": {"value"},
               "directionMixed": {"refValue", "refGradient", "valueFraction"}}
CONSTRAINT_TYPES = {"wedge", "empty"}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def py(obj):
    if isinstance(obj, dict):
        return {str(k): py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return py(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def git_head_noproc():
    gd = os.path.join(ROOT, ".git")
    try:
        head = open(os.path.join(gd, "HEAD")).read().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(None, 1)[1]
        p = os.path.join(gd, ref)
        if os.path.exists(p):
            return open(p).read().strip()
        for line in open(os.path.join(gd, "packed-refs")):
            if line.strip().endswith(ref):
                return line.split()[0]
    except OSError as exc:
        return f"unavailable: {exc}"
    return "unavailable"


def fmt(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite scalar")
    if v == 0.0:
        return "0"
    return format(v, ".15g")


def fmt_exact(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite scalar")
    return repr(v)


def foam_header(obj, cls, location=None):
    loc = "" if location is None else f'    location    "{location}";\n'
    return ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
            "  =========                 |\n"
            "  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox\n"
            "   \\\\    /   O peration     | Website:  https://openfoam.org\n"
            "    \\\\  /    A nd           | Version:  13\n"
            "     \\\\/     M anipulation  |\n"
            "\\*---------------------------------------------------------------------------*/\n"
            "FoamFile\n{\n    format      ascii;\n"
            f"    class       {cls};\n{loc}    object      {obj};\n}}\n"
            "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n")


FOOTER = "\n// ************************************************************************* //\n"

_REFS_CACHE = {}


def v13_refs_sha256():
    if "v" not in _REFS_CACHE:
        out = {}
        for d in V13_REFS_DIRS:
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    out[os.path.relpath(os.path.join(d, f), ROOT)] = sha256_file(os.path.join(d, f))
        _REFS_CACHE["v"] = out
    return dict(_REFS_CACHE["v"])


# --------------------------------------------------------------------------- geometry
def load_source(kind):
    report_path = os.path.join(T19_EVID_DIR, "report.json")
    report = json.load(open(report_path))
    pkl = os.path.join(T19_PKL_DIR, f"{kind}_solution.pkl")
    npz = os.path.join(T19_EVID_DIR, f"{kind}_field.npz")
    pkl_sha = sha256_file(pkl)
    npz_sha = sha256_file(npz)
    if pkl_sha != report["artifact_sha256"][f"{kind}_solution.pkl"]:
        raise RuntimeError("solution pickle sha256 does not match report.json")
    if npz_sha != report["artifact_sha256"][f"{kind}_field.npz"]:
        raise RuntimeError("field npz sha256 does not match report.json")
    sys.path.insert(0, ROOT)
    with open(pkl, "rb") as f:
        sol = pickle.load(f)
    topo = sol.topology_solved
    cfg = report[kind]["config"]
    return dict(
        wall_raw=np.asarray(sol.wall_raw, dtype=float), theta_B=float(topo.theta_B),
        B=(float(topo.B.x), float(topo.B.r)), E=(float(topo.E.x), float(topo.E.r)),
        E_state=dict(M=float(topo.E.M), theta_rad=float(topo.E.theta)),
        B_state=dict(M=float(topo.B.M), theta_rad=float(topo.B.theta)),
        D=(float(topo.D.x), float(topo.D.r)), thrust_coefficient=float(sol.thrust_coefficient),
        Rt=float(cfg["Rt"]), Rd=float(cfg["throat_downstream_radius_factor"]),
        Ru=float(cfg["throat_upstream_radius_factor"]), gamma=float(cfg["gamma"]), epsilon=float(cfg["epsilon"]),
        config=cfg, kind=kind,
        files={os.path.relpath(pkl, ROOT): pkl_sha, os.path.relpath(npz, ROOT): npz_sha,
               os.path.relpath(report_path, ROOT): sha256_file(report_path)},
    )


def chord_turn_deg(x, r):
    ang = np.arctan2(np.diff(r), np.diff(x))
    return np.degrees(np.abs(np.diff(ang)))


def sample_sections(sections, ds):
    """Dense samples of the wall sections.  A section is (name, fn, t0, t1, length, kappa, dr): a parametric
    section has a length and constant curvature; a graph section r(x) has length None and slope function dr."""
    S, PAR, SEC, KAP, XX, RR = [], [], [], [], [], []
    s0 = 0.0
    for si, (name, fn, t0, t1, length, kap, dr) in enumerate(sections):
        if length is None:
            xs = np.linspace(t0, t1, int(math.ceil((t1 - t0) / (0.5 * ds))) + 1)
            rs = fn(xs)[1]
            seg = np.hypot(np.diff(xs), np.diff(rs))
            s_loc = np.concatenate([[0.0], np.cumsum(seg)])
            phi = np.arctan(dr(xs))
            kp = np.abs(np.gradient(phi, s_loc))
            par = xs
        else:
            n = int(math.ceil(length / ds)) + 1
            par = np.linspace(t0, t1, n)
            xs, rs = fn(par)
            xs, rs = np.asarray(xs, float), np.asarray(rs, float)
            s_loc = np.linspace(0.0, length, n)
            kp = np.full(n, kap)
        if si > 0:
            par, xs, rs, s_loc, kp = par[1:], xs[1:], rs[1:], s_loc[1:], kp[1:]
        S.append(s0 + s_loc)
        PAR.append(par)
        SEC.append(np.full(par.size, si))
        KAP.append(kp)
        XX.append(xs)
        RR.append(rs)
        s0 = S[-1][-1]
    return tuple(np.concatenate(v) for v in (S, PAR, SEC, KAP, XX, RR))


def stations_from_samples(samples, sections, p, Rt, i_throat=None):
    """Station rule (unchanged from v0): h(s) = min(coarse_dx, 0.9 turn_limit/|curvature|), Lipschitz-graded with
    slope size_ratio_limit - 1.05, equidistributed separately on each side of the throat sample."""
    S, PAR, SEC, KAP, XX, RR = samples
    dlt = math.radians(p["turn_limit_deg"])
    h = np.minimum(p["coarse_dx_rt"] * Rt, 0.9 * dlt / np.maximum(KAP, 1e-12))
    g = p["size_ratio_limit"] - 1.0 - 0.05
    dS = np.diff(S)
    for i in range(1, h.size):
        h[i] = min(h[i], h[i - 1] + g * dS[i - 1])
    for i in range(h.size - 2, -1, -1):
        h[i] = min(h[i], h[i + 1] + g * dS[i])
    parts = ((0, i_throat), (i_throat, S.size - 1)) if i_throat is not None else ((0, S.size - 1),)
    stations_s = []
    for lo, hi in parts:
        seg_s = S[lo:hi + 1]
        inv = 1.0 / h[lo:hi + 1]
        xi = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(seg_s))])
        n_seg = int(math.ceil(xi[-1] - 1e-9))
        targets = np.linspace(0.0, xi[-1], n_seg + 1)
        st = np.interp(targets, xi, seg_s)
        st[0], st[-1] = seg_s[0], seg_s[-1]
        stations_s.append(st if lo == 0 else st[1:])
    st = np.concatenate(stations_s)
    stations = []
    for sv in st:
        j0 = int(np.clip(np.searchsorted(S, sv, side="right") - 1, 0, S.size - 2))
        j1 = j0 + 1
        f = (sv - S[j0]) / (S[j1] - S[j0])
        si = int(SEC[j1])
        p0 = PAR[j0] if SEC[j0] == si else sections[si][2]
        name, fn = sections[si][0], sections[si][1]
        x, r = fn(p0 + f * (PAR[j1] - p0))
        stations.append((float(x), float(r), name))
    last = sections[-1]
    xe, re_ = last[1](last[3])
    stations[-1] = (float(xe), float(re_), last[0])
    return stations


def polyline_deviation(X, R, XX, RR):
    """Max perpendicular distance from dense contour samples to the polyline segment covering their x."""
    k = np.clip(np.searchsorted(X, XX, side="right") - 1, 0, len(X) - 2)
    dx, dr = X[k + 1] - X[k], R[k + 1] - R[k]
    cr = np.abs(dx * (RR - R[k]) - dr * (XX - X[k])) / np.hypot(dx, dr)
    return float(cr.max())


def polyline_diag(X, R, sec, p, Rt, section_names):
    t = chord_turn_deg(X, R)
    L = np.hypot(np.diff(X), np.diff(R))
    ratio = np.maximum(L[1:] / L[:-1], L[:-1] / L[1:])
    diag = dict(
        n_stations=len(X), n_blocks=len(X) - 1, section_counts={k: sec.count(k) for k in section_names},
        x_inlet=float(X[0]), r_inlet=float(R[0]), x_exit=float(X[-1]), r_exit=float(R[-1]),
        throat_is_station=bool(np.any((np.abs(X) < 1e-12) & (np.abs(R - Rt) < 1e-12))),
        max_chord_turn_deg=float(t.max()) if t.size else 0.0, turn_limit_deg=p["turn_limit_deg"],
        segment_length_min_max_rt=[float(L.min() / Rt), float(L.max() / Rt)],
        max_adjacent_segment_ratio=float(ratio.max()) if ratio.size else 1.0, segment_ratio_limit=p["size_ratio_limit"],
        area_ratio_exit=float((R[-1] / Rt) ** 2), contraction_area_ratio=float((R[0] / Rt) ** 2),
        station_rule=("segment length h(s) = min(coarse_dx, 0.9 turn_limit/|curvature|), Lipschitz-graded with "
                      "slope size_ratio_limit - 1.05, equidistributed on each side of the throat; one coarse "
                      "axial cell per block"))
    diag["polyline_turn_ok"] = bool(diag["max_chord_turn_deg"] <= p["turn_limit_deg"] + 1e-9)
    diag["segment_ratio_ok"] = bool(diag["max_adjacent_segment_ratio"] <= p["size_ratio_limit"] + 1e-9)
    return diag


def build_wall(src, p, x_start=None):
    """Wall polyline stations (x, r, section) inlet to exit, one coarse axial cell per block.

    Segment length h(s) = min(coarse_dx, 0.9 turn_limit / |curvature|), graded so that
    |dh/ds| <= size_ratio_limit - 1 - 0.05, then equidistributed separately upstream and
    downstream of the throat station x = 0.  With x_start (on the Rao B-E section) the
    domain starts at the supersonic plane x = x_start and has no throat."""
    from scipy.interpolate import PchipInterpolator

    Rt, Rd, Ru = src["Rt"], src["Rd"] * src["Rt"], src["Ru"] * src["Rt"]
    a = math.radians(p["convergent_half_angle_deg"])
    Rc = Rt * math.sqrt(p["contraction_ratio"])
    xa, ra = -Ru * math.sin(a), Rt + Ru * (1.0 - math.cos(a))
    if Rc <= ra:
        raise ValueError("contraction ratio too small for the convergent arc")
    x_in = xa - (Rc - ra) / math.tan(a)
    tb = src["theta_B"]
    w = src["wall_raw"]
    xu, iu = np.unique(w[:, 0], return_index=True)
    pch = PchipInterpolator(xu, w[iu, 1], extrapolate=False)
    xB, xE = Rd * math.sin(tb), src["E"][0]
    ds = 2.0e-5 * Rt

    def cone(t):
        return x_in + t * (xa - x_in), Rc + t * (ra - Rc)

    def up(ph):
        return Ru * np.sin(ph), Rt + Ru * (1.0 - np.cos(ph))

    def down(ph):
        return Rd * np.sin(ph), Rt + Rd * (1.0 - np.cos(ph))

    def rao(x):
        return x, pch(x)

    def drao(x):
        return pch(x, 1)

    if x_start is None:
        sections = [("cone", cone, 0.0, 1.0, math.hypot(xa - x_in, ra - Rc), 0.0, None),
                    ("upstream_arc", up, -a, 0.0, Ru * a, 1.0 / Ru, None),
                    ("downstream_arc", down, 0.0, tb, Rd * tb, 1.0 / Rd, None),
                    ("rao_BE", rao, xB, xE, None, None, drao)]
    else:
        if not (xB <= x_start < xE):
            raise ValueError("x_start must lie on the Rao B-E section [x_B, x_E)")
        sections = [("rao_BE", rao, float(x_start), xE, None, None, drao)]
    samples = sample_sections(sections, ds)
    SEC, XX, RR = samples[2], samples[4], samples[5]
    i_throat = None
    if x_start is None:
        i_throat = int(np.nonzero((SEC == 2))[0][0]) - 1
        if abs(XX[i_throat]) > 1e-12 or abs(RR[i_throat] - Rt) > 1e-12:
            raise RuntimeError("throat sample not found")
    stations = stations_from_samples(samples, sections, p, Rt, i_throat)
    X = np.array([s[0] for s in stations])
    Rr = np.array([s[1] for s in stations])
    sec = [s[2] for s in stations]
    if np.any(np.diff(X) <= 0):
        raise RuntimeError("non-monotone stations")
    diag = polyline_diag(X, Rr, sec, p, Rt, ("cone", "upstream_arc", "downstream_arc", "rao_BE"))
    t = chord_turn_deg(X, Rr)
    i_B = int(np.argmin(np.abs(X - xB)))
    arc_x = Rd * np.sin(np.linspace(0, tb, 2001))
    arc_r = Rt + Rd * (1 - np.cos(np.linspace(0, tb, 2001)))
    diag.update(
        max_chord_turn_near_B_deg=float(t[max(i_B - 3, 0):i_B + 2].max()) if x_start is None else None,
        pchip_slope_at_B_minus_tan_thetaB=float(pch(xB, 1) - math.tan(tb)),
        pchip_vs_analytic_arc_max_abs=float(np.nanmax(np.abs(pch(arc_x) - arc_r))),
        exit_radius_vs_target=float(Rr[-1] - src["E"][1]),
        polygon_vs_contour_max_dev_rt=polyline_deviation(X, Rr, XX, RR) / Rt,
        x_start_over_rt=None if x_start is None else float(x_start / Rt),
        convergent_construction=("straight cone at convergent half-angle tangent to the upstream arc Ru, "
                                 "from inlet radius sqrt(contraction_ratio) Rt") if x_start is None else
        "none (supersonic inflow plane at x_start on the Rao B-E section)",
        divergent_construction=("analytic downstream arc Rd from 0 to theta_B, then PCHIP through the "
                                "solved raw wall nodes (repository export basis) from B to E"))
    return X * p["rt_m"], Rr * p["rt_m"], sec, diag


# --------------------------------------------------------------------------- gas and quasi-1-D state
def mach_from_area_ratio(eps, g, supersonic=True):
    def f(M):
        return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** ((g + 1.0) / (2.0 * (g - 1.0))) - eps
    lo, hi = (1.0 + 1e-12, 50.0) if supersonic else (1e-9, 1.0 - 1e-12)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (f(lo) > 0) == (f(mid) > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mach_from_area_ratio_vec(eps, g, supersonic):
    eps = np.asarray(eps, float)
    sup = np.broadcast_to(np.asarray(supersonic, bool), eps.shape)
    lo = np.where(sup, 1.0 + 1e-12, 1e-9)
    hi = np.where(sup, 50.0, 1.0 - 1e-12)
    ex = (g + 1.0) / (2.0 * (g - 1.0))

    def f(M):
        return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** ex - eps
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        same = (flo > 0) == (fm > 0)
        lo = np.where(same, mid, lo)
        flo = np.where(same, fm, flo)
        hi = np.where(same, hi, mid)
    return 0.5 * (lo + hi)


class Nasa7:
    """NASA-7 frozen-composition polynomials on the cp/R basis, evaluated as janafThermo does
    (janafThermoI.H:33-46 range selection, 168-175 Cp; ha with a5)."""

    def __init__(self, d):
        self.Tlow, self.Tcommon, self.Thigh = float(d["Tlow"]), float(d["Tcommon"]), float(d["Thigh"])
        self.low = np.asarray(d["low"], float)
        self.high = np.asarray(d["high"], float)
        if self.low.shape != (7,) or self.high.shape != (7,):
            raise ValueError("NASA-7 sets need 7 + 7 coefficients")
        if not (self.Tlow < self.Thigh and self.Tlow < self.Tcommon <= self.Thigh):
            raise ValueError("NASA-7 range must satisfy Tlow < Tcommon <= Thigh")

    def _a(self, T):
        T = np.asarray(T, float)
        return np.where((T < self.Tcommon)[..., None], self.low, self.high)

    def cp_R(self, T):
        a = self._a(T)
        T = np.asarray(T, float)
        return (((a[..., 4] * T + a[..., 3]) * T + a[..., 2]) * T + a[..., 1]) * T + a[..., 0]

    def h_R(self, T):
        a = self._a(T)
        T = np.asarray(T, float)
        return ((((a[..., 4] / 5.0 * T + a[..., 3] / 4.0) * T + a[..., 2] / 3.0) * T + a[..., 1] / 2.0) * T
                + a[..., 0]) * T + a[..., 5]

    def s_R(self, T):
        a = self._a(T)
        T = np.asarray(T, float)
        return (a[..., 0] * np.log(T) + (((a[..., 4] / 4.0 * T + a[..., 3] / 3.0) * T + a[..., 2] / 2.0) * T
                                         + a[..., 1]) * T + a[..., 6])

    def gamma(self, T):
        c = self.cp_R(T)
        return c / (c - 1.0)


def _bisect_vec(fun, lo, hi, n=200):
    lo, hi = np.asarray(lo, float).copy(), np.asarray(hi, float).copy()
    flo = fun(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = fun(mid)
        same = (flo > 0) == (fm > 0)
        lo = np.where(same, mid, lo)
        flo = np.where(same, fm, flo)
        hi = np.where(same, hi, mid)
    return 0.5 * (lo + hi)


class Q1D:
    """Isentropic quasi-1-D state for a constant-gamma or NASA-7 frozen gas at (p0, T0)."""

    def __init__(self, gas, p0, T0):
        self.gas, self.p0, self.T0 = gas, float(p0), float(T0)
        self.R = R_UNIVERSAL / gas["mol_weight"]
        if gas["model"] == "nasa7_frozen":
            self.n7 = Nasa7(gas["nasa7"])
            T0a = np.array([self.T0])
            self.h0 = float(self.n7.h_R(T0a)[0])
            self.s0 = float(self.n7.s_R(T0a)[0])
            self.T_star = float(_bisect_vec(lambda T: 2.0 * (self.h0 - self.n7.h_R(T)) - self.n7.gamma(T) * T,
                                            np.array([self.n7.Tlow]), np.array([self.T0 * (1 - 1e-12)]))[0])
            self.G_star = float(self._G(np.array([self.T_star]))[0])
        else:
            g = gas["gamma"]
            self.G_star = (self.p0 * math.sqrt(g / (self.R * self.T0))
                           * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0))))

    def _u_T(self, T):
        return np.sqrt(np.maximum(2.0 * self.R * (self.h0 - self.n7.h_R(T)), 0.0))

    def _G(self, T):
        p = self.p0 * np.exp(self.n7.s_R(T) - self.s0)
        return p / (self.R * T) * self._u_T(T)

    def state(self, area_ratio, supersonic):
        eps = np.maximum(np.asarray(area_ratio, float), 1.0 + 1e-12)
        sup = np.broadcast_to(np.asarray(supersonic, bool), eps.shape)
        if self.gas["model"] == "nasa7_frozen":
            lo = np.where(sup, self.n7.Tlow, self.T_star)
            hi = np.where(sup, self.T_star, self.T0 * (1 - 1e-12))
            T = _bisect_vec(lambda T: self._G(T) - self.G_star / eps, lo, hi)
            u = self._u_T(T)
            M = u / np.sqrt(self.n7.gamma(T) * self.R * T)
            return dict(T=T, u=u, M=M)
        g = self.gas["gamma"]
        M = mach_from_area_ratio_vec(eps, g, sup)
        T = self.T0 / (1.0 + 0.5 * (g - 1.0) * M * M)
        return dict(T=T, u=M * np.sqrt(g * self.R * T), M=M)


def flow_through(X, R, Rt, q1d):
    """T_ft = integral of dx/u along the Q1D state (Simpson per polyline segment, wall radius linear in x;
    subsonic branch for x <= 0, supersonic for x > 0); L/U_exit reported alongside."""
    xm = 0.5 * (X[1:] + X[:-1])
    rm = 0.5 * (R[1:] + R[:-1])
    xs = np.concatenate([X, xm])
    rs = np.concatenate([R, rm])
    st = q1d.state((rs / Rt) ** 2, xs > 0.0)
    u = st["u"]
    n = len(X)
    inv0, inv1, invm = 1.0 / u[:n - 1], 1.0 / u[1:n], 1.0 / u[n:]
    integral = float(np.sum(np.diff(X) / 6.0 * (inv0 + 4.0 * invm + inv1)))
    L = float(X[-1] - X[0])
    ue = float(u[n - 1])
    return dict(integral_s=integral, L_over_Ue_s=L / ue, ratio_integral_over_L_Ue=integral / (L / ue),
                U_exit_m_s=ue, M_exit_q1d=float(st["M"][n - 1]), T_exit_q1d_k=float(st["T"][n - 1]),
                T_min_q1d_k=float(st["T"].min()), M_inlet_q1d=float(st["M"][0]),
                method=("integral of dx/u along the isentropic Q1D state at the polyline radius, composite Simpson "
                        "per segment; subsonic for x <= 0, supersonic for x > 0"))


def gas_model(p, gas=None):
    """Gas description used by the writer; constant gamma unless a NASA-7 frozen set is given."""
    if gas is None or gas.get("model", "constant_gamma") == "constant_gamma":
        g = float(p["gamma"]) if gas is None else float(gas["gamma"])
        W = float(p["mol_weight"]) if gas is None else float(gas.get("mol_weight", p["mol_weight"]))
        Rg = R_UNIVERSAL / W
        return dict(model="constant_gamma", gamma=g, mol_weight=W, R=Rg, cp=g * Rg / (g - 1.0), bc_gamma=g,
                    bc_gamma_policy="constant gamma of the gas", transport="const mu 0 (inviscid)")
    W = float(gas["mol_weight"])
    n7 = Nasa7(gas["nasa7"])
    T0 = float(p["T0_k"])
    gT0 = float(n7.gamma(np.array([T0]))[0])
    return dict(model="nasa7_frozen", gamma=gT0, mol_weight=W, R=R_UNIVERSAL / W, cp=None,
                nasa7=dict(gas["nasa7"]), bc_gamma=gT0,
                bc_gamma_policy=("gamma(T0) = cp(T0)/(cp(T0) - R) from the NASA-7 set, used as the constant gamma "
                                 "entry of totalPressure, totalTemperature and waveTransmissive; the realised inlet "
                                 "stagnation state is computed later from face data with the janaf gas"),
                transport="const mu 0 (inviscid)")


# --------------------------------------------------------------------------- face geometry
def poly_geometry(P):
    """Face centres and area vectors in the OpenFOAM convention: triangle formula for 3 points, otherwise a fan
    about the vertex mean with |n|-weighted triangle centroids (exact for planar faces)."""
    P = np.asarray(P, float)
    m = P.shape[1]
    if m == 3:
        return P.mean(axis=1), 0.5 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    fc = P.mean(axis=1)
    sN = np.zeros((P.shape[0], 3))
    sA = np.zeros(P.shape[0])
    sAc = np.zeros((P.shape[0], 3))
    for i in range(m):
        a, b = P[:, i], P[:, (i + 1) % m]
        n = np.cross(b - a, fc - a)
        an = np.linalg.norm(n, axis=1)
        sN += n
        sA += an
        sAc += an[:, None] * (a + b + fc)
    return sAc / (3.0 * sA[:, None]), 0.5 * sN


def _pts(x0, x1, r0, r1, u, v, w, half):
    x = x0 + u * (x1 - x0)
    r = r0 + u * (r1 - r0)
    return np.stack(np.broadcast_arrays(x, v * r * math.cos(half), v * (2.0 * w - 1.0) * r * math.sin(half)), -1)


def wall_face_table(X, R, nx, half):
    """Wall faces in expected blockMesh patch-face order (blocks in order, axial sub-faces i = 0..nx-1), vertices
    (a-, a+, b+, b-) as block.createBoundary y-max; area vectors outward from the fluid."""
    nx = np.asarray(nx, int)
    k = np.repeat(np.arange(len(X) - 1), nx)
    i = np.concatenate([np.arange(n) for n in nx])
    u0, u1 = i / nx[k], (i + 1) / nx[k]
    x0, x1, r0, r1 = X[k], X[k + 1], R[k], R[k + 1]
    a_m, a_p = _pts(x0, x1, r0, r1, u0, 1.0, 0.0, half), _pts(x0, x1, r0, r1, u0, 1.0, 1.0, half)
    b_p, b_m = _pts(x0, x1, r0, r1, u1, 1.0, 1.0, half), _pts(x0, x1, r0, r1, u1, 1.0, 0.0, half)
    C, Sf = poly_geometry(np.stack([a_m, a_p, b_p, b_m], axis=1))
    xa, ra = x0 + u0 * (x1 - x0), r0 + u0 * (r1 - r0)
    xb, rb = x0 + u1 * (x1 - x0), r0 + u1 * (r1 - r0)
    return dict(x_a_m=xa, r_a_m=ra, x_b_m=xb, r_b_m=rb, Sf_m2=Sf, centre_m=C, block_index=k.astype(np.int64),
                sub_face_index=i.astype(np.int64))


def end_faces(X, R, nr, half, which):
    """Inlet (x-min, outward -x) or outlet (x-max, outward +x) faces in radial order j = 0..nr-1."""
    j = np.arange(nr)
    if which == "inlet":
        x0, x1, r0, r1, u = X[0], X[1], R[0], R[1], 0.0
        quads = [_pts(x0, x1, r0, r1, u, j / nr, 0.0, half), _pts(x0, x1, r0, r1, u, j / nr, 1.0, half),
                 _pts(x0, x1, r0, r1, u, (j + 1) / nr, 1.0, half), _pts(x0, x1, r0, r1, u, (j + 1) / nr, 0.0, half)]
    else:
        x0, x1, r0, r1, u = X[-2], X[-1], R[-2], R[-1], 1.0
        quads = [_pts(x0, x1, r0, r1, u, j / nr, 0.0, half), _pts(x0, x1, r0, r1, u, (j + 1) / nr, 0.0, half),
                 _pts(x0, x1, r0, r1, u, (j + 1) / nr, 1.0, half), _pts(x0, x1, r0, r1, u, j / nr, 1.0, half)]
    P = np.stack(quads, axis=1)
    C = np.empty((nr, 3))
    Sf = np.empty((nr, 3))
    tri = P[:1][:, [0, 2, 3]] if which == "inlet" else P[:1][:, [0, 1, 2]]
    C[:1], Sf[:1] = poly_geometry(tri)
    C[1:], Sf[1:] = poly_geometry(P[1:])
    return C, Sf


def boundary_closure(X, R, nx, nr, half):
    """Closed-surface check over inlet, outlet, wall and both wedge planes (axis faces collapse to edges)."""
    wt = wall_face_table(X, R, nx, half)
    Ci, Si = end_faces(X, R, nr, half, "inlet")
    Co, So = end_faces(X, R, nr, half, "outlet")
    total = Si.sum(0) + So.sum(0) + wt["Sf_m2"].sum(0)
    mag = np.abs(np.linalg.norm(Si, axis=1)).sum() + np.linalg.norm(So, axis=1).sum() + \
        np.linalg.norm(wt["Sf_m2"], axis=1).sum()
    jj = np.arange(nr)
    for k in range(len(X) - 1):
        ii = np.arange(int(nx[k]))
        uu0, vv0 = np.meshgrid(ii / nx[k], jj / nr, indexing="ij")
        uu1, vv1 = np.meshgrid((ii + 1) / nx[k], (jj + 1) / nr, indexing="ij")
        args = (X[k], X[k + 1], R[k], R[k + 1])
        for w, order in ((0.0, ((0, 0), (0, 1), (1, 1), (1, 0))), (1.0, ((0, 0), (1, 0), (1, 1), (0, 1)))):
            U = (uu0, uu1)
            Vv = (vv0, vv1)
            P = np.stack([_pts(*args, U[a], Vv[b], w, half).reshape(-1, 3) for a, b in order], axis=1)
            _, Sw = poly_geometry(P)
            total = total + Sw.sum(0)
            mag += np.linalg.norm(Sw, axis=1).sum()
    expected = (R[0] ** 2 - R[-1] ** 2) * math.sin(2.0 * half) / 2.0
    wall_sx = float(wt["Sf_m2"][:, 0].sum())
    return dict(closed_surface_sum_m2=[float(v) for v in total], closed_surface_abs_sum_m2=float(mag),
                closed_surface_rel=float(np.linalg.norm(total) / mag),
                wall_sum_Sf_x_m2=wall_sx, wall_sum_Sf_x_expected_m2=float(expected),
                wall_sum_Sf_x_rel_err=float(abs(wall_sx - expected) / abs(expected)) if expected != 0 else None,
                wall_min_n_r=float((wt["Sf_m2"][:, 1] / np.linalg.norm(wt["Sf_m2"], axis=1)).min()),
                wall_max_abs_Sf_z_rel=float(np.max(np.abs(wt["Sf_m2"][:, 2]) / np.linalg.norm(wt["Sf_m2"], axis=1))),
                inlet_area_m2=float(-Si[:, 0].sum()), outlet_area_m2=float(So[:, 0].sum()),
                inlet_normals_negative_x=bool(np.all(Si[:, 0] < 0)), outlet_normals_positive_x=bool(np.all(So[:, 0] > 0)),
                n_wall_faces=int(len(wt["Sf_m2"])), n_inlet_faces=int(nr), n_outlet_faces=int(nr))


def npz_bytes(arrays):
    """Deterministic .npz (fixed zip timestamps, stored entries, sorted names)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            b = io.BytesIO()
            np.lib.format.write_array(b, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zf.writestr(info, b.getvalue())
    return buf.getvalue()


# --------------------------------------------------------------------------- rendering
def vertices_of(X, R, half):
    V = []
    for x, r in zip(X, R):
        V.append((x, 0.0, 0.0))
        V.append((x, r * math.cos(half), -r * math.sin(half)))
        V.append((x, r * math.cos(half), r * math.sin(half)))
    return V


def blocks_of(N):
    out = []
    for k in range(N):
        a0, a1 = 3 * k, 3 * (k + 1)
        out.append((a0, a1, a1 + 1, a0 + 1, a0, a1, a1 + 2, a0 + 2))
    return out


def faces_of(N):
    wall = [(3 * k + 1, 3 * k + 2, 3 * (k + 1) + 2, 3 * (k + 1) + 1) for k in range(N)]
    front = [(3 * k, 3 * k + 1, 3 * (k + 1) + 1, 3 * (k + 1)) for k in range(N)]
    back = [(3 * k, 3 * (k + 1), 3 * (k + 1) + 2, 3 * k + 2) for k in range(N)]
    inlet = [(0, 1, 2, 0)]
    outlet = [(3 * N, 3 * N + 1, 3 * N + 2, 3 * N)]
    return dict(inlet=inlet, outlet=outlet, wall=wall, wedgeFront=front, wedgeBack=back)


def render_block_mesh(V, B, nx, nr, F):
    vl = "\n".join(f"    ({fmt(x)} {fmt(y)} {fmt(z)})" for x, y, z in V)
    bl = "\n".join(f"    hex ({' '.join(str(i) for i in b)}) ({n} {nr} 1) simpleGrading (1 1 1)"
                   for b, n in zip(B, nx))
    types = dict(inlet="patch", outlet="patch", wall="wall", wedgeFront="wedge", wedgeBack="wedge")

    def patch(name):
        fl = "\n".join(f"            ({' '.join(str(i) for i in f)})" for f in F[name])
        return f"    {name}\n    {{\n        type {types[name]};\n        faces\n        (\n{fl}\n        );\n    }}\n"
    bnd = "\n".join(patch(nm) for nm in PATCHES)
    return (foam_header("blockMeshDict", "dictionary") + "convertToMeters 1;\n\nvertices\n(\n" + vl + "\n);\n\n"
            "blocks\n(\n" + bl + "\n);\n\ndefaultPatch\n{\n    type empty;\n}\n\nboundary\n(\n" + bnd + ");\n" + FOOTER)


def render_control(end_time, write_interval, delta_t, adjust=True, write_control="adjustableRunTime", max_co=0.2):
    wi = str(int(write_interval)) if write_control == "timeStep" else fmt(write_interval)
    return foam_header("controlDict", "dictionary", "system") + f"""solver          shockFluid;

startFrom       latestTime;

startTime       0;

stopAt          endTime;

endTime         {fmt(end_time)};

deltaT          {fmt(delta_t)};

writeControl    {write_control};

writeInterval   {wi};

cycleWrite      0;

writeFormat     ascii;

writePrecision  15;

writeCompression off;

timeFormat      general;

timePrecision   8;

adjustTimeStep  {"yes" if adjust else "no"};

maxCo           {fmt(max_co)};

maxDeltaT       1;

runTimeModifiable yes;
""" + FOOTER


def render_schemes():
    return foam_header("fvSchemes", "dictionary", "system") + """fluxScheme      Kurganov;

ddtSchemes
{
    default         Euler;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;

    reconstruct(rho) vanLeer;
    reconstruct(U)  vanLeerV;
    reconstruct(T)  vanLeer;
}

snGradSchemes
{
    default         corrected;
}
""" + FOOTER


def render_solution():
    return foam_header("fvSolution", "dictionary", "system") + """solvers
{
    "(rho|rhoU|rhoE).*"
    {
        solver          diagonal;
    }

    "U.*"
    {
        solver          smoothSolver;
        smoother        GaussSeidel;
        nSweeps         2;
        tolerance       1e-10;
        relTol          0;
    }

    "e.*"
    {
        $U;
        tolerance       1e-10;
        relTol          0;
    }
}

PIMPLE
{}
""" + FOOTER


def render_physical(cp, W):
    return foam_header("physicalProperties", "dictionary", "constant") + f"""thermoType
{{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}

mixture
{{
    specie
    {{
        molWeight       {fmt(W)};
    }}
    thermodynamics
    {{
        Cp              {fmt(cp)};
        hf              0;
    }}
    transport
    {{
        mu              0;
        Pr              1;
    }}
}}
""" + FOOTER


def render_physical_janaf(nasa7, W):
    lo = " ".join(fmt_exact(c) for c in nasa7["low"])
    hi = " ".join(fmt_exact(c) for c in nasa7["high"])
    return foam_header("physicalProperties", "dictionary", "constant") + f"""thermoType
{{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          janaf;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}

mixture
{{
    specie
    {{
        molWeight       {fmt(W)};
    }}
    thermodynamics
    {{
        Tlow            {fmt_exact(nasa7["Tlow"])};
        Thigh           {fmt_exact(nasa7["Thigh"])};
        Tcommon         {fmt_exact(nasa7["Tcommon"])};
        lowCpCoeffs     ( {lo} );
        highCpCoeffs    ( {hi} );
    }}
    transport
    {{
        mu              0;
        Pr              1;
    }}
}}
""" + FOOTER


def render_momentum():
    return foam_header("momentumTransport", "dictionary", "constant") + "simulationType  laminar;\n" + FOOTER


def render_field(name, cls, dims, internal, bcs):
    body = []
    for patch in PATCHES + ("defaultFaces",):
        entries = bcs[patch]
        lines = "".join(f"        {k:<16}{v};\n" for k, v in entries)
        body.append(f"    {patch}\n    {{\n{lines}    }}\n")
    return (foam_header(name, cls, "0") + f"dimensions      {dims};\n\ninternalField   {internal};\n\n"
            "boundaryField\n{\n" + "\n".join(body) + "}\n" + FOOTER)


def nonuniform(values, vector=False, digits=None):
    """nonuniform List<scalar|vector>.  digits None: fmt (15 significant digits, exact boundary data); an integer:
    that many significant digits (initial fields, template v2)."""
    if digits is not None:
        a = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError("non-finite list value")
        spec = f".{int(digits)}g"

        def f_(v):
            return "0" if v == 0.0 else format(v, spec)
        if vector:
            items = "\n".join("(" + " ".join(f_(c) for c in row) + ")" for row in a.tolist())
        else:
            items = "\n".join(f_(v) for v in a.tolist())
        return f"nonuniform List<{'vector' if vector else 'scalar'}> \n{len(a)}\n(\n{items}\n)\n"
    if vector:
        items = "\n".join("(" + " ".join(fmt(c) for c in v) + ")" for v in values)
        return f"nonuniform List<vector> \n{len(values)}\n(\n{items}\n)\n"
    items = "\n".join(fmt(v) for v in values)
    return f"nonuniform List<scalar> \n{len(values)}\n(\n{items}\n)\n"


INTERNAL_LIST_RE = re.compile(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n(\d+)\n\((.*?)\n\)\n;",
                              re.S)


def strip_internal_list(text):
    """(text with a nonuniform internalField replaced by 'uniform 0', (kind, declared n, n entries)) so that the
    dictionary checks do not tokenise large initial fields; (text, None) when the internal field is uniform."""
    m = INTERNAL_LIST_RE.search(text)
    if m is None:
        return text, None
    body = m.group(3).strip("\n")
    n_items = 0 if not body else body.count("\n") + 1
    return (text[:m.start()] + "internalField   uniform 0;" + text[m.end():],
            (m.group(1), int(m.group(2)), n_items))


def field_bcs(p, inlet=None, outlet=None):
    """Boundary entries.  inlet: matched-family face lists (fixedValue) or None (total conditions).  outlet: dict
    with the initial outlet face values p (nr) and U (nr x 3) from the Q1D initial state (template v2), else the
    uniform v1 values."""
    g = fmt(p.get("bc_gamma", p["gamma"]))
    p0, T0, pi = fmt(p["p0_pa"]), fmt(p["T0_k"]), fmt(p["p_init_over_p0"] * p["p0_pa"])
    out_p = f"uniform {pi}" if outlet is None else nonuniform(outlet["p"])
    out_U = "uniform (0 0 0)" if outlet is None else nonuniform(outlet["U"], vector=True)
    wedge = [("type", "wedge")]
    empty = [("type", "empty")]
    if inlet is None:
        Pi = [("type", "totalPressure"), ("rho", "none"), ("psi", "psi"), ("gamma", g),
              ("p0", f"uniform {p0}"), ("value", f"uniform {p0}")]
        Ti = [("type", "totalTemperature"), ("gamma", g), ("T0", f"uniform {T0}"), ("value", f"uniform {T0}")]
        # F1 (template v2): swirl-free inlet.  directionMixed with valueFraction zz = 1 fixes the out-of-wedge
        # component U_z (circumferential at the inlet face centres, vertices_of) to 0 and extrapolates U_x and U_y
        # (meridional pitch extrapolated: project choice).  A zeroGradient U lets every inflow face carry its own
        # cell's swirl, which the wedge spin-up term -rho W U_r/r then compounds at |U_r|/r in the convergent.
        Ui = [("type", "directionMixed"), ("refValue", "uniform (0 0 0)"), ("refGradient", "uniform (0 0 0)"),
              ("valueFraction", "uniform (0 0 0 0 0 1)"), ("value", "uniform (0 0 0)")]
    else:
        Pi = [("type", "fixedValue"), ("value", nonuniform(inlet["p"]))]
        Ti = [("type", "fixedValue"), ("value", nonuniform(inlet["T"]))]
        Ui = [("type", "fixedValue"), ("value", nonuniform(inlet["U"], vector=True))]
    P = dict(inlet=Pi,
             outlet=[("type", "waveTransmissive"), ("field", "p"), ("psi", "psi"), ("gamma", g),
                     ("value", out_p)],
             wall=[("type", "zeroGradient")], wedgeFront=wedge, wedgeBack=wedge, defaultFaces=empty)
    T = dict(inlet=Ti, outlet=[("type", "zeroGradient")], wall=[("type", "zeroGradient")], wedgeFront=wedge,
             wedgeBack=wedge, defaultFaces=empty)
    U = dict(inlet=Ui,
             outlet=[("type", "inletOutlet"), ("inletValue", "uniform (0 0 0)"), ("value", out_U)],
             wall=[("type", "slip")], wedgeFront=wedge, wedgeBack=wedge, defaultFaces=empty)
    return P, T, U


_ALLRUN_CHECKS = f"""
mesh_ok()
{{
    grep -Eq '{END_ERE}' log.blockMesh && ! grep -q '{FOAM_FATAL}' log.blockMesh
}}

check_ok()
{{
    grep -Eq '{CHECKMESH_OK_ERE}' log.checkMesh && ! grep -Eq '{CHECKMESH_FAILED_ERE}' log.checkMesh
}}
"""


def render_allrun():
    return """#!/bin/sh
cd "$(dirname "$0")" || exit 1

if [ "${WM_PROJECT_VERSION:-}" != "13" ]; then
    echo "This case targets OpenFOAM Foundation v13 (tag version-13)." >&2
    exit 2
fi

. "$WM_PROJECT_DIR/bin/tools/RunFunctions"
""" + _ALLRUN_CHECKS + """
runApplication blockMesh || { echo "blockMesh failed (log.blockMesh)" >&2; exit 3; }
mesh_ok || { echo "blockMesh did not finish cleanly (log.blockMesh)" >&2; exit 3; }

runApplication checkMesh -allTopology -allGeometry || { echo "checkMesh failed (log.checkMesh)" >&2; exit 4; }
check_ok || { echo "checkMesh reported failed checks (log.checkMesh); checkMesh returns 0 regardless" >&2; exit 4; }

runApplication foamRun || { echo "foamRun failed (log.foamRun)" >&2; exit 5; }
if grep -q '""" + FOAM_FATAL + """' log.foamRun; then
    echo "foamRun log contains a fatal error (log.foamRun)" >&2
    exit 5
fi
"""


def render_allclean():
    return """#!/bin/sh
cd "$(dirname "$0")" || exit 1

. "$WM_PROJECT_DIR/bin/tools/CleanFunctions"

cleanCase
"""


def render_decompose(n):
    return foam_header("decomposeParDict", "dictionary", "system") + f"""numberOfSubdomains {n};

method          scotch;
""" + FOOTER


# Slurm wall-time basis (fix-up of review MAJOR-3): maxCo 0.2 raised the step counts 2.5x, so a fixed 24 h limit
# times out the L3 cases.  The job length is derived from the step estimate and long runs are chained.
SLURM_BASIS = dict(
    throughput_cell_steps_per_rank_s=5.14e5,
    throughput_source=("MEASURED /scratch/rrs/exp/C_V3_L1 (XPS i7-13700H, 6 ranks, mpirun --bind-to core): 224,635 "
                       "steps x 31,456 cells / (6 x 2292 s); cluster per-core speed NOT measured"),
    safety_factor=2.0,
    safety_basis=("INFERENCE: covers the ~10 % optimistic dt estimate (MEASURED L1 0.91, L2 0.90) and an "
                  "unmeasured cluster core up to ~1.8x slower than the XPS P-core"),
    max_job_h=24.0, max_job_basis="the previous template's limit; the site maximum is UNVERIFIED",
    stop_margin_fraction=0.1, stop_margin_min_s=900)


def slurm_plan(n_cells, n_steps, n_ranks, basis=None):
    """Per-job wall time and expected number of chained jobs for one case."""
    b = dict(SLURM_BASIS, **(basis or {}))
    est_s = float(n_steps) * float(n_cells) / (float(n_ranks) * b["throughput_cell_steps_per_rank_s"])
    need_s = b["safety_factor"] * est_s
    job_s = need_s / (1.0 - b["stop_margin_fraction"]) + b["stop_margin_min_s"]
    job_s = int(min(b["max_job_h"] * 3600.0, max(3600.0, 900.0 * math.ceil(job_s / 900.0))))
    margin_s = int(max(b["stop_margin_min_s"], b["stop_margin_fraction"] * job_s))
    n_jobs = max(1, int(math.ceil(need_s / (job_s - margin_s))))
    return dict(estimated_run_s=est_s, required_with_safety_s=need_s, job_time_s=job_s,
                job_time_hms="%d:%02d:%02d" % (job_s // 3600, job_s % 3600 // 60, job_s % 60),
                stop_margin_s=margin_s, expected_jobs=n_jobs, max_jobs=2 * n_jobs + 2, n_ranks=int(n_ranks),
                n_cells=int(n_cells), n_steps=float(n_steps), basis=b)


def render_slurm(case_id, n, plan=None):
    plan = plan or slurm_plan(1, 1, n)
    return f"""#!/bin/bash
#SBATCH --job-name={case_id}
#SBATCH --ntasks={n}
#SBATCH --time={plan["job_time_hms"]}
# UNVERIFIED site-specific template: load or source OpenFOAM Foundation v13 below before use.
# module load openfoam/13
# Wall time: {plan["estimated_run_s"] / 3600.0:.2f} h estimated ({plan["n_steps"]:.4g} steps x {plan["n_cells"]} cells,
# {plan["basis"]["throughput_cell_steps_per_rank_s"]:.3g} cell-steps/s per rank MEASURED on the XPS), x{plan["basis"]["safety_factor"]:g} safety,
# about {plan["expected_jobs"]} chained job(s) of {plan["job_time_hms"]}.  Each job sets stopAt writeNow {plan["stop_margin_s"]} s before its
# limit (controlDict runTimeModifiable yes), then resubmits this script, which restarts from processor*/<latest>
# (startFrom latestTime) without rerunning blockMesh or decomposePar.  Local use: RAOSIM_LAUNCHER="mpirun -np N"
# RAOSIM_RESUBMIT=bash RAOSIM_JOB_S=<s> bash run_slurm.sbatch
set -eu
cd "${{SLURM_SUBMIT_DIR:-$(dirname "$0")}}"
if [ "${{WM_PROJECT_VERSION:-}}" != "13" ]; then
    echo "OpenFOAM Foundation v13 environment not loaded" >&2
    exit 2
fi
LAUNCH="${{RAOSIM_LAUNCHER:-srun}}"
RESUBMIT="${{RAOSIM_RESUBMIT:-sbatch}}"
JOB_S="${{RAOSIM_JOB_S:-{plan["job_time_s"]}}}"
MARGIN_S="${{RAOSIM_MARGIN_S:-{plan["stop_margin_s"]}}}"
MAX_JOBS="${{RAOSIM_MAX_JOBS:-{plan["max_jobs"]}}}"
set_stop_at()
{{
    sed -i "s/^stopAt .*/stopAt          $1;/" system/controlDict
}}
latest_time()
{{
    ls -1 processor0 2>/dev/null | grep -E '^[0-9][0-9.eE+-]*$' | sort -g | tail -n 1
}}
if [ -d processor0 ]; then
    echo "restart: processor0/ exists; skipping blockMesh, checkMesh and decomposePar (latest time $(latest_time))"
else
    blockMesh > log.blockMesh 2>&1
    if ! grep -Eq '{END_ERE}' log.blockMesh || grep -q '{FOAM_FATAL}' log.blockMesh; then
        echo "blockMesh did not finish cleanly (log.blockMesh)" >&2
        exit 3
    fi
    checkMesh -allTopology -allGeometry > log.checkMesh 2>&1
    if grep -Eq '{CHECKMESH_FAILED_ERE}' log.checkMesh || ! grep -Eq '{CHECKMESH_OK_ERE}' log.checkMesh; then
        echo "checkMesh reported failed checks (log.checkMesh); checkMesh returns 0 regardless" >&2
        exit 4
    fi
    decomposePar > log.decomposePar 2>&1
    rm -f .raosim_job .raosim_stop_requested
    : > log.foamRun
fi
job=$(( $(cat .raosim_job 2>/dev/null || echo 0) + 1 ))
echo "$job" > .raosim_job
if [ "$job" -gt "$MAX_JOBS" ]; then
    echo "chained-job limit $MAX_JOBS reached" >&2
    exit 6
fi
t_before=$(latest_time)
set_stop_at endTime
rm -f .raosim_stop_requested
(
    trap 'kill "$s" 2>/dev/null; exit 0' TERM
    sleep $((JOB_S - MARGIN_S)) & s=$!
    wait "$s"
    touch .raosim_stop_requested
    set_stop_at writeNow
) &
watcher=$!
echo "=== job $job start $(date -u +%FT%TZ) from time ${{t_before:-0}}" >> log.foamRun
$LAUNCH foamRun -parallel >> log.foamRun 2>&1
kill "$watcher" 2>/dev/null || true
wait "$watcher" 2>/dev/null || true
set_stop_at endTime
if grep -q '{FOAM_FATAL}' log.foamRun; then
    echo "foamRun log contains a fatal error (log.foamRun)" >&2
    exit 5
fi
if [ -f .raosim_stop_requested ]; then
    rm -f .raosim_stop_requested
    if [ "$(latest_time)" = "$t_before" ]; then
        echo "no new time directory in job $job; not resubmitting" >&2
        exit 7
    fi
    $RESUBMIT run_slurm.sbatch
    exit 0
fi
reconstructPar > log.reconstructPar 2>&1
"""


def sample_points(X, R, half, rt=None):
    xs = X[-1] - 0.1 * (X[-1] - X[-2])
    rw = float(np.interp(xs, X, R)) * math.cos(half)
    eps = 1e-4 * (R.min() if rt is None else rt)
    return dict(exit_start=(xs, eps, 0.0), exit_end=(xs, 0.999 * rw, 0.0),
                axis_start=(X[0] + 1e-3 * (X[-1] - X[0]), eps, 0.0), axis_end=(X[-1] - 1e-3 * (X[-1] - X[0]), eps, 0.0))


def _surface_object(name, patch, control, interval):
    wi = str(int(interval)) if control == "timeStep" else fmt(interval)
    return f"""{name}
{{
    type            surfaces;
    libs            ("libsampling.so");
    writeControl    {control};
    writeInterval   {wi};
    surfaceFormat   vtk;
    writeFormat     ascii;
    interpolationScheme cellPoint;
    fields          (p T U rho);
    surfaces
    {{
        {patch}
        {{
            type        patch;
            patches     ({patch});
            interpolate false;
        }}
    }}
}}
"""


def _fo(name, entries):
    body = "".join(f"    {k:<16}{v};\n" for k, v in entries)
    return f"{name}\n{{\n{body}}}\n"


_LIB = ("libs", '("libfieldFunctionObjects.so")')
_EVERY_STEP = (("writeControl", "timeStep"), ("writeInterval", "1"))


def monitor_functions(every=10):
    """Template v2 monitors (fix F4), in execution order (functionObjectList.C:394-408 executes then writes each
    object in list order; timeControl.C:262-268 fires timeStep controls on timeIndex % interval == 0, so objects
    with the same interval act on the same steps).

    Every step: inlet/outlet momentum flux sum(phi U) and pressure integral, the uniform-ex pEx chain and the wall
    axial pressure force W_x (CF_wall = (J_in - W_x)/(p0 A*)).  Every `every` steps: U components, magSqr(Uz), the
    swirl max and volume-mean square, min T and p, and the inlet area-average U (flow-angle and inlet U_z monitor).
    volFieldValue needs cellZone all (generatedCellZone.C:156)."""
    n = str(int(every))
    sfv = (("type", "surfaceFieldValue"), _LIB)
    out = []
    for side in ("inlet", "outlet"):
        out.append(_fo(f"{side}J", sfv + (("patch", side), ("operation", "sum"), ("weightField", "phi"),
                                          ("fields", "(U)"), ("writeFields", "false")) + _EVERY_STEP))
        out.append(_fo(f"{side}P", sfv + (("patch", side), ("operation", "areaIntegrate"), ("fields", "(p)"),
                                          ("writeFields", "false")) + _EVERY_STEP))
    out.append(_fo("exU", (("type", "uniform"), _LIB, ("fieldType", "volVectorField"), ("field", "ex"),
                           ("dimensions", "[0 0 0 0 0 0 0]"), ("value", "(1 0 0)"), ("executeControl", "timeStep"),
                           ("executeInterval", "1"), ("writeControl", "writeTime"))))
    out.append(_fo("pEx", (("type", "multiply"), _LIB, ("fields", "(ex p)"), ("result", "pEx"),
                           ("executeControl", "timeStep"), ("executeInterval", "1"), ("writeControl", "writeTime"))))
    out.append(_fo("wallFxProbe", sfv + (("patch", "wall"), ("fields", "(pEx)"), ("operation", "areaNormalIntegrate"),
                                         ("writeFields", "false")) + _EVERY_STEP))
    exe = (("executeControl", "timeStep"), ("executeInterval", n))
    wr = (("writeControl", "timeStep"), ("writeInterval", n))
    out.append(_fo("UzComponents", (("type", "components"), _LIB, ("field", "U")) + exe
                   + (("writeControl", "writeTime"),)))
    out.append(_fo("UzSqr", (("type", "magSqr"), _LIB, ("field", "Uz")) + exe + (("writeControl", "writeTime"),)))
    vfv = (("type", "volFieldValue"), _LIB, ("cellZone", "all"), ("writeFields", "false"))
    out.append(_fo("swirlMax", vfv + (("fields", "(Uz)"), ("operation", "maxMag")) + exe + wr))
    out.append(_fo("swirlMeanSqr", vfv + (("fields", "(magSqr(Uz))"), ("operation", "volAverage")) + exe + wr))
    out.append(_fo("Tmin", vfv + (("fields", "(T p)"), ("operation", "min")) + exe + wr))
    out.append(_fo("inletU", sfv + (("patch", "inlet"), ("operation", "areaAverage"), ("fields", "(U)"),
                                    ("writeFields", "false")) + exe + wr))
    return "\n" + "\n".join(out)


MONITOR_NAMES = ("inletJ", "inletP", "outletJ", "outletP", "exU", "pEx", "wallFxProbe", "UzComponents", "UzSqr",
                 "swirlMax", "swirlMeanSqr", "Tmin", "inletU")


def render_functions(X, R, half, rt=None, surface_control=("writeTime", 1), probe=False, monitor_every=10):
    sp = sample_points(X, R, half, rt)

    def pt(v):
        return "(" + " ".join(fmt(c) for c in v) + ")"
    ctl, iv = surface_control
    surf = "\n".join(_surface_object(n, pa, ctl, iv) for n, pa in (("inletSurface", "inlet"), ("outletSurface", "outlet"),
                                                                   ("wallSurface", "wall")))
    return foam_header("functions", "dictionary", "system") + f"""#includeFunc patchFlowRate(name=inletMassFlow, patch=inlet)

#includeFunc patchFlowRate(name=outletMassFlow, patch=outlet)

#includeFunc patchIntegrate(name=wallPressureIntegral, patch=wall, fields=(p))

#includeFunc MachNo

#includeFunc grad(name=gradp, field=p, result=gradp)

#includeFunc writeCellCentres

#includeFunc graphUniform
(
    name=exitPlaneLine,
    start={pt(sp["exit_start"])},
    end={pt(sp["exit_end"])},
    nPoints=401,
    fields=(p T U rho),
    axis=y
)

#includeFunc graphUniform
(
    name=axisLine,
    start={pt(sp["axis_start"])},
    end={pt(sp["axis_end"])},
    nPoints=2001,
    fields=(p T U rho),
    axis=x
)

{surf}""" + monitor_functions(monitor_every) + FOOTER


def output_contract(surface_control, probe=False, monitor_every=10):
    """Declared function-object outputs (cfd_output_contract) with expected relative paths."""
    ctl, iv = surface_control
    sfv = ("surfaceFieldValue", "timeStep", 1)
    out = [dict(name="inletMassFlow", type="surfaceFieldValue (patchFlowRate)", write_control=sfv[1],
                write_interval=sfv[2], expected_relative_paths=["postProcessing/inletMassFlow/<startTime>/"
                                                                "surfaceFieldValue.dat"],
                evidence="etc patchFlowRate:15-21, surfaceValue.cfg:9-15; file name UNVERIFIED"),
           dict(name="outletMassFlow", type="surfaceFieldValue (patchFlowRate)", write_control=sfv[1],
                write_interval=sfv[2], expected_relative_paths=["postProcessing/outletMassFlow/<startTime>/"
                                                                "surfaceFieldValue.dat"],
                evidence="etc patchFlowRate:15-21, surfaceValue.cfg:9-15; file name UNVERIFIED"),
           dict(name="wallPressureIntegral", type="surfaceFieldValue (patchIntegrate, areaIntegrate p)",
                write_control=sfv[1], write_interval=sfv[2],
                expected_relative_paths=["postProcessing/wallPressureIntegral/<startTime>/surfaceFieldValue.dat"],
                evidence="etc patchIntegrate:13-19; stationarity monitor only (scalar integral of p|dA|)"),
           dict(name="MachNo", type="MachNo", write_control="writeTime", write_interval=None,
                expected_relative_paths=["<writeTime>/Ma"], evidence="etc MachNo:13-20; MachNo.C:87"),
           dict(name="gradp", type="grad", write_control="writeTime", write_interval=None,
                expected_relative_paths=["<writeTime>/gradp"], evidence="etc grad:13-19; fieldExpression.C:53-56"),
           dict(name="writeCellCentres", type="writeCellCentres", write_control="writeTime", write_interval=None,
                expected_relative_paths=["<writeTime>/C", "<writeTime>/Ccx", "<writeTime>/Ccy", "<writeTime>/Ccz"],
                evidence="etc writeCellCentres:15-19; writeCellCentres.C:71-114"),
           dict(name="exitPlaneLine", type="sets (graphUniform, raw)", write_control="writeTime", write_interval=None,
                expected_relative_paths=["postProcessing/exitPlaneLine/<writeTime>/line*"],
                evidence="graphUniform.cfg:9-21; sampledSets.C:96-100, 249-250; extension UNVERIFIED",
                station="x = x_E - delta, delta = 0.1 x (last block length), from r = 1e-4 R_t to 0.999 r_wall cos(h)",
                note="U_z on this cellPoint line is NOT a swirl diagnostic (wedge point-field removal); use swirlMax, "
                     "swirlMeanSqr and inletU"),
           dict(name="axisLine", type="sets (graphUniform, raw)", write_control="writeTime", write_interval=None,
                expected_relative_paths=["postProcessing/axisLine/<writeTime>/line*"],
                evidence="graphUniform.cfg:9-21; sampledSets.C:96-100, 249-250; extension UNVERIFIED",
                station="r = 1e-4 R_t, x from x_in + 1e-3 L to x_E - 1e-3 L",
                note="U_z on this cellPoint line is NOT a swirl diagnostic")]
    for n, pa in (("inletSurface", "inlet"), ("outletSurface", "outlet"), ("wallSurface", "wall")):
        out.append(dict(name=n, type="surfaces (patch, vtk ascii, interpolate false; fields p T U rho)",
                        write_control=ctl, write_interval=iv,
                        expected_relative_paths=[f"postProcessing/{n}/<time>/{pa}.vtk"],
                        evidence="surface.cfg:9-16; sampledSurfaces.C:168-173, 357, 376; vtkSurfaceWriter.C:70"))
    sfv_path = "postProcessing/{}/<startTime>/surfaceFieldValue.dat"
    vfv_path = "postProcessing/{}/<startTime>/volFieldValue.dat"
    ev = "installed /opt/openfoam13 surfaceFieldValue.C / volFieldValue.C; runtime-exercised in L2fixR (UNVERIFIED)"
    for name, what in (("inletJ", "sum(phi U) on inlet (momentum flux, outward S_f)"),
                       ("inletP", "areaIntegrate(p) on inlet"),
                       ("outletJ", "sum(phi U) on outlet (momentum flux, outward S_f)"),
                       ("outletP", "areaIntegrate(p) on outlet")):
        out.append(dict(name=name, type=f"surfaceFieldValue ({what})", write_control="timeStep", write_interval=1,
                        expected_relative_paths=[sfv_path.format(name)], evidence=ev, monitor=True))
    out += [dict(name="exU", type="uniform (volVectorField ex = (1 0 0))", write_control="writeTime",
                 write_interval=None, expected_relative_paths=["<writeTime>/ex"],
                 evidence="installed uniform.C:137-140 (UNVERIFIED); replaces the v1 readFields probe", monitor=True),
            dict(name="pEx", type="multiply (ex p)", write_control="writeTime", write_interval=None,
                 expected_relative_paths=["<writeTime>/pEx"], evidence="multiply.C:75", monitor=True),
            dict(name="wallFxProbe", type="surfaceFieldValue (areaNormalIntegrate pEx on wall)",
                 write_control="timeStep", write_interval=1,
                 expected_relative_paths=[sfv_path.format("wallFxProbe")],
                 evidence="surfaceFieldValue.C:87, 480-484; W_x per step for CF_wall", monitor=True),
            dict(name="UzComponents", type="components (U -> Ux Uy Uz)", write_control="writeTime",
                 write_interval=None, expected_relative_paths=["<writeTime>/Uz"],
                 evidence="installed components FO; executes every monitor interval", monitor=True),
            dict(name="UzSqr", type="magSqr (Uz)", write_control="writeTime", write_interval=None,
                 expected_relative_paths=[],
                 evidence=("writes magSqr(Uz) at write times (not checked); the monitors also write ex, pEx, Ux, Uy, "
                           "Uz into write times, which the extractors ignore"), monitor=True)]
    for name, what in (("swirlMax", "maxMag(Uz)"), ("swirlMeanSqr", "volAverage(magSqr(Uz))"),
                       ("Tmin", "min(T), min(p)")):
        out.append(dict(name=name, type=f"volFieldValue ({what}, cellZone all)", write_control="timeStep",
                        write_interval=monitor_every, expected_relative_paths=[vfv_path.format(name)], evidence=ev,
                        monitor=True))
    out.append(dict(name="inletU", type="surfaceFieldValue (areaAverage U on inlet; flow angle and inlet U_z)",
                    write_control="timeStep", write_interval=monitor_every,
                    expected_relative_paths=[sfv_path.format("inletU")], evidence=ev, monitor=True))
    return out


def timestep_estimate(X, R, nx, nr, half, p, Rt, end_time, max_co=None):
    """A-priori minimum time step of the shockFluid Courant control along the 1-D isentropic state (template v2).

    shockFluid: Co = 0.5 sum_f(amaxSf)/V dt (shockFluid.C:50-56, 202-205) with the Kurganov amaxSf
    (fluxPredictor.C:92-125) = (|u_n| + c)|S|/2 at a subsonic face, |u_n||S| at a supersonic face and c|S|/2 on the
    radial and wedge faces (u_n = 0 there); wedge faces enter the sum (fvcSurfaceIntegrate.C:194-210).  Per cell:
    Co/dt = f/dx + 0.25 c s_r/V + 0.5 c dx dr/V with f = 0.5(|u| + c) (M < 1) or |u| (M >= 1), s_r the sum of the
    two radial face areas; the last (wedge) term only for 'with_wedge_faces'.  dt_min = maxCo / max(Co/dt)."""
    max_co = float(p.get("max_co", DEFAULTS["max_co"]) if max_co is None else max_co)
    g = p.get("bc_gamma", p["gamma"])
    Rgas = R_UNIVERSAL / p["mol_weight"]
    sa = math.sin(2 * half)
    xm, rm = 0.5 * (X[1:] + X[:-1]), 0.5 * (R[1:] + R[:-1])
    M = mach_from_area_ratio_vec(np.maximum((rm / Rt) ** 2, 1.0 + 1e-12), g, xm > 0.0)
    T = p["T0_k"] / (1.0 + 0.5 * (g - 1.0) * M * M)
    c = np.sqrt(g * Rgas * T)
    u = M * c
    f = np.where(M < 1.0, 0.5 * (np.abs(u) + c), np.abs(u))
    dx = (X[1:] - X[:-1]) / np.asarray(nx)
    dr = rm / nr
    best = {"meridional": (0.0, None), "with_wedge_faces": (0.0, None)}
    for j in (0, 1, nr - 1):
        r1, r2 = j * dr, (j + 1) * dr
        V = dx * 0.5 * (r2 * r2 - r1 * r1) * sa
        s_r = dx * 2.0 * math.sin(half) * (r1 + r2)
        mer = f / dx + 0.25 * c * s_r / V
        wed = mer + 0.5 * c * dx * dr / V
        for key, val in (("meridional", mer), ("with_wedge_faces", wed)):
            k = int(np.argmax(val))
            if val[k] > best[key][0]:
                best[key] = (float(val[k]), dict(block=k, radial_index=j, x=float(xm[k]), M=float(M[k])))
    out = {}
    for key, (val, where) in best.items():
        dt = max_co / val
        out[key] = dict(dt_min_s=dt, n_steps_to_end_time=end_time / dt, limiting_cell=where)
    out["max_co"] = max_co
    out["method"] = ("shockFluid Co = 0.5 sum(amaxSf)/V dt with Kurganov amaxSf = (|u|+c)|S|/2 subsonic, |u||S| "
                     "supersonic, c|S|/2 on radial and wedge faces at rest (fluxPredictor.C:92-125); Co is half the "
                     f"classical CFL; 1-D isentropic state per block (u along x, constant gamma = BC gamma); "
                     f"maxCo = {fmt(max_co)}; 'with_wedge_faces' adds the two wedge faces "
                     "(fvcSurfaceIntegrate.C:194-210)")
    return out


# --------------------------------------------------------------------------- static checks
TOKEN_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[{}()\[\];]|[^\s{}()\[\];"]+(?:\([^\s{}();"]*\))?')


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def balance_ok(text):
    t = strip_comments(text)
    pairs = {"}": "{", ")": "(", "]": "["}
    stack = []
    for ch in re.sub(r'"(?:[^"\\]|\\.)*"', "", t):
        if ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def parse_foam(text):
    toks = TOKEN_RE.findall(strip_comments(text))
    pos = [0]

    def value_until_semicolon():
        vals = []
        while toks[pos[0]] != ";":
            vals.append(item())
        pos[0] += 1
        return vals

    def item():
        t = toks[pos[0]]
        if t == "(":
            pos[0] += 1
            lst = []
            while toks[pos[0]] != ")":
                lst.append(item())
            pos[0] += 1
            return lst
        if t == "[":
            pos[0] += 1
            lst = []
            while toks[pos[0]] != "]":
                lst.append(toks[pos[0]])
                pos[0] += 1
            pos[0] += 1
            return ("dims", lst)
        if t == "{":
            pos[0] += 1
            d = parse_dict("}")
            pos[0] += 1
            return d
        if t in ")]};":
            raise SyntaxError(f"unexpected {t!r} at token {pos[0]}")
        pos[0] += 1
        return t

    def parse_dict(end):
        d = {}
        while pos[0] < len(toks) and toks[pos[0]] != end:
            key = toks[pos[0]].strip('"')
            pos[0] += 1
            if key.startswith("#"):
                name = toks[pos[0]]
                pos[0] += 1
                args = item() if pos[0] < len(toks) and toks[pos[0]] == "(" else []
                d.setdefault(key, []).append([name, args])
                continue
            if key.startswith("$") and toks[pos[0]] == ";":
                pos[0] += 1
                d[key] = "macro"
                continue
            if toks[pos[0]] == "{":
                pos[0] += 1
                d[key] = parse_dict("}")
                if toks[pos[0]] != "}":
                    raise SyntaxError("unterminated dictionary")
                pos[0] += 1
            else:
                d[key] = value_until_semicolon()
        return d

    out = parse_dict(None)
    if pos[0] != len(toks):
        raise SyntaxError("trailing tokens")
    return out


def _flat(a, out):
    if isinstance(a, list):
        for b in a:
            _flat(b, out)
    elif isinstance(a, dict):
        for b in a.values():
            _flat(b, out)
    else:
        out.append(str(a))
    return out


def function_objects(fn):
    """Function objects of a parsed system/functions dictionary: #includeFunc calls and explicit dictionaries."""
    out = []
    for name, args in fn.get("#includeFunc", []):
        txt = " ".join(_flat(args, []))
        m = re.search(r"name=([A-Za-z0-9_]+)", txt)
        out.append(dict(kind="includeFunc", template=name, name=m.group(1) if m else name, text=txt))
    for key, val in fn.items():
        if key == "FoamFile" or key.startswith("#") or not isinstance(val, dict):
            continue
        out.append(dict(kind="dict", template=(val.get("type") or [None])[0], name=key, dict=val))
    return out


def _patch_refs(d, out):
    for k, v in d.items():
        if k in ("patch", "patches"):
            out.extend(str(x) for x in _flat(v, []))
        elif isinstance(v, dict):
            _patch_refs(v, out)
    return out


FORBIDDEN_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(FORBIDDEN_WHEN_MU_ZERO) + r")(?![A-Za-z0-9_])")


def forbidden_function_objects(files):
    """Every token naming a forbidden function-object type (interfaces.cfd_output_contract) in system/functions or
    system/controlDict, comments excluded."""
    found = []
    for path in ("system/functions", "system/controlDict"):
        txt = files.get(path)
        if txt:
            found += [f"{path}: {m.group(1)}" for m in FORBIDDEN_RE.finditer(strip_comments(txt))]
    return found


def transport_mu_zero(files):
    try:
        d = parse_foam(files["constant/physicalProperties"])
        tr = d["thermoType"]["transport"][0]
        t = d["mixture"]["transport"]
        if tr == "const":
            return float(t["mu"][0]) == 0.0
        if tr == "sutherland":
            return float(t["As"][0]) == 0.0
    except (KeyError, IndexError, ValueError, SyntaxError):
        return None
    return None


def thermo_check(files):
    out = dict(ok=False)
    try:
        d = parse_foam(files["constant/physicalProperties"])
        tt = d["thermoType"]
        out["thermoType_keys"] = sorted(tt)
        out["all_seven_keys"] = all(k in tt for k in THERMO_TYPE_KEYS) and len(tt) == 7
        out["energy"] = tt["energy"][0]
        out["thermo"] = tt["thermo"][0]
        th = d["mixture"]["thermodynamics"]
        if out["thermo"] == "janaf":
            lo, hi = [float(v) for v in th["lowCpCoeffs"][0]], [float(v) for v in th["highCpCoeffs"][0]]
            Tl, Tc, Th = float(th["Tlow"][0]), float(th["Tcommon"][0]), float(th["Thigh"][0])
            out.update(n_low=len(lo), n_high=len(hi), range_ok=bool(Tl < Tc <= Th and Tl < Th))
            ok_t = len(lo) == 7 and len(hi) == 7 and out["range_ok"]
        else:
            ok_t = "Cp" in th
        out["ok"] = bool(out["all_seven_keys"] and out["energy"] == "sensibleInternalEnergy"
                         and tt["type"][0] == "hePsiThermo" and ok_t)
    except (KeyError, IndexError, ValueError, SyntaxError) as exc:
        out["error"] = str(exc)
    return out


def static_checks(files, V, Bk, F, nx, nr, half, X, R):
    res = {}
    parsed = {}
    bal = {}
    internal = {}
    for path, txt in files.items():
        if not path.startswith(("system/", "constant/", "0/")):
            continue
        if path.startswith("0/"):
            txt, info = strip_internal_list(txt)
            if info is not None:
                internal[path] = info
        bal[path] = balance_ok(txt)
        try:
            parsed[path] = parse_foam(txt)
        except (SyntaxError, IndexError) as exc:
            parsed[path] = None
            bal[path] = False
            res.setdefault("parse_errors", {})[path] = str(exc)
    res["braces_balanced_and_parsed"] = all(bal.values())
    hdr = {}
    for path, d in parsed.items():
        ok = bool(d) and isinstance(d.get("FoamFile"), dict) and d["FoamFile"].get("object") == [os.path.basename(path)] \
            and d["FoamFile"].get("format") == ["ascii"] and "class" in d["FoamFile"]
        hdr[path] = ok
    res["foamfile_headers_ok"] = all(hdr.values())
    bm = parsed["system/blockMeshDict"]
    blist = bm["boundary"][0]
    names = [blist[i] for i in range(0, len(blist), 2)]
    btypes = {blist[i]: blist[i + 1]["type"][0] for i in range(0, len(blist), 2)}
    mesh_patches = set(names) | ({"defaultFaces"} if "defaultPatch" in bm else set())
    btypes["defaultFaces"] = bm["defaultPatch"]["type"][0]
    n_faces = dict(inlet=int(nr), outlet=int(nr), wall=int(np.sum(nx)), wedgeFront=int(np.sum(nx)) * int(nr),
                   wedgeBack=int(np.sum(nx)) * int(nr), defaultFaces=0)
    field_patch_sets, bc_ok, type_match, list_len = {}, {}, {}, {}
    for fld in [k for k in parsed if k.startswith("0/")]:
        if parsed[fld] is None:
            continue
        bf = parsed[fld]["boundaryField"]
        field_patch_sets[fld] = sorted(bf)
        for patch, ent in bf.items():
            t = ent["type"][0]
            req = BC_REQUIRED.get(t)
            bc_ok[f"{fld}:{patch}"] = req is not None and req.issubset(ent.keys())
            mt = btypes.get(patch)
            type_match[f"{fld}:{patch}"] = (t == mt) if (t in CONSTRAINT_TYPES or mt in CONSTRAINT_TYPES) else True
            for key in ("value", "inletValue", "p0", "T0"):
                v = ent.get(key)
                if v and v[0] == "nonuniform":
                    lst = next((x for x in v if isinstance(x, list)), None)
                    list_len[f"{fld}:{patch}:{key}"] = [len(lst) if lst is not None else -1, n_faces.get(patch)]
    res["patch_sets_identical"] = bool(field_patch_sets) and all(set(s) == mesh_patches
                                                                 for s in field_patch_sets.values())
    res["nonuniform_list_lengths"] = list_len
    res["nonuniform_list_lengths_ok"] = all(a == b for a, b in list_len.values())
    fn = parsed.get("system/functions") or {}
    fos = function_objects(fn)
    refs = []
    for fo in fos:
        if fo["kind"] == "includeFunc":
            refs += re.findall(r"patch(?:es)?=\(?([A-Za-z]+)", fo["text"])
        else:
            refs += _patch_refs(fo["dict"], [])
    res["function_object_names"] = [fo["name"] for fo in fos]
    res["function_templates_known"] = bool(fos) and all(
        (fo["template"] in KNOWN_INCLUDE_FUNCS) if fo["kind"] == "includeFunc" else (fo["template"] in KNOWN_FO_TYPES)
        for fo in fos)
    res["function_patch_references_exist"] = bool(refs) and all(r_ in mesh_patches for r_ in refs)
    res["function_object_names_unique"] = len(set(res["function_object_names"])) == len(fos)
    res["transport_mu_zero"] = transport_mu_zero(files)
    res["forbidden_function_objects"] = forbidden_function_objects(files)
    res["no_forbidden_function_objects_when_mu_zero"] = bool(
        res["transport_mu_zero"] is False or (res["transport_mu_zero"] is True and not res["forbidden_function_objects"]))
    res["thermo"] = thermo_check(files)
    sp = sample_points(X, R, half)
    inside = []
    for key_, (px, py_, pz) in sp.items():
        rw = float(np.interp(px, X, R)) * math.cos(half)
        inside.append(X[0] < px < X[-1] and 0.0 < py_ < rw and pz == 0.0)
    res["sample_points_inside_domain"] = bool(all(inside))
    res["patch_names"] = sorted(mesh_patches)
    res["bc_required_entries_present"] = all(bc_ok.values())
    res["constraint_types_consistent"] = all(type_match.values())
    res["blockMesh_patch_types"] = btypes
    Vn = np.array(V)
    nverts = len(bm["vertices"][0])
    res["vertex_count_matches"] = nverts == len(V)
    blocks_tok = bm["blocks"][0]
    nb = sum(1 for t in blocks_tok if t == "hex")
    res["block_count_matches"] = nb == len(Bk)
    idx_ok = all(0 <= i < len(V) for b in Bk for i in b)
    collapsed_ok = all(b[0] == b[4] and b[1] == b[5] and abs(Vn[b[0], 1]) + abs(Vn[b[0], 2]) == 0.0
                       and abs(Vn[b[1], 1]) + abs(Vn[b[1], 2]) == 0.0 for b in Bk)
    res["block_vertex_indices_valid"] = bool(idx_ok)
    res["collapsed_vertices_only_on_axis"] = bool(collapsed_ok)
    wall_m = Vn[1::3]
    wall_p = Vn[2::3]
    ang_m = np.degrees(np.arctan2(wall_m[:, 2], wall_m[:, 1]))
    ang_p = np.degrees(np.arctan2(wall_p[:, 2], wall_p[:, 1]))
    total = ang_p - ang_m
    res["wedge_total_angle_deg_min_max"] = [float(total.min()), float(total.max())]
    res["wedge_symmetric_about_xy_plane"] = bool(np.max(np.abs(ang_p + ang_m)) < 1e-10)
    res["wedge_angle_ok"] = bool(np.max(np.abs(total - 2 * math.degrees(half))) < 1e-10)
    n_front = np.array([0.0, math.sin(half), math.cos(half)])
    n_back = np.array([0.0, -math.sin(half), math.cos(half)])
    dev_front = max(abs(float(Vn[i] @ n_front)) for f in F["wedgeFront"] for i in f)
    dev_back = max(abs(float(Vn[i] @ n_back)) for f in F["wedgeBack"] for i in f)
    res["wedge_faces_planar_max_dev_m"] = max(dev_front, dev_back)
    res["wedge_faces_planar"] = bool(max(dev_front, dev_back) < 1e-12 * max(1.0, float(np.max(np.abs(Vn)))))
    cents = Vn[np.array(Bk)].mean(axis=1)
    orient = {}
    for name, faces in F.items():
        outward = 0
        for k, f in enumerate(faces):
            Q = Vn[list(f)]
            nv = np.zeros(3)
            for i in range(4):
                a_, b_ = Q[i], Q[(i + 1) % 4]
                nv += np.array([(a_[1] - b_[1]) * (a_[2] + b_[2]), (a_[2] - b_[2]) * (a_[0] + b_[0]),
                                (a_[0] - b_[0]) * (a_[1] + b_[1])])
            kb = 0 if name == "inlet" else (len(Bk) - 1 if name == "outlet" else k)
            outward += int(float(nv @ (Q.mean(axis=0) - cents[kb])) > 0)
        orient[name] = [outward, len(faces)]
    res["patch_face_outward_counts"] = orient
    res["face_orientation_matches_v13_tutorial_pattern"] = (orient["inlet"][0] == 0 and all(
        orient[nm][0] == orient[nm][1] for nm in ("outlet", "wall", "wedgeFront", "wedgeBack")))
    P = Vn[np.array(Bk)]
    bv = polyhedron_volume(P)
    L = np.diff(X)
    analytic = 0.5 * math.sin(2 * half) * L * (R[:-1] ** 2 + R[:-1] * R[1:] + R[1:] ** 2) / 3.0
    res["block_volumes_positive"] = bool(np.all(bv > 0))
    res["block_volume_min_m3"] = float(bv.min())
    res["block_volume_vs_analytic_max_rel"] = float(np.max(np.abs(bv / analytic - 1.0)))
    cell_v = []
    cell_dx, cell_dr = [], []
    for k, b in enumerate(Bk):
        cp_ = cell_points(Vn[list(b)], int(nx[k]), int(nr))
        vol = polyhedron_volume(cp_)
        cell_v.append(vol.ravel())
        cell_dx.append(np.full(int(nx[k]), L[k] / nx[k]))
        cell_dr.append(np.array([R[k], R[k + 1]]).max() / nr)
    cv = np.concatenate(cell_v)
    res["n_cells"] = int(cv.size)
    res["internal_field_lists"] = {k: list(v) for k, v in sorted(internal.items())}
    res["internal_field_lists_ok"] = all(n == m == cv.size for _, n, m in internal.values())
    vfv = [fo for fo in fos if fo["kind"] == "dict" and fo["template"] == "volFieldValue"]
    res["volFieldValue_cellZone_all"] = all(fo["dict"].get("cellZone") == ["all"] for fo in vfv)
    res["cell_volumes_positive"] = bool(np.all(cv > 0))
    res["cell_volume_min_m3"] = float(cv.min())
    res["cell_volume_sum_vs_block_sum_rel"] = float(abs(cv.sum() / bv.sum() - 1.0))
    dx_all = np.concatenate(cell_dx)
    res["axial_cell_size_min_max_m"] = [float(dx_all.min()), float(dx_all.max())]
    res["max_adjacent_axial_size_ratio"] = float(np.max(np.maximum(dx_all[1:] / dx_all[:-1], dx_all[:-1] / dx_all[1:])))
    res["radial_cell_size_max_m"] = float(max(cell_dr))
    res["max_cell_aspect_dr_over_dx"] = float(max(max(R[k], R[k + 1]) / nr / (L[k] / nx[k]) for k in range(len(Bk))))
    res["all_pass"] = (all(res[k] for k in ("braces_balanced_and_parsed", "foamfile_headers_ok", "patch_sets_identical",
                                            "function_templates_known", "function_patch_references_exist",
                                            "function_object_names_unique", "no_forbidden_function_objects_when_mu_zero",
                                            "nonuniform_list_lengths_ok", "sample_points_inside_domain",
                                            "bc_required_entries_present", "constraint_types_consistent",
                                            "vertex_count_matches", "block_count_matches",
                                            "block_vertex_indices_valid", "collapsed_vertices_only_on_axis",
                                            "wedge_angle_ok", "wedge_symmetric_about_xy_plane", "wedge_faces_planar",
                                            "block_volumes_positive", "cell_volumes_positive",
                                            "internal_field_lists_ok", "volFieldValue_cellZone_all"))
                      and res["thermo"]["ok"])
    return res


def polyhedron_volume(P):
    faces = [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]
    ref = P.mean(axis=-2)
    vol = np.zeros(P.shape[:-2])
    for f in faces:
        Q = P[..., f, :]
        c = Q.mean(axis=-2)
        for i in range(4):
            a, b = Q[..., i, :], Q[..., (i + 1) % 4, :]
            vol += np.einsum("...i,...i->...", a - ref, np.cross(b - ref, c - ref)) / 6.0
    return vol


def cell_points(Vb, nx, nr):
    """Trilinear subdivision of one block (8x3) into nx*nr*1 cells -> (nx, nr, 8, 3)."""
    u = np.linspace(0, 1, nx + 1)
    v = np.linspace(0, 1, nr + 1)
    w = np.array([0.0, 1.0])
    U, Vv, Ww = np.meshgrid(u, v, w, indexing="ij")
    c = [(1 - U) * (1 - Vv) * (1 - Ww), U * (1 - Vv) * (1 - Ww), U * Vv * (1 - Ww), (1 - U) * Vv * (1 - Ww),
         (1 - U) * (1 - Vv) * Ww, U * (1 - Vv) * Ww, U * Vv * Ww, (1 - U) * Vv * Ww]
    G = sum(ci[..., None] * Vb[i] for i, ci in enumerate(c))
    idx = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    return np.stack([G[di:di + nx, dj:dj + nr, dk] for di, dj, dk in idx], axis=2)


def polyhedron_centroid(P):
    """Volume centroid of hexahedra (..., 8, 3) (collapsed axis vertices allowed) from the face-centre pyramid
    decomposition used by polyhedron_volume."""
    faces = [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]
    ref = P.mean(axis=-2)
    vol = np.zeros(P.shape[:-2])
    mom = np.zeros(P.shape[:-2] + (3,))
    for fc in faces:
        Q = P[..., fc, :]
        c = Q.mean(axis=-2)
        for i in range(4):
            a, b = Q[..., i, :], Q[..., (i + 1) % 4, :]
            v = np.einsum("...i,...i->...", a - ref, np.cross(b - ref, c - ref)) / 6.0
            vol += v
            mom += v[..., None] * (ref + a + b + c) / 4.0
    return mom / vol[..., None]


def cell_centres(V, Bk, nx, nr):
    """Cell centroids (n_cells, 3) in blockMesh cell order: block by block; inside a block the axial index i is
    fastest, then the radial index j (cell = offset_k + i + nx_k j).  cell_points returns (nx, nr) in C order, so it
    is transposed before ravel; this matters for axial_cells_per_block > 1."""
    Vn = np.asarray(V, float)
    out = []
    for k, b in enumerate(Bk):
        cp_ = cell_points(Vn[list(b)], int(nx[k]), int(nr))
        out.append(np.transpose(polyhedron_centroid(cp_), (1, 0, 2)).reshape(-1, 3))
    return np.concatenate(out)


def q1d_isentrope_p(q1d, T):
    """Static pressure on the isentrope through (p0, T0): constant gamma p0 (T/T0)^(g/(g-1)); NASA-7
    p0 exp(s_R(T) - s_R(T0)) (as Q1D._G)."""
    T = np.asarray(T, float)
    if q1d.gas["model"] == "nasa7_frozen":
        return q1d.p0 * np.exp(q1d.n7.s_R(T) - q1d.s0)
    g = q1d.gas["gamma"]
    return q1d.p0 * (T / q1d.T0) ** (g / (g - 1.0))


def q1d_state_at(x, y, X, R, Rt, q1d):
    """Quasi-1-D isentropic (p, T, U) at points (x, y) of the meridional plane: area ratio (r_w(x)/R_t)^2 with
    r_w = np.interp(x, X, R), subsonic for x <= 0 and supersonic for x > 0 (the flow_through rule), velocity
    magnitude u along the one-parameter sink-like direction U_y/U_x = s = (y/r_w) dr_w/dx with dr_w/dx =
    np.gradient(R, X) interpolated at x, and U_z = 0 exactly."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rw = np.interp(x, X, R)
    st = q1d.state((rw / Rt) ** 2, x > 0.0)
    T, u = st["T"], st["u"]
    p = q1d_isentrope_p(q1d, T)
    s = (y / rw) * np.interp(x, X, np.gradient(R, X))
    cth = 1.0 / np.sqrt(1.0 + s * s)
    U = np.stack([u * cth, u * s * cth, np.zeros_like(u)], axis=1)
    return p, T, U, st["M"]


def q1d_initial_fields(V, Bk, nx, nr, X, R, Rt, q1d, half):
    """F3 (template v2): quasi-1-D isentropic initial interior in blockMesh cell order, plus the outlet face values
    (waveTransmissive p value and inletOutlet U value) from the same state at the outlet face centres."""
    C = cell_centres(V, Bk, nx, nr)
    p, T, U, M = q1d_state_at(C[:, 0], np.hypot(C[:, 1], C[:, 2]), X, R, Rt, q1d)
    Co, _ = end_faces(np.asarray(X, float), np.asarray(R, float), int(nr), half, "outlet")
    po, To, Uo, Mo = q1d_state_at(Co[:, 0], Co[:, 1], X, R, Rt, q1d)
    return dict(p=p, T=T, U=U, M=M, centres=C, outlet=dict(p=po, U=Uo, T=To))


def inlet_column_cells(nx, nr):
    """Cell indices of the first axial cell of every radial row (the cells next to the inlet patch), in radial order
    j = 0..nr-1 (block 0, i = 0: cell = nx_0 j)."""
    return int(np.asarray(nx)[0]) * np.arange(int(nr))


def area_average_angle_deg(U, Sf):
    """Meridional flow angle atan2(U_y, U_x) of the |Sf|-weighted mean vector, i.e. the statistic the inletU
    surfaceFieldValue areaAverage monitor reports (sum |Sf| U / sum |Sf|)."""
    a = np.linalg.norm(np.asarray(Sf, float), axis=1)
    U = np.asarray(U, float)
    return float(np.degrees(np.arctan2(np.sum(a * U[:, 1]), np.sum(a * U[:, 0]))))


def inlet_flow_angles(X, R, nx, nr, half, Rt, q1d, U_ic):
    """Inlet meridional flow-angle references (fix-up of review MAJOR-1).  The inletU monitor is an areaAverage, so
    the reference that is compared with it is the angle of the |Sf|-weighted mean vector; the v2 value (unweighted
    mean of per-face angles, -25.1 deg at nozzleB_fullconv_L1) was a different statistic (-32.7 deg there)."""
    X, R = np.asarray(X, float), np.asarray(R, float)
    Ci, Si = end_faces(X, R, int(nr), half, "inlet")
    _, _, Ui_ref, _ = q1d_state_at(Ci[:, 0], Ci[:, 1], X, R, Rt, q1d)
    Ucol = np.asarray(U_ic, float)[inlet_column_cells(nx, nr)]
    return dict(
        inlet_flow_angle_reference_deg=area_average_angle_deg(Ui_ref, Si),
        inlet_flow_angle_reference_rule=(
            "atan2(sum |Sf| U_y, sum |Sf| U_x) over the inlet faces of the F3 sink-like direction at the face "
            "centres; the same statistic as the inletU areaAverage(U) monitor, which is what it is compared with"),
        inlet_flow_angle_ic_area_average_deg=area_average_angle_deg(Ucol, Si),
        inlet_flow_angle_ic_area_average_rule=(
            "areaAverage angle of the initial U in the inlet-column cells; directionMixed extrapolates U_x/U_y from "
            "these cells, so this is the first inletU monitor row (MEASURED C_V3_L1: -32.73 deg)"),
        inlet_flow_angle_face_mean_deg=float(np.degrees(np.arctan2(Ui_ref[:, 1], Ui_ref[:, 0])).mean()),
        inlet_flow_angle_face_mean_rule=("unweighted mean of per-face atan2(U_y, U_x) (the template-v2 statistic); "
                                         "NOT comparable with the areaAverage monitor, kept for traceability"),
        inlet_flow_angle_revisit_trigger=(
            "decision D-inlet-pitch: if the settled inletU angle minus inlet_flow_angle_reference_deg differs "
            "between mesh levels by more than 0.1 deg, revisit the extrapolated-pitch inlet (verify_protocol F1)"))


# --------------------------------------------------------------------------- numerics decision record (v2)
COURANT_DEFINITION = ("shockFluid Co = 0.5 sum_f(amaxSf)/V dt (CODE shockFluid.C:50-56, 202-205) with the Kurganov "
                      "amaxSf = (|u_n|+c)|S|/2 at subsonic faces, |u_n||S| at supersonic faces and c|S|/2 on wedge "
                      "faces with W = 0 (CODE fluxPredictor.C:92-125); wedge faces enter the sum (CODE "
                      "fvcSurfaceIntegrate.C:194-210), so dt is set by the axis prism cell; Co is HALF the classical "
                      "CFL (Co_x = 0.5 (|u|+c) dt/dx at a subsonic face)")
MAXCO_BASIS = ("EMPIRICAL setting 0.2. MEASURED: maxCo 0.5 crashes L1 (serial, /scratch/rrs/exp/L1orig, SIGFPE at "
               "7.374e-4 s) and L2 (job 29, 6.5279e-4 s) through a linear instability of the forward-Euler "
               "Kurganov/vanLeer update in the throat-arc cells (14-15 %/step growth at rest at L2); maxCo 0.2 is "
               "stable in L2co02, L1orig_co02, L2fix/L2fixR (to 1.8e-3 s) and L1fix (5.5 T_ft). SOURCE Greenshields "
               "2010 PDF p.8, p.10 (inviscid tests at CFL 0.2). It EXCEEDS the KT 2000 Thm 5.1 / KNP 2001 Thm 3.1 "
               "1/8 bound (classical CFL; = Co_x 0.0625) by about 2x in the arc cells (INFERENCE: the 2-D margin "
               "relies on the axis wedge term and on the Q1D initial state). v13 tutorials with adjustTimeStep: "
               "forwardStep, obliqueShock, movingCone 0.2, LadenburgJet60psi 0.5 (viscous); shockTube, wedge15Ma5, "
               "diffuserIntake fixed deltaT; biconic25-55Run35 LTS 0.5")
IC_BASIS = ("PROJECT CHOICE: the Q1D start removes the at-rest phase in which the arc instability grows, the starting "
            "shock through the arc and the resident-gas slug (MEASURED 5963 K at L1, 7467 K at L2, above the "
            "manufactured JANAF Thigh 3800 K); it is part of the maxCo 0.2 margin (MEASURED 1-D model: at rest "
            "Co 0.2 still grows 1.74 %/step) and NOT a cure alone (MEASURED L2q1d at maxCo 0.5 violently noisy). "
            "SOURCE Anderson MCF App. B PDF p.739; Nasuti & Onofri 2017 Sec 6.2 PDF p.66. Grid sequencing is "
            "accepted practice (SOURCE NPARC spatial-convergence page; ITTC 7.5-03-01-01 PDF p.5, p.10-11) and is "
            "declined because the explicit solver's settling after mapping is T_ft-scale (MEASURED L2map)")


def numerics_decisions(max_co, total_conditions_inlet=True):
    """Per-case decision record of the template-v2 numerics (fix F6; protocol traceability)."""
    return dict(
        courant_definition=COURANT_DEFINITION,
        maxCo=max_co, maxCo_basis=MAXCO_BASIS,
        kt_knp_bound=("SOURCE KT 2000 Thm 5.1 (PDF p.16-17), KNP 2001 Thm 3.1 (PDF p.15): 1/8 per direction in "
                      "classical units (Co_x 0.0625); maxCo 0.2 puts the arc cells at classical CFL ~0.26 (Co_x "
                      "~0.13), about 2x above it"),
        inlet_velocity=(("directionMixed zz: U_z = 0, meridional pitch extrapolated (project choice; sink-flow "
                         "direction is the alternative, not adopted). pressureDirectedInletOutletVelocity is "
                         "self-referential in shockFluid and pressureInletOutletVelocity fixes the tangential velocity "
                         "(MEASURED L1r_piov mdot jump to 32.06); both are excluded") if total_conditions_inlet else
                        "matched family: fixedValue plane data (unchanged)"),
        initial_conditions=IC_BASIS,
        outer_correctors=("PIMPLE {} kept (nOuterCorrectors 1). MEASURED 1-D model: nOuterCorrectors 2 blows up at "
                          "Co 0.3-0.5"),
        fv_constraints="none: limitTemperature/limitPressure would hide the second-law violation that signals the "
                       "instability",
        patch_group_warning="'Removing patchGroup wall which clashes with patch 2' is benign for an inviscid case "
                            "(INFERENCE)",
        cfd_moc_gap=("OPEN: CFD wall p 5-24 % below the MOC at x 0.25-0.6 R_t and 3-5 % at 0.8-1.0 (MEASURED "
                     "B2_tmp/wallcc.py); C_F gap -1.3 % to be reconciled after the A* (flat wedge vs pi R_t^2) and "
                     "C_D conventions; the recompression after arc end B is most likely numerical (13x axial stretch "
                     "after B, writer station rule)"),
        stationarity=("original gates unchanged (PREREGISTERED_POLICY_REV2); the v2 report-only diagnostics "
                      "(moc_ext_cfd_uncertainty.stationarity_report_v2) are reported alongside: owner decisions "
                      "D-stat-1, D-stat-2"),
        cost=("INFERENCE: about 0.5 M steps at L1, 1 M at L2 and 2 M at L3 for 10 T_ft at maxCo 0.2, so an L4 level "
              "(D12) is likely unaffordable"))


# --------------------------------------------------------------------------- package
def _default_source_contour(src):
    keys = ("Rt", "epsilon", "gamma", "pa_over_p0", "length_pct", "throat_upstream_radius_factor",
            "throat_downstream_radius_factor", "n_control", "n_kernel", "kernel_dtheta_limit_deg", "starting_line_method")
    return dict(kind=src["kind"], files_sha256=src["files"], theta_B_rad=src["theta_B"], B_over_rt=src["B"],
                E_over_rt=src["E"], D_over_rt=src["D"], moc_thrust_coefficient_vacuum=src["thrust_coefficient"],
                moc_config={k: src["config"][k] for k in keys if k in src["config"]})


def build_package(src, p, level_name, factor, X, R, sec, geo_diag, nx_coarse, spec=None):
    """One case.  spec (optional) overrides family, case id, level, refinement, gas, inflow, start-line identity,
    contour source and run mode ('production', 'dryrun', 'dryrun_probe'); the default is the Nozzle-B
    full-convergent constant-gamma production case of v0."""
    spec = dict(spec or {})
    half = 0.5 * math.radians(p["wedge_total_deg"])
    nx = np.asarray(nx_coarse, dtype=int) * factor
    nr = p["coarse_nr"] * factor
    V = vertices_of(X, R, half)
    Bk = blocks_of(len(X) - 1)
    F = faces_of(len(X) - 1)
    Rt = float(spec.get("rt_m", src["Rt"] * p["rt_m"]))
    gas = gas_model(p, spec.get("gas"))
    pp = dict(p, gamma=gas["gamma"], bc_gamma=gas["bc_gamma"], mol_weight=gas["mol_weight"])
    q1d = Q1D(gas, p["p0_pa"], p["T0_k"])
    ft = flow_through(X, R, Rt, q1d)
    t_ft = ft["integral_s"]
    end_time = p["n_flow_through"] * t_ft
    surf_dt = p["surface_write_fraction"] * t_ft
    run_mode = spec.get("run_mode", "production")
    level = spec.get("level", level_name)
    family = spec.get("family", "nozzleB_fullconv")
    case_id = spec.get("case_id", f"nozzleB_shockfluid_{level_name}")
    max_co = float(p.get("max_co", DEFAULTS["max_co"]))
    mon_every = int(p.get("monitor_every_steps", DEFAULTS["monitor_every_steps"]))
    tstep = timestep_estimate(X, R, nx, nr, half, pp, Rt, end_time, max_co)
    inflow = dict(spec.get("inflow") or dict(mode="total_conditions"))
    inlet_values = inflow.pop("inlet_values", None)
    if inflow["mode"] == "supersonic_plane" and inlet_values is None:
        raise ValueError("supersonic_plane inflow needs inlet_values")
    n_sub = spec.get("n_subdomains") or \
        p["decompose_subdomains"][min(int(round(math.log2(factor))), len(p["decompose_subdomains"]) - 1)]
    if run_mode == "production":
        control = render_control(end_time, t_ft, 1e-9, max_co=max_co)
        surface_control = ("adjustableRunTime", surf_dt)
        dry = None
    else:
        n_steps, every = spec.get("dry_run_steps", 10), spec.get("dry_run_write_every", 5)
        dt = 0.25 * tstep["with_wedge_faces"]["dt_min_s"]
        control = render_control(n_steps * dt, every, dt, adjust=False, write_control="timeStep", max_co=max_co)
        surface_control = ("timeStep", 1)
        dry = dict(n_steps=n_steps, write_every_steps=every, delta_t_s=dt,
                   delta_t_rule="0.25 x the with_wedge_faces Courant estimate (fixed, adjustTimeStep no)")
    probe = run_mode == "dryrun_probe"
    files = {
        "system/blockMeshDict": render_block_mesh(V, Bk, nx, nr, F),
        "system/controlDict": control,
        "system/fvSchemes": render_schemes(),
        "system/fvSolution": render_solution(),
        "system/decomposeParDict": render_decompose(n_sub),
        "constant/physicalProperties": (render_physical(gas["cp"], gas["mol_weight"]) if gas["model"] == "constant_gamma"
                                        else render_physical_janaf(gas["nasa7"], gas["mol_weight"])),
        "constant/momentumTransport": render_momentum(),
        "system/functions": render_functions(X, R, half, Rt, surface_control, probe, mon_every),
    }
    ic = q1d_initial_fields(V, Bk, nx, nr, X, R, Rt, q1d, half)
    P_, T_, U_ = field_bcs(pp, inlet_values, ic["outlet"])
    files["0/p"] = render_field("p", "volScalarField", "[1 -1 -2 0 0 0 0]", nonuniform(ic["p"], digits=10), P_)
    files["0/T"] = render_field("T", "volScalarField", "[0 0 0 1 0 0 0]", nonuniform(ic["T"], digits=10), T_)
    files["0/U"] = render_field("U", "volVectorField", "[0 1 -1 0 0 0 0]", nonuniform(ic["U"], True, digits=10), U_)
    inlet_angles = inlet_flow_angles(X, R, nx, nr, half, Rt, q1d, ic["U"])
    files["Allrun"] = render_allrun()
    files["Allclean"] = render_allclean()
    n_steps_run = (tstep["with_wedge_faces"]["n_steps_to_end_time"] if run_mode == "production"
                   else dry["n_steps"])
    slurm = slurm_plan(int(nr) * int(np.sum(nx)), n_steps_run, n_sub)
    files["run_slurm.sbatch"] = render_slurm(case_id, n_sub, slurm)
    checks = static_checks(files, V, Bk, F, nx, nr, half, X, R)
    wt = wall_face_table(X, R, nx, half)
    npz = npz_bytes(wt)
    closure = boundary_closure(X, R, nx, nr, half)
    art = {k: sha256_bytes(v.encode()) for k, v in sorted(files.items())}
    a_star_wedge = 0.5 * Rt ** 2 * math.sin(2 * half)
    n_conv = int(np.sum(nx[:int(np.searchsorted(X, 0.0, side="right")) - 1])) if X[0] < 0.0 < X[-1] else 0
    split = dict(convergent=[0, n_conv], divergent=[n_conv, int(np.sum(nx))],
                 convention="half-open face-index ranges into the wall patch (expected blockMesh order); convergent = "
                            "faces upstream of the throat station x = 0")
    poly_sha = sha256_bytes(np.ascontiguousarray(np.stack([X, R], 1), dtype="<f8").tobytes())
    geometry = dict(
        rt_m=Rt, wedge_total_deg=p["wedge_total_deg"], half_angle_rad=half, A_star_wedge_m2=a_star_wedge,
        inlet_area_m2=closure["inlet_area_m2"], outlet_area_m2=closure["outlet_area_m2"],
        x_inlet_m=float(X[0]), x_exit_m=float(X[-1]), r_inlet_m=float(R[0]), r_exit_m=float(R[-1]),
        wall_polyline_sha256=poly_sha, wall_faces_npz_sha256=sha256_bytes(npz), wall_face_split=split,
        max_chord_turn_deg=geo_diag["max_chord_turn_deg"],
        polygon_vs_contour_max_dev_rt=geo_diag.get("polygon_vs_contour_max_dev_rt"),
        contour_source=spec.get("contour_source") or dict(kind="t19_" + str(src["kind"]), path=sorted(src["files"]),
                                                          sha256=src["files"]),
        closed_surface_check=closure,
        wall_faces_npz=dict(file=WALL_FACES_NAME, arrays=sorted(wt), order="expected blockMesh patch-face order "
                            "(blockMeshCreate.C:306-379, blockCreate.C:451-465)", Sf="outward from the fluid"),
        faceting=dict(polyline_turn_ok=geo_diag["polyline_turn_ok"], segment_ratio_ok=geo_diag["segment_ratio_ok"],
                      n_blocks=len(Bk), sections=geo_diag.get("section_counts")),
        wedge=dict(vertex_convention="(x, r cos(a/2), -/+ r sin(a/2)); wall vertices on the true radius",
                   full_revolution_factor_for_flat_wedge=2.0 * math.pi / math.sin(2 * half)),
        diag=geo_diag)
    gas_out = dict(model=gas["model"], gamma=gas["gamma"], molWeight_kg_per_kmol=gas["mol_weight"],
                   R_J_per_kgK=gas["R"], transport=gas["transport"])
    if gas["model"] == "constant_gamma":
        gas_out["cp_J_per_kgK"] = gas["cp"]
    else:
        gas_out["nasa7"] = py(gas["nasa7"])
    inflow_out = dict(dict(mode="total_conditions", p0_pa=p["p0_pa"], T0_k=p["T0_k"], bc_gamma=gas["bc_gamma"],
                           bc_gamma_policy=gas["bc_gamma_policy"], inflow_file=None, inflow_file_sha256=None,
                           x_s_m=None, moc_source_fingerprint=None), **inflow)
    mdot_1d = q1d.G_star * a_star_wedge
    run_controls = dict(
        flow_through_integral_s=t_ft, flow_through_L_over_Ue_s=ft["L_over_Ue_s"],
        flow_through_ratio_integral_over_L_Ue=ft["ratio_integral_over_L_Ue"], flow_through=ft,
        n_flow_through=p["n_flow_through"], end_time_s=end_time, field_write_interval_s=t_ft,
        surface_write_interval_s=surf_dt, surface_write_fraction=p["surface_write_fraction"],
        stationarity=STATIONARITY, run_mode=run_mode, dry_run=dry,
        slurm={k: v for k, v in slurm.items() if k != "basis"}, slurm_basis=slurm["basis"])
    manifest = dict(
        schema=MANIFEST_SCHEMA, schema_version=1, case_id=case_id, family=family, level=level,
        refinement=spec.get("refinement") or dict(factor=factor, turn_limit_deg=p["turn_limit_deg"],
                                                  coarse_dx_rt=p["coarse_dx_rt"], nr=nr, geometry_consistent=False),
        geometry=geometry, gas=gas_out, inflow=inflow_out,
        start_line_identity=spec.get("start_line_identity") or dict(
            kl_variants_to_compare=["KL-V0", "KL-V3"], Ru_over_rt=src.get("Ru"), Rd_over_rt=src.get("Rd"),
            moc_starting_line_method=(src.get("config") or {}).get("starting_line_method")),
        run_controls=run_controls,
        normalization=dict(p0_pa=p["p0_pa"], T0_k=p["T0_k"], A_star_wedge_m2=a_star_wedge, mdot_1d_ideal_kg_s=mdot_1d,
                           note="A* is the flat-wedge throat triangle 0.5 R_t^2 sin(2h)"),
        outputs=output_contract(surface_control, probe, mon_every),
        entry_evidence=[dict(file=f, entry=e, status=s, evidence=r) for f, e, s, r in ENTRY_EVIDENCE],
        unverified_entries=[dict(file=f, entry=e) for f, e, s, r in ENTRY_EVIDENCE if s == "UNVERIFIED"],
        status_label=STATUS_LABEL,
        template=dict(id=TEMPLATE_ID, version=TEMPLATE_VERSION, case_id=case_id, mesh_level=level_name,
                      refinement_factor_vs_coarse=(spec.get("refinement") or {}).get("factor", factor)),
        solver=dict(OF, runtime_version_verified=False), solver_executed=False, runtime_version_verified=False,
        runtime_compatibility=RUNTIME_STATUS,
        source_contour=spec.get("source_contour") or _default_source_contour(src),
        mesh_and_numerics=dict(n_blocks=len(Bk), n_vertices=len(V), radial_cells=nr, axial_cells=int(nx.sum()),
                               n_cells=checks["n_cells"], flux_scheme="Kurganov", reconstruction="vanLeer/vanLeerV",
                               maxCo=max_co, courant_definition=COURANT_DEFINITION, maxCo_basis=MAXCO_BASIS,
                               pimple="PIMPLE {} (one outer corrector: single-stage forward Euler); no fvConstraints",
                               monitor_every_steps=mon_every,
                               throat_cell_aspect_ratio_dr_over_dx=checks["max_cell_aspect_dr_over_dx"],
                               time_step_estimate=tstep,
                               role=spec.get("role", "GCI level" if p["wedge_total_deg"] == DEFAULTS["wedge_total_deg"]
                                             else "wedge-angle sensitivity (report-only)")),
        initial_conditions=dict(
            kind="q1d_isentropic", branch="subsonic x <= 0, supersonic x > 0 (flow_through rule)",
            direction="U_y/U_x = (r/r_w) dr_w/dx (dr_w/dx = np.gradient of the wall polyline), U_z = 0",
            cell_order="blockMesh: block by block, axial index fastest inside a block",
            p_min_over_p0=float(ic["p"].min() / p["p0_pa"]), p_exit_over_p0=float(ic["outlet"]["p"].mean() / p["p0_pa"]),
            T_min_k=float(ic["T"].min()), T_max_k=float(ic["T"].max()), M_max=float(ic["M"].max()),
            outlet_bc_values="waveTransmissive p value and inletOutlet U value = Q1D state at the outlet face centres",
            p_init_over_p0_unused=p["p_init_over_p0"], basis=IC_BASIS,
            note="only the stationary state is compared; T_ft windows are counted from t = 0 at every level"),
        boundary_conditions=dict(
            inlet=("p totalPressure (psi, gamma) p0; T totalTemperature T0; U directionMixed valueFraction zz = 1: "
                   "U_z (circumferential at the inlet face centres) fixed to 0, U_x/U_y zeroGradient (meridional "
                   "pitch extrapolated: deliberate project choice; the sink-flow direction is the "
                   "characteristic-consistent alternative, not adopted)"
                   if inlet_values is None else "p, T, U fixedValue nonuniform lists at face-centroid radius"),
            outlet="p waveTransmissive (gamma; no fieldInf/lInf; value = Q1D exit state); T zeroGradient; U "
                   "inletOutlet (value = Q1D exit state)",
            **inlet_angles,
            wall="p zeroGradient; T zeroGradient; U slip", wedgeFront_wedgeBack="wedge",
            defaultFaces="empty (collapsed axis faces)"),
        numerics_decisions=numerics_decisions(max_co, inlet_values is None),
        function_objects=dict(file="system/functions", forbidden_when_mu_zero=list(FORBIDDEN_WHEN_MU_ZERO),
                              monitors=list(MONITOR_NAMES), monitor_every_steps=mon_every,
                              v13_reference_files_sha256=v13_refs_sha256()),
        static_checks=checks,
        gates=dict(static_dictionary_set_complete=True, static_checks_passed=bool(checks["all_pass"]),
                   wall_face_closure_passed=bool(closure["closed_surface_rel"] < 1e-12
                                                 and closure["wall_sum_Sf_x_rel_err"] < 1e-12
                                                 and closure["wall_min_n_r"] > 0),
                   exact_openfoam_runtime_verified=False, block_mesh_executed=False, check_mesh_passed=False,
                   solver_executed=False, inviscid_path_confirmed_at_runtime=False, steady_state_verified=False,
                   mesh_convergence_verified=False, moc_comparison_performed=False, physically_validated=False,
                   hardware_qualified=False),
        prohibited_claims=["Any statement about the flow before the user runs the cases.",
                           "Calling the forces-family runtime incompatibility repaired, resolved or verified.",
                           "Agreement between this Euler case and the MOC is physical validation.",
                           "This inviscid case represents viscous or separated flow."],
        references=["openfoam13", "openfoam13src", "celik2008", "lovely1999", "nparcspatial2021"],
        artifact_sha256=art,
    )
    fp_payload = {k: manifest[k] for k in ("schema", "case_id", "family", "level", "refinement", "geometry", "gas",
                                           "inflow", "start_line_identity", "normalization", "artifact_sha256")}
    fp_payload["run_mode"] = run_mode
    manifest["case_fingerprint_sha256"] = sha256_bytes(canonical(py(fp_payload)))
    manifest = py(manifest)
    files[MANIFEST_NAME] = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    return files, manifest, dict(V=V, Bk=Bk, nx=nx, nr=nr, wall_faces=wt, wall_faces_npz=npz, half=half,
                                 X=np.array(X, float), R=np.array(R, float))


def write_case(files, dest, binary=None):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    for rel, txt in files.items():
        path = os.path.join(dest, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        if rel in ("Allrun", "Allclean", "run_slurm.sbatch", "Allrun.dryrun"):
            os.chmod(path, 0o755)
    for rel, b in (binary or {}).items():
        path = os.path.join(dest, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b)


# --------------------------------------------------------------------------- plans
def load_policy():
    """revision_spec.preregistered_policy (rev2.1) with the file hash; None when the spec file is absent."""
    if not os.path.exists(POLICY_PATH):
        return None
    return dict(path=os.path.relpath(POLICY_PATH, ROOT), sha256=sha256_file(POLICY_PATH),
                policy=json.load(open(POLICY_PATH))["preregistered_policy"])


def q1d_control_volume_example(g=1.23, area_in=2.5, eps=4.973):
    """Quasi-1-D J_in, J_out, W_x in units of p0 A* (constant gamma), outward normals."""
    def J(A, sup):
        M = mach_from_area_ratio(A, g, supersonic=sup)
        p = (1.0 + 0.5 * (g - 1.0) * M * M) ** (-g / (g - 1.0))
        return p * (1.0 + g * M * M) * A
    j_in, j_out = J(area_in, False), J(eps, True)
    return dict(gamma=g, A_in_over_A_star=area_in, epsilon=eps, J_in=j_in, J_out=j_out, W_x=j_in - j_out,
                rev1_form_J_in_plus_W_x=j_in + (j_in - j_out))


def celik_citations():
    pdf = os.path.join(ROOT, "propulsion_texts", "procedure-for-estimation-and-reporting-of-uncertainty-due-to-dis-2008.pdf")
    return dict(key="celik2008", title="Procedure for Estimation and Reporting of Uncertainty Due to Discretization in "
                "CFD Applications", doi="10.1115/1.2960953", pdf=os.path.relpath(pdf, ROOT),
                pdf_sha256=sha256_file(pdf) if os.path.exists(pdf) else None,
                pages=[dict(pdf_page=1, printed="078001-1", content="Preliminaries (iterative convergence); Step 1 "
                            "representative cell size h, Eqs. (1)-(2); Step 2 refinement factor r > 1.3 desirable"),
                       dict(pdf_page=2, printed="078001-2", content="Table 1; Step 3 apparent order Eqs. (3a)-(3c) with "
                            "q(p) and s = sgn(e32/e21), fixed-point iteration; e32/e21 < 0 oscillatory; Step 4 "
                            "Eq. (4) extrapolation; Step 5 Eqs. (5)-(7) e_a, e_ext, GCI_fine = 1.25 e_a/(r^p - 1)"),
                       dict(pdf_page=3, printed="078001-3", content="Appendix: iteration error Eq. (A1)"),
                       dict(pdf_page=4, printed="078001-4", content="Eqs. (A2)-(A3), limiter |lambda| < 2; iteration "
                            "error should be at least one order of magnitude below the discretization error")],
                verified="page images read by opus_b_B1 (docling_import/023580bbe990d03f/images/page-000{1..4}.png)")


def comparison_plan(src, manifests):
    pol = load_policy()
    pp = pol["policy"] if pol else {}
    return py(dict(
        schema="raosim.moc_ext.e13.comparison_plan.v1", status_label=STATUS_LABEL, template_version=TEMPLATE_VERSION,
        runtime_compatibility=RUNTIME_STATUS,
        evidence_classes=dict(
            numerical_verification="CFD discretisation (GCI with admissibility and order evidence), stationarity, "
                                   "iteration error; extraction code verified by B2 synthetic tests",
            benchmark_agreement="code-to-code MOC versus CFD on the same inviscid model and gas (CFD1a/b/c/k)",
            physical_validation="none (inviscid model on both sides)"),
        policy_source=dict(path=pol["path"], sha256=pol["sha256"], version=pp.get("version")) if pol else None,
        celik2008=celik_citations(),
        gci=pp.get("gci"), agreement=pp.get("agreement"), cfd1a_matching=pp.get("cfd1a_matching"),
        stationarity=dict(STATIONARITY, policy_text=pp.get("stationarity")),
        agree_order_evidence=(pp.get("gci") or {}).get("agree_order_evidence"),
        u_moc=dict(rule=("U_MOC is an admissible GCI of a ladder that holds the inflow-plane data fixed (R2-D7 forward "
                         "restart, option A); without it the CFD1a verdict is UNDETERMINED (option B). A two-level "
                         "difference such as the t19 baseline-versus-refined delta is never U_MOC and never enters "
                         "the band."),
                   never_added_to_band=(pp.get("agreement") or {}).get("never_added_to_band")),
        uncertainty_ledger_fields=["refinement_sensitivity (reported, never a bound)",
                                   "U_num: U_CFD and U_MOC GCI when AVAILABLE with order evidence",
                                   "iterative error (Celik A1-A3 on sampled histories; project adaptation)",
                                   "inflow-data defect (|mdot_faces/mdot_file - 1| from the case manifest)",
                                   "geometry: faceting family difference and wedge-angle difference (reported only)",
                                   "starting-model terms (reported only)"],
        control_volume=dict(
            identity="J_out = J_in - W_x for steady inviscid flow with S_f outward from the fluid",
            definitions=dict(
                J_outlet="sum over outlet faces of rho u_x (U . S_f) + p S_f,x (outletSurface)",
                J_in="minus the same sum over inlet faces (inletSurface), i.e. a positive inflow momentum + pressure "
                     "flux",
                W_x="sum over all wall faces (convergent and divergent) of p S_f,x with the exact wall-face table "
                    "(raosim_wall_faces.npz) and wallSurface cell data; pRef 0 (absolute pressure, forcesBase.C:687 "
                    "convention); no forces-family object is used"),
            cf_vac="C_F,vac = J_out/(p0 A*_wedge); cross-check (J_in - W_x)/(p0 A*_wedge)",
            quasi_1d_example=q1d_control_volume_example(),
            divergent_wall_split="W_x is also reported for the divergent face range (manifest wall_face_split)"),
        mass=dict(raw="patchFlowRate sums phi over outward S_f, so inflow is negative",
                  imbalance="|mdot_in,raw + mdot_out,raw|/mdot_out", c_d="mdot_out/mdot_1d_ideal (manifest "
                  "normalization)"),
        exit_mach=dict(definition="integral(M rho u_x dA)/integral(rho u_x dA) on x = x_E only (outlet patch faces; "
                                  "MOC side: exit-limited forward net, diagnostic harness until N0)",
                       cde_averages="C-D-E averages are separate, separately named diagnostics, never the exit-plane "
                                    "functional"),
        shock_sensor=pp.get("shock_sensor"),
        cases=[dict(case_id=m["case_id"], family=m["family"], level=m["level"], fingerprint=m["case_fingerprint_sha256"],
                    n_cells=m["mesh_and_numerics"]["n_cells"], wedge_total_deg=m["geometry"]["wedge_total_deg"],
                    inflow_mode=m["inflow"]["mode"]) for m in manifests],
        moc_reference=dict(files_sha256=src["files"], thrust_coefficient_vacuum=src["thrust_coefficient"],
                           E_state=src["E_state"]) if src else None,
        failure_handling="failed or undetermined comparisons stay recorded; no threshold relaxation",
        cannot_establish=["Physical validation (inviscid model on both sides)",
                          "Start-line or kernel error from CFD1a (shared by plane and compared value; CFD1k and K0)",
                          "Anything before the user runs the cases"]))


def handoff_schema():
    return dict(
        schema="raosim.moc_ext.shockfluid_nozzle_handoff.v1", status_label=STATUS_LABEL,
        mirrors="raosim/openfoam/handoff.py (VOFArtifactProvenance, VOFConvergenceStudy, VOFHandoffGate field names)",
        provenance=dict(case_id="str", case_fingerprint_sha256="sha256 from the case manifest",
                        wall_faces_npz_sha256="sha256 from the case manifest", solver_name="foamRun/shockFluid",
                        solver_version="str (from log header)", extraction_code_fingerprint_sha256="sha256 (B2 helper)"),
        run_evidence=dict(log_sha256={"log.blockMesh": "sha256", "log.checkMesh": "sha256", "log.foamRun": "sha256"},
                          final_time_s="float", n_flow_through_completed="float (integral flow-through time)",
                          inviscid_path_confirmed="bool or UNVERIFIED", check_mesh_result="Mesh OK. | Failed N"),
        functionals_per_mesh={"<case_id>": {"C_D": "float", "CF_vac": "float", "CF_vac_cross_check": "float",
                                            "CF_over_C_D": "float", "W_x_whole_wall": "float",
                                            "W_x_divergent": "float", "exit_mass_averaged_mach": "float",
                                            "mass_imbalance_last_ft": "float", "cf_drift_last_ft": "float"}},
        gates=[dict(name="str", passed="bool", detail="str", evidence_fingerprint_sha256="sha256", required="bool")])


# --------------------------------------------------------------------------- figure
def figure(out, X, R, sec, nx1, nr1, src, half):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK, "axes.linewidth": 0.7, "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.4), gridspec_kw=dict(height_ratios=[1.45, 1.0]))
    w = src["wall_raw"]
    xs_all = np.concatenate([np.linspace(X[k], X[k + 1], nx1[k] + 1)[:-1] for k in range(len(X) - 1)] + [X[-1:]])
    rs_all = np.interp(xs_all, X, R)
    for ax, xlim, ylim, stride, lw, equal in ((axs[0], (X[0] - 0.05, X[-1] + 0.05), (-0.05, R.max() + 0.1), 4, 0.25, True),
                                              (axs[1], (-0.3, 0.5), (0.0, 1.25), 1, 0.15, False)):
        for i in range(0, xs_all.size, stride):
            if xlim[0] <= xs_all[i] <= xlim[1]:
                ax.plot([xs_all[i], xs_all[i]], [0, rs_all[i]], color=MUTED, lw=lw, alpha=0.7)
        m = (xs_all >= xlim[0] - 0.05) & (xs_all <= xlim[1] + 0.05)
        for j in range(0, nr1 + 1, 4 if stride > 1 else 1):
            ax.plot(xs_all[m], rs_all[m] * j / nr1, color=MUTED, lw=lw, alpha=0.7)
        for k in range(len(X)):
            if k in (0, len(X) - 1) or sec[k] != sec[k - 1]:
                ax.plot([X[k], X[k]], [0, R[k]], color=INK, lw=0.9)
        ax.plot(X, R, color=INK, lw=1.0)
        ax.plot([X[0], X[-1]], [0, 0], color=INK, lw=1.0)
        ax.plot(w[:, 0], w[:, 1], "--", color=ACCENT, lw=1.0)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if equal:
            ax.set_aspect("equal")
        ax.set_xlabel(r"$x/R_t$ (-)")
        ax.set_ylabel(r"$r/R_t$ (-)")
    axs[0].plot([], [], color=INK, lw=1.0, label="block outline and section boundaries (wall on wedge-plane edges)")
    axs[0].plot([], [], "--", color=ACCENT, lw=1.0, label="MOC wall, t19 refined (wall_raw)")
    axs[0].plot([], [], color=MUTED, lw=0.6, label="coarse-mesh cell lines (every 4th)")
    axs[0].legend(loc="upper left", frameon=False, fontsize=7)
    axs[0].text(0.995, 0.03, "(a)", transform=axs[0].transAxes, ha="right", va="bottom", fontsize=9)
    axs[1].text(0.995, 0.03, "(b) throat region, all coarse cell lines, axes not to scale", transform=axs[1].transAxes,
                ha="right", va="bottom", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    fig.tight_layout()
    base = os.path.join(out, "e13_mesh_preview")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    return base


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--source", choices=("refined", "baseline"), default=DEFAULTS["source"])
    ap.add_argument("--wedge-total-deg", type=float, default=DEFAULTS["wedge_total_deg"])
    ap.add_argument("--turn-limit-deg", type=float, default=DEFAULTS["turn_limit_deg"])
    ap.add_argument("--coarse-nr", type=int, default=DEFAULTS["coarse_nr"])
    ap.add_argument("--coarse-dx-rt", type=float, default=DEFAULTS["coarse_dx_rt"])
    args = ap.parse_args(argv)
    out = os.path.abspath(args.out)
    if os.path.commonpath([out, os.path.join(PLAN, "opus_b")]) == os.path.join(PLAN, "opus_b"):
        raise SystemExit("refusing to write under the recorded rev1 output directory opus_b/")
    t0 = time.time()
    p = dict(DEFAULTS)
    p.update(source=args.source, wedge_total_deg=args.wedge_total_deg, turn_limit_deg=args.turn_limit_deg,
             coarse_nr=args.coarse_nr, coarse_dx_rt=args.coarse_dx_rt)
    src = load_source(p["source"])
    p["gamma"] = src["gamma"]
    X, R, sec, geo = build_wall(src, p)
    nx1 = np.ones(len(X) - 1, dtype=int)
    os.makedirs(out, exist_ok=True)
    manifests, level_info = [], {}
    determinism = {}
    for name, factor, wedge in LEVELS:
        pc = dict(p, wedge_total_deg=wedge) if wedge is not None else p
        spec = dict(case_id=f"nozzleB_shockfluid_{name}", level=name,
                    refinement=dict(factor=factor, turn_limit_deg=p["turn_limit_deg"], coarse_dx_rt=p["coarse_dx_rt"],
                                    nr=p["coarse_nr"] * factor, geometry_consistent=False))
        files, man, mesh = build_package(src, pc, name, factor, X, R, sec, geo, nx1, spec)
        files2, man2, mesh2 = build_package(src, pc, name, factor, X, R, sec, geo, nx1, spec)
        determinism[name] = (all(files[k] == files2[k] for k in files) and set(files) == set(files2)
                             and mesh["wall_faces_npz"] == mesh2["wall_faces_npz"])
        dest = os.path.join(out, "cases", man["case_id"])
        write_case(files, dest, {WALL_FACES_NAME: mesh["wall_faces_npz"]})
        disk = {rel: sha256_file(os.path.join(dest, *rel.split("/"))) for rel in list(files) + [WALL_FACES_NAME]}
        mem = {rel: sha256_bytes(txt.encode()) for rel, txt in files.items()}
        mem[WALL_FACES_NAME] = sha256_bytes(mesh["wall_faces_npz"])
        determinism[name + "_disk_matches_memory"] = disk == mem
        manifests.append(man)
        level_info[name] = dict(case_dir=os.path.relpath(dest, ROOT), case_fingerprint_sha256=man["case_fingerprint_sha256"],
                                n_cells=man["mesh_and_numerics"]["n_cells"], radial_cells=mesh["nr"],
                                axial_cells=int(mesh["nx"].sum()), static_checks_all_pass=man["static_checks"]["all_pass"],
                                wall_face_closure_passed=man["gates"]["wall_face_closure_passed"],
                                wedge_total_deg=pc["wedge_total_deg"], role=man["mesh_and_numerics"]["role"],
                                flow_through=man["run_controls"]["flow_through"], file_sha256=disk)
    cp_path = os.path.join(out, "comparison_plan.json")
    with open(cp_path, "w") as f:
        json.dump(comparison_plan(src, manifests), f, indent=1, sort_keys=False)
    hs_path = os.path.join(out, "handoff_schema.json")
    with open(hs_path, "w") as f:
        json.dump(handoff_schema(), f, indent=1)
    set_manifest = dict(schema="raosim.moc_ext.e13.case_set.v1", status_label=STATUS_LABEL, solver_executed=False,
                        runtime_compatibility=RUNTIME_STATUS, levels=level_info, refinement_ratio=2.0,
                        note="fixed-polyline Nozzle-B full-convergent set; the rev2 family case set is written by "
                             "moc_ext_cfd_case_families.py", source_contour=src["files"],
                        parameters={k: v for k, v in p.items()},
                        set_fingerprint_sha256=sha256_bytes(canonical({k: v["case_fingerprint_sha256"]
                                                                       for k, v in level_info.items()})))
    sm_path = os.path.join(out, "case_set_manifest.json")
    with open(sm_path, "w") as f:
        json.dump(py(set_manifest), f, indent=1, default=list)
    half = 0.5 * math.radians(p["wedge_total_deg"])
    base = figure(out, X / p["rt_m"], R / p["rt_m"], sec, nx1, p["coarse_nr"], src, half)
    script = os.path.abspath(__file__)
    all_static = all(m["static_checks"]["all_pass"] for m in manifests)
    closure_ok = all(m["gates"]["wall_face_closure_passed"] for m in manifests)
    deterministic = all(determinism.values())
    status = "PASS" if (all_static and closure_ok and deterministic and geo["polyline_turn_ok"]
                        and geo["segment_ratio_ok"]) else "FAIL"
    loaded = sorted(os.path.relpath(m.__file__, ROOT) for n_, m in sys.modules.items()
                    if (n_ == "lrekit" or n_.startswith("lrekit.")) and getattr(m, "__file__", None))
    result = dict(
        id="E13", template_version=TEMPLATE_VERSION, status=status, status_label=STATUS_LABEL,
        evidence_class="verification of generated files only", runtime_compatibility=RUNTIME_STATUS,
        command=" ".join([".venv-jax/bin/python", os.path.relpath(script, ROOT)] + list(argv if argv is not None else sys.argv[1:])),
        git_head=git_head_noproc(), script=os.path.relpath(script, ROOT), script_sha256=sha256_file(script),
        raosim_sources_sha256={f: sha256_file(os.path.join(ROOT, f)) for f in loaded},
        inputs=src["files"], configuration=py(p),
        metrics=py(dict(levels=level_info, geometry=geo, determinism=determinism,
                        static_checks_coarse=manifests[0]["static_checks"],
                        n_unverified_entries=len(manifests[0]["unverified_entries"]))),
        figures={"e13_mesh_preview": {"pdf": os.path.relpath(base + ".pdf", ROOT), "pdf_sha256": sha256_file(base + ".pdf"),
                                      "png": os.path.relpath(base + ".png", ROOT), "png_sha256": sha256_file(base + ".png")}},
        outputs={os.path.relpath(x, ROOT): sha256_file(x) for x in (cp_path, hs_path, sm_path)},
        wall_time_s=time.time() - t0, processes_spawned=0,
        not_established="Anything about the flow; that blockMesh, checkMesh or shockFluid accept the files.")
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else list(o))
    print(json.dumps(dict(status=status, levels={k: (v["n_cells"], v["static_checks_all_pass"],
                                                     v["wall_face_closure_passed"]) for k, v in level_info.items()},
                          determinism=determinism), indent=1, default=str))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
