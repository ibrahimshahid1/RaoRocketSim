"""CFDX extraction (rev2 work package B2): typed SI data, readers for OpenFOAM-13 outputs,
face quadrature, control-volume balance, exit-plane functionals, realised inlet stagnation
state and the signed Lovely-Haimes shock sensor.

Opt-in research code; not imported by any library or default solver path. Nothing here runs
OpenFOAM. Format facts are cited to OpenFOAM-13 source at the pinned commit (SOURCE_EVIDENCE;
copies and sha256 in builds/moc_extensions_plan_2026-11-21/rev2/opus_b_B2/of13_src/). Anything
not confirmed there is listed in UNVERIFIED_FOR_CFD0 for the user's CFD0 dry run.

Shock sensor: Lovely and Haimes 1999 (propulsion_texts/lovely1999.pdf) PDF p.2 (printed 297):
shock where M . grad p/|grad p| >= 1, expansions excluded by the sign; PDF p.6 (printed 301):
small-gradient false indications and threshold choice from the count-curve derivative.
"""
from __future__ import annotations

import gzip
import hashlib
import math
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

OF_COMMIT = "65eda17ad4caa916bfd0606039db92509670f9f7"
OF_RAW = f"https://raw.githubusercontent.com/OpenFOAM/OpenFOAM-13/{OF_COMMIT}/"
AVAILABLE = "AVAILABLE"
UNAVAILABLE = "UNAVAILABLE"
UNAVAILABLE_SURFACE_MISMATCH = "UNAVAILABLE_SURFACE_MISMATCH"
R_UNIVERSAL = 8314.46261815324
SURFACE_KINDS = ("exit_plane", "cde", "other")
EXIT_PLANE_TOL_RT = 1e-9
ASCII_VTK_REL_RESOLUTION = 5e-6
BINARY_VTK_REL_RESOLUTION = 2.0 ** -24

SOURCE_EVIDENCE = [
    dict(claim="surfaces function object writes <case>/postProcessing/<name>/<time>/<surfaceName>.vtk",
         file="src/sampling/sampledSurface/sampledSurfaces/sampledSurfaces.C", lines="168-174, 308, 372-386",
         also="src/OpenFOAM/db/functionObjects/writeFile/writeFile.C:32-35 (outputPrefix postProcessing); "
              "src/sampling/sampledSurface/writers/vtk/vtkSurfaceWriter.C:68-70 (surfaceName + '.vtk')",
         status="V13_SOURCE"),
    dict(claim="VTK surface writer: legacy format, ASCII unless the function dictionary sets writeFormat binary",
         file="src/sampling/sampledSurface/writers/vtk/vtkSurfaceWriter.C", lines="68-83",
         also="vtkSurfaceWriter.H:27-29; surfaceWriter.C:54-68 (writeFormat default ASCII); "
              "sampledSurfaces.C:205-208 (writer built from the function dictionary)", status="V13_SOURCE"),
    dict(claim="header '# vtk DataFile Version 2.0', title line ('sampleSurface'), ASCII|BINARY, DATASET POLYDATA",
         file="src/fileFormats/vtk/vtkWriteOps.C", lines="184-202",
         also="vtkWritePolyDataTemplates.C:103-104; vtkSurfaceWriter.C:71", status="V13_SOURCE"),
    dict(claim="POINTS <n> float; coordinates cast to float (single precision)",
         file="src/fileFormats/vtk/vtkWritePolyDataTemplates.C", lines="106-119", status="V13_SOURCE"),
    dict(claim="POLYGONS <nFaces> <nFaces + nNodes>, each face '<n> i0 .. i(n-1)'",
         file="src/fileFormats/vtk/vtkWritePolyDataTemplates.C", lines="158-179", status="V13_SOURCE"),
    dict(claim="CELL_DATA <nFaces>, FIELD attributes <n>, per field '<name> <nComponents> <n> float' then values "
               "component-interleaved per face",
         file="src/fileFormats/vtk/vtkWritePolyDataTemplates.C", lines="31-77, 210-235", status="V13_SOURCE"),
    dict(claim="POINT_DATA when interpolate true; CELL_DATA (face values) when interpolate false",
         file="src/sampling/sampledSurface/writers/vtk/vtkSurfaceWriter.C", lines="78",
         also="sampledSurfaces.C:381 (s.interpolate()); vtkWritePolyDataTemplates.C:182-236", status="V13_SOURCE"),
    dict(claim="ASCII values separated by spaces with a newline after every element i > 0 with i % 10 == 0; "
               "binary values big-endian 32-bit (swapWords on little-endian hosts)",
         file="src/fileFormats/vtk/vtkWriteOps.C", lines="78-168", status="V13_SOURCE"),
    dict(claim="the VTK file is written through a plain std::ofstream (no precision call), so ASCII floats carry "
               "the C++ default 6 significant digits, not controlDict writePrecision",
         file="src/fileFormats/vtk/vtkWritePolyDataTemplates.C", lines="100",
         also="vtkWriteOps.C:100-113 ('os << fField[i]'); default precision 6 is the C++ standard, not an "
              "OpenFOAM line", status="V13_SOURCE (precision consequence: C++ standard)"),
    dict(claim="patch surface faces are the patch faces in patch order (localFaces of the mesh faces), "
               "not triangulated by default",
         file="src/sampling/sampledSurface/sampledPatch/sampledPatch.C", lines="67-68, 121-177", status="V13_SOURCE"),
    dict(claim="patch surface face values are the boundaryField values of the sampled field",
         file="src/sampling/sampledSurface/sampledPatch/sampledPatchTemplates.C", lines="31-48",
         status="V13_SOURCE"),
    dict(claim="sets function object writes <case>/postProcessing/<name>/<time>/<setName>.xy (raw format, OFstream)",
         file="src/sampling/sampledSet/writers/raw/rawSetWriter.C", lines="106-112",
         also="src/sampling/sampledSet/sampledSets/sampledSets.C:96-101, 128-131, 247-250; "
              "etc/caseDicts/functions/graphs/graph.cfg (setFormat raw); graphUniform.cfg (set name 'line')",
         status="V13_SOURCE"),
    dict(claim="raw set: first line '#' then column names (axis names, field names with _x/_y/_z for vectors), "
               "space-separated values, one point per line, blank lines between segments",
         file="src/sampling/sampledSet/writers/raw/rawSetWriter.C", lines="114-147",
         also="src/sampling/sampledSet/writers/setWriter.C:43-58, 118-243; setWriterTemplates.C:31-49",
         status="V13_SOURCE"),
    dict(claim="surfaceFieldValue log file <case>/postProcessing/<name>/<startTime>/surfaceFieldValue.dat",
         file="src/OpenFOAM/db/functionObjects/logFiles/logFiles.C", lines="32-50",
         also="fieldValue.C:93 (resetName(valueType_)); surfaceFieldValue.C:542; surfaceFieldValue.H:415 "
              "(TypeName surfaceFieldValue)", status="V13_SOURCE"),
    dict(claim=".dat header '# Selection : patch(<name>)', '# Faces : n', '# Area : a', '# Time<TAB>op(field)'; "
               "rows 'time<TAB>value' with vectors as '(x y z)'",
         file="src/functionObjects/field/fieldValues/surfaceFieldValue/surfaceFieldValue.C", lines="403-434, 734-751",
         also="surfaceFieldValueTemplates.C:339-341; writeFile.C:42-46, 109-117, 141-144; "
              "writeFileTemplates.C:28-39", status="V13_SOURCE"),
    dict(claim="patchFlowRate = surfaceFieldValue sum of phi over the patch faces (mass flux for shockFluid)",
         file="etc/caseDicts/functions/surfaceFieldValue/patchFlowRate", lines="15-21", status="V13_ETC_TEMPLATE"),
    dict(claim=".dat and .xy numbers use controlDict writePrecision (IOstream::defaultPrecision via OSstream)",
         file="src/OpenFOAM/db/Time/TimeIO.C", lines="152-157",
         also="src/OpenFOAM/db/IOstreams/Sstreams/OSstreamI.H:47", status="V13_SOURCE"),
    dict(claim="vol field file: 'dimensions', 'internalField uniform v' or 'nonuniform List<T> N ( ... )', "
               "'boundaryField { ... }'",
         file="src/OpenFOAM/fields/GeometricFields/GeometricField/GeometricField.C", lines="2093-2095",
         also="DimensionedFieldIO.C:135-143; Field.C:666-693 (uniform when all equal); UListIO.C:34-53 "
              "(List<T> prefix), 94-160 (N{v}, N(...) for size < 11, multi-line otherwise)", status="V13_SOURCE"),
    dict(claim="writeCellCentres writes volVectorField C and volScalarFields Ccx, Ccy, Ccz (mesh_.C().name() + componentNames) at write time",
         file="src/functionObjects/field/writeCellCentres/writeCellCentres.C", lines="66-115 (names: 97-100)",
         also="etc/caseDicts/functions/fields/writeCellCentres; MEASURED /scratch/rrs/exp/C_V3_L1/0.016429395/Ccx", status="V13_SOURCE"),
    dict(claim="polyMesh faces are written as a plain faceList in ASCII (CompactIOList switches type)",
         file="src/OpenFOAM/db/IOobjects/CompactIOList/CompactIOList.C", lines="366-386, 533-534",
         status="V13_SOURCE"),
    dict(claim="polyMesh boundary: N ( name { type; [inGroups]; nFaces; startFace; } ... )",
         file="src/OpenFOAM/meshes/polyMesh/polyBoundaryMesh/polyBoundaryMesh.C", lines="1192-1211",
         also="polyPatch.C:355-361", status="V13_SOURCE"),
    dict(claim="NASA-7 (janaf): low set for T < Tcommon else high; Cp, ha = sum a_k T^(k+1)/(k+1) + a5, "
               "s = a0 ln T + ... + a6 (Cp/R basis scaled by R)",
         file="src/thermophysicalModels/specie/thermo/janaf/janafThermoI.H", lines="30-46, 168-207, 233-247",
         also="janafThermo.C:59-81 (coefficients times R)", status="V13_SOURCE"),
    dict(claim="MachNo result field 'Ma' = |U|/sqrt(gamma p/rho); grad(field=p, result=gradp) writes 'gradp'",
         file="src/functionObjects/field/MachNo/MachNo.C", lines="63-67, 87",
         also="scout_openfoam Q5 (grad.C:68, fieldExpression.C:42-63)", status="V13_SOURCE (scout_openfoam)"),
]
UNVERIFIED_FOR_CFD0 = [
    "boundary-face orientation of the VTK polygons (OpenFOAM's outward boundary-face convention is not read here); "
    "the reader re-orients by the geometric rule and reports flips",
    "wedge axis faces: whether blockMesh writes the axis-adjacent inlet/outlet faces as triangles or degenerate quads "
    "(the reader handles any polygon; zero-area faces are refused)",
    "binary legacy VTK label width (int32 assumed: WM_LABEL_SIZE 32 default not read)",
    "time-directory naming of postProcessing/<name>/<time> under adjustTimeStep (reader sorts numerically)",
    "restart behaviour of surfaceFieldValue.dat (a new <startTime> directory per run start is assumed; rows at or "
    "after a later file's first time are taken from the later file)",
    "presence of 'C' (writeCellCentres) or of a graphUniform line-scan family for the shock sensor",
    "field names written by the case: p, T, U, rho, Ma, gradp (grad result name) and phi",
    "writeCompression: .gz files are read when the plain file is absent",
]


def _uncertainty_module():
    import importlib.util
    import sys
    name = "moc_ext_cfd_uncertainty"
    for key in ("tests.experiments.nozzle." + name, name):
        if key in sys.modules:
            return sys.modules[key]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes()).hexdigest()


def _arr(name, a, shape=None, positive=False, nonneg=False):
    a = np.asarray(a, dtype=float)
    if shape is not None and (a.ndim != len(shape) or any(s is not None and s != d for s, d in zip(shape, a.shape))):
        raise ValueError(f"{name}: shape {a.shape} != {shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: non-finite values")
    if positive and not np.all(a > 0):
        raise ValueError(f"{name}: values must be > 0")
    if nonneg and not np.all(a >= 0):
        raise ValueError(f"{name}: values must be >= 0")
    return a


# --------------------------------------------------------------------------- typed SI data
@dataclass(frozen=True)
class SurfaceIdentity:
    kind: str
    x_m: float | None = None
    polyline_sha256: str | None = None
    patch: str | None = None
    source: str = ""

    def __post_init__(self):
        if self.kind not in SURFACE_KINDS:
            raise ValueError(f"surface kind {self.kind!r} not in {SURFACE_KINDS}")
        if self.x_m is not None and not math.isfinite(self.x_m):
            raise ValueError("x_m must be finite")


@dataclass(frozen=True)
class Nasa7:
    Tlow_k: float
    Tcommon_k: float
    Thigh_k: float
    low: tuple
    high: tuple

    def __post_init__(self):
        if len(self.low) != 7 or len(self.high) != 7:
            raise ValueError("NASA-7 needs 7 low and 7 high coefficients")
        _arr("nasa7 coefficients", list(self.low) + list(self.high))
        if not (self.Tlow_k < self.Thigh_k and self.Tcommon_k > self.Tlow_k and self.Tcommon_k <= self.Thigh_k):
            raise ValueError("need Tlow < Tcommon <= Thigh (janafThermo.C checkInputData)")


@dataclass(frozen=True)
class GasModel:
    model: str
    R_J_per_kgK: float
    gamma: float | None = None
    nasa7: Nasa7 | None = None

    def __post_init__(self):
        if not (math.isfinite(self.R_J_per_kgK) and self.R_J_per_kgK > 0):
            raise ValueError("R must be finite and > 0")
        if self.model == "constant_gamma":
            if self.gamma is None or not (math.isfinite(self.gamma) and self.gamma > 1.0):
                raise ValueError("constant_gamma needs gamma > 1")
        elif self.model == "nasa7_frozen":
            if self.nasa7 is None:
                raise ValueError("nasa7_frozen needs coefficients")
        else:
            raise ValueError(f"unknown gas model {self.model!r}")

    @classmethod
    def constant_gamma(cls, gamma, R_J_per_kgK):
        return cls("constant_gamma", float(R_J_per_kgK), gamma=float(gamma))

    @classmethod
    def from_manifest(cls, gas: dict):
        R = gas.get("R_J_per_kgK") or R_UNIVERSAL / float(gas["molWeight_kg_per_kmol"])
        if gas["model"] == "constant_gamma":
            return cls.constant_gamma(gas["gamma"], R)
        n = gas["nasa7"]
        return cls("nasa7_frozen", float(R), nasa7=Nasa7(float(n["Tlow"]), float(n["Tcommon"]), float(n["Thigh"]),
                                                         tuple(n["low"]), tuple(n["high"])))

    def _coeffs(self, T):
        n = self.nasa7
        T = np.asarray(T, dtype=float)
        lo, hi = np.asarray(n.low), np.asarray(n.high)
        return np.where((T < n.Tcommon_k)[..., None], lo, hi)

    def in_range(self, T):
        if self.model == "constant_gamma":
            return np.ones_like(np.asarray(T, dtype=float), dtype=bool)
        T = np.asarray(T, dtype=float)
        return (T >= self.nasa7.Tlow_k) & (T <= self.nasa7.Thigh_k)

    def cp(self, T):
        T = np.asarray(T, dtype=float)
        if self.model == "constant_gamma":
            return np.full_like(T, self.gamma * self.R_J_per_kgK / (self.gamma - 1.0))
        a = self._coeffs(T)
        return self.R_J_per_kgK * ((((a[..., 4] * T + a[..., 3]) * T + a[..., 2]) * T + a[..., 1]) * T + a[..., 0])

    def h(self, T):
        T = np.asarray(T, dtype=float)
        if self.model == "constant_gamma":
            return self.cp(T) * T
        a = self._coeffs(T)
        return self.R_J_per_kgK * (((((a[..., 4] / 5.0 * T + a[..., 3] / 4.0) * T + a[..., 2] / 3.0) * T
                                     + a[..., 1] / 2.0) * T + a[..., 0]) * T + a[..., 5])

    def s0(self, T):
        T = np.asarray(T, dtype=float)
        if self.model == "constant_gamma":
            return self.cp(T) * np.log(T)
        a = self._coeffs(T)
        return self.R_J_per_kgK * ((((a[..., 4] / 4.0 * T + a[..., 3] / 3.0) * T + a[..., 2] / 2.0) * T
                                    + a[..., 1]) * T + a[..., 0] * np.log(T) + a[..., 6])

    def gamma_of(self, T):
        cp = self.cp(T)
        return cp / (cp - self.R_J_per_kgK)

    def a(self, T):
        T = np.asarray(T, dtype=float)
        return np.sqrt(self.gamma_of(T) * self.R_J_per_kgK * T)

    def mach(self, U_m_s, T_k):
        U = np.asarray(U_m_s, dtype=float)
        return np.linalg.norm(U, axis=-1) / self.a(T_k)

    def T_from_h(self, h_target, T_guess):
        T = np.array(T_guess, dtype=float, copy=True)
        for _ in range(100):
            dT = (self.h(T) - h_target) / self.cp(T)
            T = T - dT
            if np.all(np.abs(dT) <= 1e-13 * np.abs(T)):
                break
        return T

    def stagnation(self, T_k, p_pa, U_m_s):
        """Frozen isentropic stagnation state: h(T0) = h(T) + |U|^2/2, ln(p0/p) = (s0(T0) - s0(T))/R."""
        T = np.asarray(T_k, dtype=float)
        V2 = np.sum(np.asarray(U_m_s, dtype=float) ** 2, axis=-1)
        if self.model == "constant_gamma":
            T0 = T + 0.5 * V2 / self.cp(T)
        else:
            T0 = self.T_from_h(self.h(T) + 0.5 * V2, T + 0.5 * V2 / self.cp(T))
        p0 = np.asarray(p_pa, dtype=float) * np.exp((self.s0(T0) - self.s0(T)) / self.R_J_per_kgK)
        return T0, p0


@dataclass(frozen=True)
class FaceData:
    patch: str
    identity: SurfaceIdentity
    centre_m: np.ndarray
    Sf_m2: np.ndarray
    p_pa: np.ndarray
    T_k: np.ndarray | None = None
    rho_kg_m3: np.ndarray | None = None
    U_m_s: np.ndarray | None = None
    orientation: str = ""

    def __post_init__(self):
        c = _arr("centre_m", self.centre_m, (None, 3))
        n = c.shape[0]
        sf = _arr("Sf_m2", self.Sf_m2, (n, 3))
        if not np.all(np.linalg.norm(sf, axis=1) > 0):
            raise ValueError("Sf_m2: zero-area face")
        object.__setattr__(self, "centre_m", c)
        object.__setattr__(self, "Sf_m2", sf)
        object.__setattr__(self, "p_pa", _arr("p_pa", self.p_pa, (n,), positive=True))
        if self.T_k is not None:
            object.__setattr__(self, "T_k", _arr("T_k", self.T_k, (n,), positive=True))
        if self.rho_kg_m3 is not None:
            object.__setattr__(self, "rho_kg_m3", _arr("rho_kg_m3", self.rho_kg_m3, (n,), positive=True))
        if self.U_m_s is not None:
            object.__setattr__(self, "U_m_s", _arr("U_m_s", self.U_m_s, (n, 3)))

    @property
    def n(self):
        return self.centre_m.shape[0]

    def require(self, *names):
        missing = [nm for nm in names if getattr(self, nm) is None]
        if missing:
            raise ValueError(f"face set {self.patch}: missing {missing}")


@dataclass(frozen=True)
class CellData:
    centre_m: np.ndarray
    U_m_s: np.ndarray
    p_pa: np.ndarray
    gradp_pa_per_m: np.ndarray
    T_k: np.ndarray | None = None
    Ma: np.ndarray | None = None
    volume_m3: np.ndarray | None = None

    def __post_init__(self):
        c = _arr("centre_m", self.centre_m, (None, 3))
        n = c.shape[0]
        object.__setattr__(self, "centre_m", c)
        object.__setattr__(self, "U_m_s", _arr("U_m_s", self.U_m_s, (n, 3)))
        object.__setattr__(self, "p_pa", _arr("p_pa", self.p_pa, (n,), positive=True))
        object.__setattr__(self, "gradp_pa_per_m", _arr("gradp_pa_per_m", self.gradp_pa_per_m, (n, 3)))
        if self.T_k is not None:
            object.__setattr__(self, "T_k", _arr("T_k", self.T_k, (n,), positive=True))
        if self.Ma is not None:
            object.__setattr__(self, "Ma", _arr("Ma", self.Ma, (n,), nonneg=True))
        if self.volume_m3 is not None:
            object.__setattr__(self, "volume_m3", _arr("volume_m3", self.volume_m3, (n,), positive=True))

    @property
    def n(self):
        return self.centre_m.shape[0]


@dataclass(frozen=True)
class MocProfile:
    x_m: np.ndarray
    r_m: np.ndarray
    M: np.ndarray
    theta_rad: np.ndarray
    rt_m: float
    identity: SurfaceIdentity

    def __post_init__(self):
        x = _arr("x_m", self.x_m, (None,))
        n = x.shape[0]
        object.__setattr__(self, "x_m", x)
        object.__setattr__(self, "r_m", _arr("r_m", self.r_m, (n,), nonneg=True))
        object.__setattr__(self, "M", _arr("M", self.M, (n,), positive=True))
        object.__setattr__(self, "theta_rad", _arr("theta_rad", self.theta_rad, (n,)))
        if not (math.isfinite(self.rt_m) and self.rt_m > 0):
            raise ValueError("rt_m must be finite and > 0")
        if n < 2:
            raise ValueError("profile needs >= 2 samples")


# --------------------------------------------------------------------------- file helpers
def _resolve(path):
    p = Path(path)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    return gz if gz.exists() else None


def _read_bytes(path):
    p = _resolve(path)
    if p is None:
        return None, None
    data = p.read_bytes()
    if p.suffix == ".gz":
        data = gzip.decompress(data)
    return p, data


@dataclass
class ReadResult:
    status: str
    reason: str
    path: str | None = None
    sha256: str | None = None

    @property
    def ok(self):
        return self.status == AVAILABLE


def list_time_dirs(directory):
    d = Path(directory)
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        if p.is_dir():
            try:
                out.append((float(p.name), p))
            except ValueError:
                pass
    return [p for _, p in sorted(out, key=lambda t: t[0])]


def postprocessing_files(case_dir, fo_name, file_name):
    """All <case>/postProcessing/<fo_name>/<time>/<file_name> in numeric time order."""
    out = []
    for d in list_time_dirs(Path(case_dir) / "postProcessing" / fo_name):
        p = _resolve(d / file_name)
        if p is not None:
            out.append(p)
    return out


# --------------------------------------------------------------------------- legacy VTK polydata
@dataclass
class VtkPolyData(ReadResult):
    title: str = ""
    encoding: str = ""
    points_m: np.ndarray | None = None
    faces: list = field(default_factory=list)
    cell_data: dict = field(default_factory=dict)
    point_data: dict = field(default_factory=dict)
    value_rel_resolution: float | None = None


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.i = 0

    def line(self):
        j = self.data.find(b"\n", self.i)
        if j < 0:
            if self.i >= len(self.data):
                raise EOFError("unexpected end of file")
            j = len(self.data)
        s = self.data[self.i:j].decode("ascii", "replace").strip()
        self.i = j + 1
        return s

    def nonblank(self):
        while True:
            s = self.line()
            if s:
                return s

    def binary(self, n, dtype):
        nb = n * np.dtype(dtype).itemsize
        if self.i + nb > len(self.data):
            raise EOFError("truncated binary block")
        a = np.frombuffer(self.data, dtype=dtype, count=n, offset=self.i).astype(float if "f" in dtype else np.int64)
        self.i += nb
        if self.i < len(self.data) and self.data[self.i:self.i + 1] == b"\n":
            self.i += 1
        return a


class _Tokens:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def take(self, n):
        if self.i + n > len(self.t):
            raise EOFError("truncated ASCII block")
        out = self.t[self.i:self.i + n]
        self.i += n
        return out

    def next(self):
        return self.take(1)[0]

    def done(self):
        return self.i >= len(self.t)


def read_vtk_polydata(path, require_fields=()) -> VtkPolyData:
    """Legacy VTK POLYDATA as written by vtkWritePolyData (SOURCE_EVIDENCE); ASCII and big-endian binary.
    Every block ends with a newline (vtkWriteOps.C:96, 113), so a file not ending in one is partial."""
    p, data = _read_bytes(path)
    if p is None:
        return VtkPolyData(UNAVAILABLE, "missing file", str(path))
    res = VtkPolyData(AVAILABLE, "read", str(p), hashlib.sha256(data).hexdigest())
    if not data.endswith(b"\n"):
        return VtkPolyData(UNAVAILABLE, "partial or malformed VTK: no final newline", str(p), res.sha256)
    try:
        cur = _Cursor(data)
        head = cur.line()
        if not head.startswith("# vtk DataFile"):
            raise ValueError(f"not a legacy VTK file: {head!r}")
        res.title = cur.line()
        res.encoding = cur.nonblank().upper()
        if res.encoding not in ("ASCII", "BINARY"):
            raise ValueError(f"unknown encoding {res.encoding!r}")
        if cur.nonblank().split() != ["DATASET", "POLYDATA"]:
            raise ValueError("expected DATASET POLYDATA")
        binary = res.encoding == "BINARY"
        res.value_rel_resolution = BINARY_VTK_REL_RESOLUTION if binary else ASCII_VTK_REL_RESOLUTION
        tok = None if binary else _Tokens(data[cur.i:].split())

        def header():
            if binary:
                if cur.i >= len(data) or not data[cur.i:].strip():
                    return None
                return cur.nonblank().split()
            if tok.done():
                return None
            w = tok.next().decode()
            if w in ("POINTS", "POLYGONS", "VERTICES", "LINES"):
                return [w] + [t.decode() for t in tok.take(2)]
            if w in ("CELL_DATA", "POINT_DATA"):
                return [w, tok.next().decode()]
            if w == "FIELD":
                return [w] + [t.decode() for t in tok.take(2)]
            return [w] + [t.decode() for t in tok.take(3)]

        def floats(n):
            if binary:
                return cur.binary(n, ">f4")
            return np.array(tok.take(n), dtype=float)

        def ints(n):
            if binary:
                return cur.binary(n, ">i4")
            return np.array(tok.take(n), dtype=np.int64)

        current = None
        npoints = None
        while True:
            hd = header()
            if hd is None:
                break
            key = hd[0]
            if key == "POINTS":
                npoints = int(hd[1])
                res.points_m = floats(3 * npoints).reshape(npoints, 3)
            elif key in ("POLYGONS", "VERTICES", "LINES"):
                nf, size = int(hd[1]), int(hd[2])
                flat = ints(size)
                items, k = [], 0
                for _ in range(nf):
                    m = int(flat[k])
                    items.append(flat[k + 1:k + 1 + m].astype(np.int64))
                    k += 1 + m
                if k != size:
                    raise ValueError(f"{key} size mismatch")
                if key == "POLYGONS":
                    res.faces = items
            elif key in ("CELL_DATA", "POINT_DATA"):
                current = (res.cell_data if key == "CELL_DATA" else res.point_data, int(hd[1]))
            elif key == "FIELD":
                nfield = int(hd[2])
                for _ in range(nfield):
                    fh = header()
                    if fh is None:
                        raise EOFError("missing field header")
                    name, ncmp, ntup, typ = fh[0], int(fh[1]), int(fh[2]), fh[3]
                    if current is None or ntup != current[1]:
                        raise ValueError(f"field {name}: {ntup} tuples, section expects "
                                         f"{None if current is None else current[1]}")
                    vals = ints(ncmp * ntup) if typ == "int" else floats(ncmp * ntup)
                    current[0][name] = vals.reshape(ntup, ncmp) if ncmp > 1 else vals.astype(float)
            else:
                raise ValueError(f"unsupported section {key!r}")
        if res.points_m is None or not res.faces:
            raise ValueError("no POINTS or no POLYGONS")
        if any(np.any(f < 0) or np.any(f >= npoints) for f in res.faces):
            raise ValueError("face index out of range")
        if not np.all(np.isfinite(res.points_m)):
            raise ValueError("non-finite point coordinates")
    except (EOFError, ValueError, IndexError) as exc:
        return VtkPolyData(UNAVAILABLE, f"partial or malformed VTK: {exc}", str(p), res.sha256)
    miss = [f for f in require_fields if f not in res.cell_data and f not in res.point_data]
    if miss:
        return VtkPolyData(UNAVAILABLE, f"missing fields {miss}", str(p), res.sha256)
    return res


# --------------------------------------------------------------------------- raw sets
@dataclass
class RawSet(ReadResult):
    columns: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)


def read_raw_set(path) -> RawSet:
    """setFormat raw (.xy): '#'-header of column names, space-separated rows, blank lines between segments."""
    p, data = _read_bytes(path)
    if p is None:
        return RawSet(UNAVAILABLE, "missing file", str(path))
    sha = hashlib.sha256(data).hexdigest()
    try:
        lines = data.decode().splitlines()
        if not lines or not lines[0].startswith("#"):
            raise ValueError("missing '#' header line")
        cols = shlex.split(lines[0][1:])
        rows, seg_id, segs, blank = [], 0, [], False
        for ln in lines[1:]:
            if not ln.strip():
                blank = True
                continue
            if blank and rows:
                seg_id += 1
            blank = False
            vals = [float(v) for v in ln.split()]
            if len(vals) != len(cols):
                raise ValueError(f"row has {len(vals)} values for {len(cols)} columns")
            rows.append(vals)
            segs.append(seg_id)
        if not rows:
            raise ValueError("no data rows")
        arr = np.array(rows, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite values")
    except (ValueError, UnicodeDecodeError) as exc:
        return RawSet(UNAVAILABLE, f"partial or malformed raw set: {exc}", str(p), sha)
    seg = np.array(segs)
    return RawSet(AVAILABLE, "read", str(p), sha, columns=cols, data={c: arr[:, k] for k, c in enumerate(cols)},
                  segments=[np.flatnonzero(seg == s) for s in range(seg_id + 1)])


# --------------------------------------------------------------------------- surfaceFieldValue .dat
@dataclass
class DatHistory(ReadResult):
    header: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    time_s: np.ndarray | None = None
    values: dict = field(default_factory=dict)
    files: list = field(default_factory=list)


def _parse_dat_value(s):
    s = s.strip()
    if s.startswith("("):
        v = [float(x) for x in s.strip("()").split()]
        if len(v) != 3:
            raise ValueError(f"vector entry {s!r}")
        return v
    return float(s)


def _read_one_dat(path):
    p, data = _read_bytes(path)
    if p is None:
        raise FileNotFoundError(str(path))
    header, cols, rows = {}, None, []
    text = data.decode()
    lines = text.splitlines()
    partial = bool(lines) and not text.endswith("\n")
    if partial:
        lines = lines[:-1]
    header["_dropped_partial_last_row"] = partial
    for ln in lines:
        if not ln.strip():
            continue
        if ln.startswith("#"):
            body = ln[1:].strip()
            if "\t" in ln:
                cols = [c.strip().lstrip("#").strip() for c in ln.split("\t")]
            elif ":" in body:
                k, v = body.split(":", 1)
                header[k.strip()] = v.strip()
            continue
        if cols is None:
            raise ValueError("data row before the column header")
        parts = [c for c in ln.split("\t") if c.strip()]
        if len(parts) != len(cols):
            raise ValueError(f"row has {len(parts)} entries for {len(cols)} columns")
        rows.append([_parse_dat_value(c) for c in parts])
    if cols is None or not rows:
        raise ValueError("no column header or no rows")
    return p, hashlib.sha256(data).hexdigest(), header, cols, rows


def read_dat_history(paths) -> DatHistory:
    """surfaceFieldValue .dat (one file or restart files in time order). Rows at or after the first time of a
    later file are replaced by that file's rows."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not paths:
        return DatHistory(UNAVAILABLE, "no files")
    try:
        parts = [_read_one_dat(pth) for pth in paths]
    except FileNotFoundError as exc:
        return DatHistory(UNAVAILABLE, f"missing file {exc}", str(paths[0]))
    except (ValueError, UnicodeDecodeError) as exc:
        return DatHistory(UNAVAILABLE, f"partial or malformed .dat: {exc}", str(paths[0]))
    cols = parts[0][3]
    if any(pt[3] != cols for pt in parts):
        return DatHistory(UNAVAILABLE, "column headers differ between files", str(parts[0][0]))
    rows = []
    for k, pt in enumerate(parts):
        r = pt[4]
        if k + 1 < len(parts):
            t_next = parts[k + 1][4][0][0]
            r = [row for row in r if row[0] < t_next]
        rows.extend(r)
    t = np.array([row[0] for row in rows], dtype=float)
    vals = {}
    for j, c in enumerate(cols[1:], start=1):
        vals[c] = np.array([row[j] for row in rows], dtype=float)
    ok = np.all(np.isfinite(t)) and all(np.all(np.isfinite(v)) for v in vals.values()) and np.all(np.diff(t) > 0)
    if not ok:
        return DatHistory(UNAVAILABLE, "non-finite values or non-increasing time", str(parts[0][0]))
    return DatHistory(AVAILABLE, "read", str(parts[0][0]), parts[0][1], header=parts[0][2], columns=cols,
                      time_s=t, values=vals, files=[{"path": str(pt[0]), "sha256": pt[1], "dropped_partial_last_row":
                      pt[2].get("_dropped_partial_last_row")} for pt in parts])


# --------------------------------------------------------------------------- OpenFOAM ASCII dictionaries
_TOKEN = re.compile(r'"[^"]*"|[(){}\[\];]|[^\s(){}\[\];"]+')


def _tokenize(text: str):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return _TOKEN.findall(text)


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def next(self):
        if self.i >= len(self.t):
            raise EOFError("unexpected end of file")
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expect(self, tok):
        got = self.next()
        if got != tok:
            raise ValueError(f"expected {tok!r}, got {got!r}")

    def dictionary(self, closing="}"):
        out = {}
        while True:
            tok = self.peek()
            if tok is None:
                if closing is None:
                    return out
                raise EOFError("unterminated dictionary")
            if tok == closing:
                self.next()
                return out
            key = self.next()
            if self.peek() == "{":
                self.next()
                out[key] = self.dictionary("}")
            else:
                vals = []
                depth = 0
                while True:
                    tk = self.next()
                    if tk in ("(", "{", "["):
                        depth += 1
                    elif tk in (")", "}", "]"):
                        depth -= 1
                    if tk == ";" and depth == 0:
                        break
                    vals.append(tk)
                out[key] = vals

    def skip_entry(self):
        if self.peek() == "{":
            self.next()
            self.dictionary("}")
            return
        depth = 0
        while True:
            tk = self.next()
            if tk in ("(", "{", "["):
                depth += 1
            elif tk in (")", "}", "]"):
                depth -= 1
            elif tk == ";" and depth == 0:
                return

    def number_list(self, ncmp):
        """After the size token: '(' items ')' or '{' item '}' (UListIO.C:94-160)."""
        n = int(self.next())
        opener = self.next()
        if opener == "{":
            item = self._item(ncmp)
            self.expect("}")
            return np.tile(item, (n, 1)) if ncmp > 1 else np.full(n, item[0])
        if opener != "(":
            raise ValueError(f"expected '(' after list size, got {opener!r}")
        if ncmp == 1:
            vals = np.array(self.t[self.i:self.i + n], dtype=float)
            self.i += n
        else:
            block = self.t[self.i:self.i + n * (ncmp + 2)]
            if len(block) != n * (ncmp + 2):
                raise EOFError("truncated list")
            arr = np.array(block, dtype=object).reshape(n, ncmp + 2)
            if not (np.all(arr[:, 0] == "(") and np.all(arr[:, -1] == ")")):
                raise ValueError("malformed vector list")
            vals = arr[:, 1:-1].astype(float)
            self.i += n * (ncmp + 2)
        self.expect(")")
        return vals

    def _item(self, ncmp):
        if ncmp == 1:
            return np.array([float(self.next())])
        self.expect("(")
        v = np.array([float(self.next()) for _ in range(ncmp)])
        self.expect(")")
        return v

    def label_lists(self):
        """faceList: n ( k(a b ..) ... )."""
        n = int(self.next())
        self.expect("(")
        out = []
        for _ in range(n):
            k = int(self.next())
            self.expect("(")
            out.append(np.array(self.t[self.i:self.i + k], dtype=np.int64))
            self.i += k
            self.expect(")")
        self.expect(")")
        return out


def _foam_file(path):
    p, data = _read_bytes(path)
    if p is None:
        raise FileNotFoundError(str(path))
    text = data.decode()
    tokens = _tokenize(text)
    ps = _Parser(tokens)
    if ps.next() != "FoamFile":
        raise ValueError("missing FoamFile header")
    ps.expect("{")
    head = ps.dictionary("}")
    fmt = " ".join(head.get("format", ["ascii"]))
    if fmt != "ascii":
        raise ValueError(f"format {fmt} (only ascii is read)")
    return p, hashlib.sha256(data).hexdigest(), head, ps


def _field_value(ps, ncmp):
    kind = ps.next()
    if kind == "uniform":
        return "uniform", ps._item(ncmp)
    if kind != "nonuniform":
        raise ValueError(f"expected uniform/nonuniform, got {kind!r}")
    if ps.peek() is not None and ps.peek().startswith("List<"):
        ps.next()
    return "nonuniform", ps.number_list(ncmp)


@dataclass
class VolField(ReadResult):
    name: str = ""
    field_class: str = ""
    dimensions: list = field(default_factory=list)
    internal: np.ndarray | None = None
    internal_uniform: bool = False
    boundary: dict = field(default_factory=dict)


_NCMP = {"volScalarField": 1, "volVectorField": 3}


def read_vol_field(path, n_cells=None) -> VolField:
    """ASCII volScalarField/volVectorField: dimensions, internalField (uniform or nonuniform), boundaryField."""
    try:
        p, sha, head, ps = _foam_file(path)
    except FileNotFoundError:
        return VolField(UNAVAILABLE, "missing file", str(path))
    except (ValueError, EOFError, UnicodeDecodeError) as exc:
        return VolField(UNAVAILABLE, f"unreadable header: {exc}", str(path))
    cls = " ".join(head.get("class", []))
    out = VolField(AVAILABLE, "read", str(p), sha, name=" ".join(head.get("object", [])), field_class=cls)
    if cls not in _NCMP:
        return VolField(UNAVAILABLE, f"class {cls!r} not supported", str(p), sha)
    ncmp = _NCMP[cls]
    try:
        while ps.peek() is not None:
            key = ps.next()
            if key == "dimensions":
                vals = []
                while (tk := ps.next()) != ";":
                    vals.append(tk)
                out.dimensions = vals
            elif key == "internalField":
                kind, val = _field_value(ps, ncmp)
                ps.expect(";")
                out.internal_uniform = kind == "uniform"
                if kind == "uniform":
                    if n_cells is None:
                        out.internal = val.reshape(1, -1) if ncmp > 1 else val
                    else:
                        out.internal = np.tile(val, (n_cells, 1)) if ncmp > 1 else np.full(n_cells, val[0])
                else:
                    out.internal = val
            elif key == "boundaryField":
                ps.expect("{")
                out.boundary = ps.dictionary("}")
            else:
                ps.skip_entry()
    except (EOFError, ValueError, IndexError) as exc:
        return VolField(UNAVAILABLE, f"partial or malformed field: {exc}", str(p), sha)
    if out.internal is None:
        return VolField(UNAVAILABLE, "no internalField", str(p), sha)
    if not np.all(np.isfinite(out.internal)):
        return VolField(UNAVAILABLE, "non-finite internalField", str(p), sha)
    if n_cells is not None and not out.internal_uniform and len(out.internal) != n_cells:
        return VolField(UNAVAILABLE, f"internalField size {len(out.internal)} != {n_cells}", str(p), sha)
    return out


# --------------------------------------------------------------------------- polyMesh
@dataclass
class PolyMesh(ReadResult):
    points_m: np.ndarray | None = None
    faces: list = field(default_factory=list)
    owner: np.ndarray | None = None
    neighbour: np.ndarray | None = None
    boundary: list = field(default_factory=list)
    n_cells: int = 0
    files: dict = field(default_factory=dict)

    def patch(self, name):
        for b in self.boundary:
            if b["name"] == name:
                return b
        raise KeyError(name)

    def patch_face_indices(self, name):
        b = self.patch(name)
        return np.arange(b["startFace"], b["startFace"] + b["nFaces"])

    def internal_edges(self):
        n_int = len(self.neighbour)
        return np.stack([self.owner[:n_int], self.neighbour], axis=1)


def read_poly_mesh(mesh_dir) -> PolyMesh:
    """ASCII constant/polyMesh: points, faces (faceList), owner, neighbour, boundary."""
    d = Path(mesh_dir)
    files = {}
    try:
        p, sha, _, ps = _foam_file(d / "points")
        files["points"] = sha
        pts = ps.number_list(3)
        p, sha, _, ps = _foam_file(d / "faces")
        files["faces"] = sha
        faces = ps.label_lists()
        p, sha, head, ps = _foam_file(d / "owner")
        files["owner"] = sha
        owner = ps.number_list(1).astype(np.int64)
        note = " ".join(head.get("note", []))
        p, sha, _, ps = _foam_file(d / "neighbour")
        files["neighbour"] = sha
        neighbour = ps.number_list(1).astype(np.int64)
        p, sha, _, ps = _foam_file(d / "boundary")
        files["boundary"] = sha
        nb = int(ps.next())
        ps.expect("(")
        boundary = []
        for _ in range(nb):
            name = ps.next()
            ps.expect("{")
            dd = ps.dictionary("}")
            boundary.append({"name": name, "type": " ".join(dd.get("type", [])),
                             "nFaces": int(dd["nFaces"][0]), "startFace": int(dd["startFace"][0]),
                             "inGroups": " ".join(dd.get("inGroups", []))})
        ps.expect(")")
    except FileNotFoundError as exc:
        return PolyMesh(UNAVAILABLE, f"missing file {exc}", str(d))
    except (ValueError, EOFError, KeyError, IndexError, UnicodeDecodeError) as exc:
        return PolyMesh(UNAVAILABLE, f"partial or malformed polyMesh: {exc}", str(d))
    m = re.search(r"nCells:\s*(\d+)", note.replace('"', ""))
    n_cells = int(m.group(1)) if m else int(max(owner.max(), neighbour.max() if len(neighbour) else -1) + 1)
    if len(owner) != len(faces) or len(neighbour) > len(faces):
        return PolyMesh(UNAVAILABLE, "owner/neighbour/faces sizes inconsistent", str(d))
    if any(np.any(f < 0) or np.any(f >= len(pts)) for f in faces):
        return PolyMesh(UNAVAILABLE, "face point index out of range", str(d))
    nbf = sum(b["nFaces"] for b in boundary)
    if len(neighbour) + nbf != len(faces):
        return PolyMesh(UNAVAILABLE, "boundary nFaces do not close the face list", str(d))
    return PolyMesh(AVAILABLE, "read", str(d), files.get("points"), points_m=pts, faces=faces, owner=owner,
                    neighbour=neighbour, boundary=boundary, n_cells=n_cells, files=files)


def read_wall_face_table(path) -> dict:
    """B1 raosim_wall_faces.npz (interfaces.wall_faces_npz)."""
    p = Path(path)
    if not p.exists():
        return {"status": UNAVAILABLE, "reason": "missing file", "path": str(p)}
    with np.load(p) as z:
        need = ("x_a_m", "r_a_m", "x_b_m", "r_b_m", "Sf_m2", "centre_m")
        miss = [k for k in need if k not in z.files]
        if miss:
            return {"status": UNAVAILABLE, "reason": f"missing arrays {miss}", "path": str(p)}
        out = {k: np.asarray(z[k], dtype=float) for k in need}
    out.update(status=AVAILABLE, reason="read", path=str(p), sha256=sha256_file(p))
    return out


# --------------------------------------------------------------------------- geometry
def polygon_area_vectors(points, faces):
    """Vector area 0.5 sum (p_i - c) x (p_{i+1} - c) about the vertex mean c (exact for planar polygons)."""
    P = np.asarray(points, dtype=float)
    out = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        Q = P[np.asarray(f)]
        c = Q.mean(axis=0)
        A = Q - c
        out[k] = 0.5 * np.sum(np.cross(A, np.roll(A, -1, axis=0)), axis=0)
    return out


def polygon_centres(points, faces):
    """Area-weighted centroid from the triangle fan about the vertex mean."""
    P = np.asarray(points, dtype=float)
    out = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        Q = P[np.asarray(f)]
        c = Q.mean(axis=0)
        A, B = Q, np.roll(Q, -1, axis=0)
        tri = 0.5 * np.linalg.norm(np.cross(A - c, B - c), axis=1)
        out[k] = c if tri.sum() == 0 else ((A + B + c) / 3.0 * tri[:, None]).sum(axis=0) / tri.sum()
    return out


def orient_outward(kind, centres, Sf):
    """Geometric outward-from-fluid rule: wall n_r > 0, inlet n_x < 0, outlet n_x > 0, wedge sign(n_z) =
    sign(z_centre). Returns (Sf, n_flipped)."""
    Sf = np.array(Sf, dtype=float, copy=True)
    C = np.asarray(centres, dtype=float)
    if kind == "wall":
        er = C[:, 1:3] / np.linalg.norm(C[:, 1:3], axis=1)[:, None]
        test = np.einsum("ij,ij->i", Sf[:, 1:3], er)
    elif kind == "inlet":
        test = -Sf[:, 0]
    elif kind == "outlet":
        test = Sf[:, 0]
    elif kind == "wedge":
        test = Sf[:, 2] * np.sign(C[:, 2])
    else:
        raise ValueError(f"no orientation rule for {kind!r}")
    if np.any(test == 0.0):
        raise ValueError(f"{kind}: face normal tangent to the orientation test")
    flip = test < 0
    Sf[flip] *= -1.0
    return Sf, int(flip.sum())


def wedge_sector_faces(x, r, half_angle_rad, n_radial_in=1, n_radial_out=1):
    """Synthetic wedge surface on a wall polyline (x, r): points and polygons for inlet, outlet, wall and both
    wedge planes, vertices (x, r cos h, -/+ r sin h) as in the E13 writer. Inlet/outlet are split into
    n_radial strips (axis triangle plus quads)."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    h = float(half_angle_rad)
    ch, sh = math.cos(h), math.sin(h)

    def wall_pt(xx, rr, s):
        return (xx, rr * ch, s * rr * sh)

    pts, idx = [], {}

    def P(key, xyz):
        if key not in idx:
            idx[key] = len(pts)
            pts.append(xyz)
        return idx[key]

    out = {k: [] for k in ("inlet", "outlet", "wall", "wedge_minus", "wedge_plus")}
    for k in range(len(x) - 1):
        out["wall"].append([P(("w", k, -1), wall_pt(x[k], r[k], -1)), P(("w", k, 1), wall_pt(x[k], r[k], 1)),
                            P(("w", k + 1, 1), wall_pt(x[k + 1], r[k + 1], 1)),
                            P(("w", k + 1, -1), wall_pt(x[k + 1], r[k + 1], -1))])
        for s, nm in ((-1, "wedge_minus"), (1, "wedge_plus")):
            out[nm].append([P(("a", k), (x[k], 0.0, 0.0)), P(("w", k, s), wall_pt(x[k], r[k], s)),
                            P(("w", k + 1, s), wall_pt(x[k + 1], r[k + 1], s)), P(("a", k + 1), (x[k + 1], 0.0, 0.0))])
    for nm, k, nrad in (("inlet", 0, n_radial_in), ("outlet", len(x) - 1, n_radial_out)):
        rs = np.linspace(0.0, r[k], nrad + 1)
        for j in range(nrad):
            if j == 0:
                out[nm].append([P(("a", k), (x[k], 0.0, 0.0)), P((nm, j + 1, -1), wall_pt(x[k], rs[1], -1)),
                                P((nm, j + 1, 1), wall_pt(x[k], rs[1], 1))])
            else:
                out[nm].append([P((nm, j, -1), wall_pt(x[k], rs[j], -1)), P((nm, j + 1, -1), wall_pt(x[k], rs[j + 1], -1)),
                                P((nm, j + 1, 1), wall_pt(x[k], rs[j + 1], 1)), P((nm, j, 1), wall_pt(x[k], rs[j], 1))])
    out["points"] = np.array(pts, dtype=float)
    return out


def face_data_from_vtk(vtk: VtkPolyData, patch, identity: SurfaceIdentity, names=None) -> FaceData:
    """Typed face data from a patch VTK surface (CELL_DATA); area vectors rebuilt and oriented outward."""
    if not vtk.ok:
        raise ValueError(f"VTK surface not available: {vtk.reason}")
    nm = dict(p="p", T="T", rho="rho", U="U")
    nm.update(names or {})
    C = polygon_centres(vtk.points_m, vtk.faces)
    Sf = polygon_area_vectors(vtk.points_m, vtk.faces)
    kind = "wall" if patch.startswith("wall") else ("inlet" if patch.startswith("inlet") else
                                                     ("outlet" if patch.startswith("outlet") else None))
    Sf, flips = orient_outward(kind, C, Sf)
    cd = vtk.cell_data
    if nm["p"] not in cd:
        raise ValueError(f"cell data lacks {nm['p']!r} (have {sorted(cd)})")
    return FaceData(patch, identity, C, Sf, cd[nm["p"]], T_k=cd.get(nm["T"]), rho_kg_m3=cd.get(nm["rho"]),
                    U_m_s=cd.get(nm["U"]), orientation=f"geometric rule ({kind}); {flips} of {len(Sf)} flipped")


def vtk_tolerances(vtk: VtkPolyData, c=4.0):
    """Reader-consistency tolerances from the file's value resolution (ASCII 6 significant digits, binary float32):
    centre offset <= 2 res L and |dS_f|/max|S_f| <= c res L P_max/max|S_f| (L = max |coordinate|, P_max = largest
    face perimeter). Data-resolution bounds for order/orientation checks, not pre-registered gates."""
    res = vtk.value_rel_resolution
    P = vtk.points_m
    L = float(np.max(np.abs(P)))
    a = np.linalg.norm(polygon_area_vectors(P, vtk.faces), axis=1)
    per = max(float(np.sum(np.linalg.norm(P[f] - P[np.roll(f, -1)], axis=1))) for f in vtk.faces)
    return {"centre_tol_m": 2.0 * res * L, "area_rel_tol": c * res * L * per / float(a.max()),
            "value_rel_resolution": res, "coordinate_scale_m": L}


def compare_face_table(faces_: FaceData, Sf_m2, centre_m, *, area_rel_tol, centre_tol_m):
    """Face-by-face order, orientation and area agreement of a written patch surface with an expected table
    (B1 wall-face table, or the expected inlet face order)."""
    T, Cx = np.asarray(Sf_m2, float), np.asarray(centre_m, float)
    out = {"n_written": faces_.n, "n_table": len(T), "area_rel_tol": area_rel_tol, "centre_tol_m": centre_tol_m}
    if faces_.n != len(T):
        out.update(status="FAIL", reason="face counts differ")
        return out
    scale = float(np.max(np.linalg.norm(T, axis=1)))
    d = np.linalg.norm(faces_.Sf_m2 - T, axis=1) / scale
    dc = np.linalg.norm(faces_.centre_m - Cx, axis=1)
    order_ok = bool(np.all(dc <= centre_tol_m))
    same_sign = bool(np.all(np.einsum("ij,ij->i", faces_.Sf_m2, T) > 0))
    out.update(max_dSf_over_max_Sf=float(d.max()), max_centre_offset_m=float(dc.max()), order_matches=order_ok,
               orientation_matches=same_sign, sum_Sf_x_written=float(faces_.Sf_m2[:, 0].sum()),
               sum_Sf_x_table=float(T[:, 0].sum()))
    ok = order_ok and same_sign and d.max() <= area_rel_tol
    out.update(status="PASS" if ok else "FAIL",
               reason="order, orientation and areas agree" if ok else "mismatch (see fields)")
    return out


def compare_wall_faces(wall: FaceData, table: dict, *, area_rel_tol, centre_tol_m, half_angle_rad=None):
    """compare_face_table against the B1 raosim_wall_faces table, plus the analytic wedge sum of S_f,x."""
    if table.get("status") != AVAILABLE:
        return {"status": UNAVAILABLE, "reason": table.get("reason")}
    out = compare_face_table(wall, table["Sf_m2"], table["centre_m"], area_rel_tol=area_rel_tol,
                             centre_tol_m=centre_tol_m)
    if half_angle_rad is not None and "r_a_m" in table:
        ra, rb = table["r_a_m"][0], table["r_b_m"][-1]
        out["sum_Sf_x_analytic"] = (ra * ra - rb * rb) * math.sin(2 * half_angle_rad) / 2.0
    return out


def closure_x(*face_sets):
    """Sum of Sf_x over inlet, outlet and wall (wedge planes have zero x-normal), over the largest |Sf_x| sum."""
    tot = sum(float(fs.Sf_m2[:, 0].sum()) for fs in face_sets)
    scale = max(float(np.abs(fs.Sf_m2[:, 0]).sum()) for fs in face_sets)
    return {"sum_Sf_x_m2": tot, "relative": tot / scale}


# --------------------------------------------------------------------------- quadrature
def mass_flow(face: FaceData):
    face.require("rho_kg_m3", "U_m_s")
    return float(np.sum(face.rho_kg_m3 * np.einsum("ij,ij->i", face.U_m_s, face.Sf_m2)))


def momentum_flux_x(face: FaceData):
    face.require("rho_kg_m3", "U_m_s")
    un = np.einsum("ij,ij->i", face.U_m_s, face.Sf_m2)
    return float(np.sum(face.rho_kg_m3 * face.U_m_s[:, 0] * un + face.p_pa * face.Sf_m2[:, 0]))


def wall_force_x(wall: FaceData, mask=None):
    w = wall.p_pa * wall.Sf_m2[:, 0]
    return float(np.sum(w if mask is None else w[np.asarray(mask)]))


def control_volume_balance(inlet: FaceData, outlet: FaceData, wall: FaceData, *, p0_pa, A_star_wedge_m2,
                           divergent_mask=None):
    """Signed steady x-momentum balance with outward S_f: J_out,o + J_in,o + W_x = 0, W_x = sum_wall p S_f,x
    (fluid-on-wall force, pRef 0). J_in = -J_in,o; the C_F,vac cross-check is (J_in - W_x)/(p0 A*)."""
    norm = float(p0_pa) * float(A_star_wedge_m2)
    jin_o, jout_o = momentum_flux_x(inlet), momentum_flux_x(outlet)
    wx = wall_force_x(wall)
    out = {"J_in_outward": jin_o, "J_out_outward": jout_o, "W_x": wx, "norm_p0_Astar": norm,
           "J_in_norm": -jin_o / norm, "J_out_norm": jout_o / norm, "W_x_norm": wx / norm,
           "residual_norm": (jout_o + jin_o + wx) / norm,
           "cf_vac_outlet": jout_o / norm, "cf_vac_cross_check": (-jin_o - wx) / norm,
           "rev1_form_J_in_plus_W_x": (-jin_o + wx) / norm}
    if divergent_mask is not None:
        m = np.asarray(divergent_mask, dtype=bool)
        out["W_x_divergent_norm"] = wall_force_x(wall, m) / norm
        out["W_x_convergent_norm"] = wall_force_x(wall, ~m) / norm
    mi, mo = mass_flow(inlet), mass_flow(outlet)
    out.update(mdot_in_raw=mi, mdot_out_raw=mo, mass_imbalance=abs(mi + mo) / abs(mo))
    return out


# --------------------------------------------------------------------------- exit plane
def _mismatch(reason):
    return {"status": UNAVAILABLE_SURFACE_MISMATCH, "reason": reason}


def exit_plane_mbar_cfd(outlet: FaceData, gas: GasModel, *, x_e_m=None):
    """Mass-averaged Mach on the outlet patch, weight rho u_x S_f,x. Requires identity kind exit_plane and patch
    outlet; the face-centre offset from x_E is reported (data resolution), not gated."""
    idn = outlet.identity
    if idn.kind != "exit_plane" or outlet.patch != "outlet" or idn.patch not in (None, "outlet"):
        return _mismatch(f"exit-plane functional needs kind exit_plane on the outlet patch, got kind {idn.kind!r} "
                         f"patch {outlet.patch!r}")
    outlet.require("rho_kg_m3", "U_m_s", "T_k")
    if not np.all(outlet.Sf_m2[:, 0] > 0):
        return _mismatch("outlet faces not oriented with n_x > 0")
    M = gas.mach(outlet.U_m_s, outlet.T_k)
    w = outlet.rho_kg_m3 * outlet.U_m_s[:, 0] * outlet.Sf_m2[:, 0]
    out = {"status": AVAILABLE, "Mbar": float(np.sum(M * w) / np.sum(w)), "weight": "rho u_x S_f,x",
           "mdot_kg_s": float(np.sum(outlet.rho_kg_m3 * np.einsum("ij,ij->i", outlet.U_m_s, outlet.Sf_m2))),
           "n_faces": outlet.n}
    if x_e_m is not None:
        out["max_abs_x_minus_xE_m"] = float(np.max(np.abs(outlet.centre_m[:, 0] - x_e_m)))
    return out


def _isentropic(M, gamma):
    t = 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M * M)
    return t, t ** (gamma / (gamma - 1.0)), t ** (1.0 / (gamma - 1.0))


def exit_plane_functionals_moc(profile: MocProfile, *, x_e_m, gamma, p0_pa=None, T0_k=None, R_J_per_kgK=None):
    """MOC exit-plane profile (r, M, theta) with isentropic states; mass-averaged M with weight rho u_x,
    trapezoid in r on the r-weighted integrands. Every sample must satisfy |x - x_E| <= 1e-9 R_t and the identity
    must be kind exit_plane, else UNAVAILABLE_SURFACE_MISMATCH. With p0, T0 and R, full-revolution mdot and
    x-momentum flux are added."""
    idn = profile.identity
    if idn.kind != "exit_plane":
        return _mismatch(f"exit-plane functional needs kind exit_plane, got {idn.kind!r}")
    tol = EXIT_PLANE_TOL_RT * profile.rt_m
    off = float(np.max(np.abs(profile.x_m - x_e_m)))
    if off > tol or (idn.x_m is not None and abs(idn.x_m - x_e_m) > tol):
        return _mismatch(f"max |x - x_E| = {off:.3g} m > {tol:.3g} m (1e-9 R_t)")
    order = np.argsort(profile.r_m)
    r, M, th = profile.r_m[order], profile.M[order], profile.theta_rad[order]
    if np.any(np.diff(r) <= 0):
        return _mismatch("duplicate radii in the exit profile")
    t, pr, rr = _isentropic(M, gamma)
    ux = M * np.sqrt(t) * np.cos(th)
    w = rr * ux * r
    trap = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(r)))
    out = {"status": AVAILABLE, "Mbar": trap(M * w) / trap(w), "weight": "rho u_x (2 pi r dr)",
           "quadrature": "trapezoid in r", "n": len(r), "r_min_over_rt": float(r[0] / profile.rt_m),
           "r_max_over_rt": float(r[-1] / profile.rt_m)}
    if p0_pa is not None and T0_k is not None and R_J_per_kgK is not None:
        a0 = math.sqrt(gamma * R_J_per_kgK * T0_k)
        rho0 = p0_pa / (R_J_per_kgK * T0_k)
        out["mdot_kg_s"] = 2 * math.pi * rho0 * a0 * trap(w)
        out["J_x_N"] = 2 * math.pi * trap((rho0 * a0 * a0 * rr * ux * ux + p0_pa * pr) * r)
    return out


def cde_mbar_diagnostic(cells: CellData, gas: GasModel, polyline_xr_m, identity: SurfaceIdentity, *,
                        rho_kg_m3=None, n_per_segment=4):
    """Separately named diagnostic: CFD cell data sampled (linear in (x, r)) on the C-D-E polyline, mass-averaged
    M with weight rho V.n (2 pi r ds). Never an exit-plane counterpart."""
    from scipy.interpolate import LinearNDInterpolator
    poly = np.asarray(polyline_xr_m, dtype=float)
    if identity.kind != "cde" or identity.polyline_sha256 != sha256_array(poly):
        return _mismatch("C-D-E diagnostic needs kind cde and the polyline sha256")
    if cells.T_k is None or rho_kg_m3 is None:
        raise ValueError("needs cell T and rho")
    xr = np.c_[cells.centre_m[:, 0], np.linalg.norm(cells.centre_m[:, 1:3], axis=1)]
    ur = np.einsum("ij,ij->i", cells.U_m_s[:, 1:3], cells.centre_m[:, 1:3]) / np.maximum(xr[:, 1], 1e-300)
    vals = np.c_[cells.U_m_s[:, 0], ur, cells.T_k, np.asarray(rho_kg_m3, float)]
    f = LinearNDInterpolator(xr, vals)
    s = (np.arange(n_per_segment) + 0.5) / n_per_segment
    pts, nrm, ds = [], [], []
    for a, b in zip(poly[:-1], poly[1:]):
        t = b - a
        L = float(np.hypot(*t))
        n = np.array([t[1], -t[0]]) / L
        for si in s:
            pts.append(a + si * t)
            nrm.append(n)
            ds.append(L / n_per_segment)
    pts, nrm, ds = np.array(pts), np.array(nrm), np.array(ds)
    v = f(pts)
    if np.any(~np.isfinite(v)):
        return {"status": UNAVAILABLE, "reason": "polyline leaves the cell-centre hull"}
    flux = v[:, 3] * (v[:, 0] * nrm[:, 0] + v[:, 1] * nrm[:, 1]) * pts[:, 1] * ds
    if flux.sum() < 0:
        flux = -flux
    M = np.hypot(v[:, 0], v[:, 1]) / gas.a(v[:, 2])
    return {"status": AVAILABLE, "name": "cde_mass_averaged_mach_diagnostic", "Mbar_cde": float(np.sum(M * flux) /
            np.sum(flux)), "weight": "rho V.n 2 pi r ds", "n_samples": len(pts)}


# --------------------------------------------------------------------------- inlet stagnation state
def realised_inlet_stagnation(inlet: FaceData, gas: GasModel, *, p0_ref_pa=None, T0_ref_k=None):
    inlet.require("T_k", "U_m_s", "rho_kg_m3")
    T0, p0 = gas.stagnation(inlet.T_k, inlet.p_pa, inlet.U_m_s)
    area = np.linalg.norm(inlet.Sf_m2, axis=1)
    mf = np.abs(inlet.rho_kg_m3 * np.einsum("ij,ij->i", inlet.U_m_s, inlet.Sf_m2))
    out = {"T0_area_avg_k": float(np.sum(T0 * area) / area.sum()), "p0_area_avg_pa": float(np.sum(p0 * area) /
           area.sum()), "T0_face_min_max_k": [float(T0.min()), float(T0.max())],
           "p0_face_min_max_pa": [float(p0.min()), float(p0.max())],
           "T_in_gas_range": bool(np.all(gas.in_range(inlet.T_k)) and np.all(gas.in_range(T0)))}
    if mf.sum() > 0:
        out["T0_mass_avg_k"] = float(np.sum(T0 * mf) / mf.sum())
        out["p0_mass_avg_pa"] = float(np.sum(p0 * mf) / mf.sum())
    if p0_ref_pa is not None:
        out["p0_max_rel_dev"] = float(np.max(np.abs(p0 / p0_ref_pa - 1.0)))
    if T0_ref_k is not None:
        out["T0_max_rel_dev"] = float(np.max(np.abs(T0 / T0_ref_k - 1.0)))
    return out


# --------------------------------------------------------------------------- shock sensor
def adjacency_structured(shape):
    """Edges of an i-major structured grid of cells (index = i * ny + j for shape (nx, ny))."""
    nx, ny = shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    e = [np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1), np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)]
    return np.vstack(e)


def adjacency_from_owner_neighbour(owner, neighbour):
    n_int = len(neighbour)
    return np.stack([np.asarray(owner)[:n_int], np.asarray(neighbour)], axis=1)


def adjacency_from_centres(centres, *, max_edge_m):
    """Fallback: Delaunay edges of (x, r) cell centres no longer than max_edge_m (mesh adjacency is preferred)."""
    from scipy.spatial import Delaunay
    C = np.asarray(centres, float)
    xr = np.c_[C[:, 0], np.linalg.norm(C[:, 1:3], axis=1)]
    tri = Delaunay(xr).simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    keep = np.linalg.norm(xr[e[:, 0]] - xr[e[:, 1]], axis=1) <= max_edge_m
    return e[keep]


def connected_components(n, edges, mask):
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    m = np.asarray(mask, bool)
    for a, b in np.asarray(edges, dtype=np.int64):
        if m[a] and m[b]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(i) if m[i] else -1 for i in range(n)])
    labels = -np.ones(n, dtype=int)
    for k, r in enumerate(np.unique(roots[roots >= 0])):
        labels[roots == r] = k
    return labels


def normal_mach(cells: CellData, gas: GasModel | None = None):
    """Signed M_n = (U/a) . grad p/|grad p| (nan where grad p = 0); a from the gas model and T, else |U|/Ma."""
    U, g = cells.U_m_s, cells.gradp_pa_per_m
    if gas is not None and cells.T_k is not None:
        a = gas.a(cells.T_k)
        a_src = "gas model a(T)"
    elif cells.Ma is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.linalg.norm(U, axis=1) / cells.Ma
        a_src = "|U|/Ma"
    else:
        raise ValueError("need T with a gas model, or Ma")
    gm = np.linalg.norm(g, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mn = np.einsum("ij,ij->i", U, g) / (a * gm)
    mn[gm == 0] = np.nan
    return mn, gm, a_src


def shock_regions(cells: CellData, *, p0_pa, rt_m, tau, edges, gas=None, criterion="signed"):
    """Region = (M_n >= 1, signed) and |grad p| R_t/p0 >= tau; cells below tau are refused. criterion 'abs'
    (|M_n| >= 1) exists only as the CFD-02 contrast and is never the sensor."""
    if criterion not in ("signed", "abs"):
        raise ValueError("criterion must be 'signed' or 'abs'")
    mn, gm, a_src = normal_mach(cells, gas)
    gn = gm * rt_m / p0_pa
    refused = ~(gn >= tau) | ~np.isfinite(mn)
    with np.errstate(invalid="ignore"):
        hit = (mn >= 1.0) if criterion == "signed" else (np.abs(mn) >= 1.0)
    flag = ~refused & hit
    lab = connected_components(cells.n, edges, flag)
    C = cells.centre_m
    xr = np.c_[C[:, 0], np.linalg.norm(C[:, 1:3], axis=1)]
    vol = cells.volume_m3 if cells.volume_m3 is not None else np.ones(cells.n)
    regions = []
    for k in range(lab.max() + 1):
        i = np.flatnonzero(lab == k)
        w = gm[i] * vol[i]
        regions.append({"n_cells": int(i.size),
                        "centroid_xr_m": (np.sum(xr[i] * w[:, None], 0) / w.sum()).tolist(),
                        "centroid_geometric_xr_m": (np.sum(xr[i] * vol[i, None], 0) / vol[i].sum()).tolist(),
                        "extent_x_m": [float(xr[i, 0].min()), float(xr[i, 0].max())],
                        "extent_r_m": [float(xr[i, 1].min()), float(xr[i, 1].max())],
                        "max_Mn": float(np.nanmax(mn[i])), "cells": i})
    regions.sort(key=lambda r: -r["n_cells"])
    ev = ~refused
    return {"tau": tau, "criterion": criterion if criterion == "signed" else "abs (contrast only)",
            "a_source": a_src, "n_cells": cells.n, "n_refused": int(refused.sum()),
            "status": "REFUSED_NO_GRADIENT" if not ev.any() else "EVALUATED",
            "Mn_min": float(np.nanmin(mn[ev])) if ev.any() else None,
            "Mn_max": float(np.nanmax(mn[ev])) if ev.any() else None,
            "n_regions": len(regions), "regions": regions,
            "centroid": "|grad p| (x cell volume) weighted; geometric centroid also reported"}


def shock_sensor_family(cells: CellData, *, p0_pa, rt_m, edges, gas=None, taus=None, criterion="signed",
                        policy=None):
    if taus is None:
        policy = policy if policy is not None else _uncertainty_module().PREREGISTERED_POLICY_REV2
        taus = list(policy["shock_sensor"]["tau_family"])
    runs = [shock_regions(cells, p0_pa=p0_pa, rt_m=rt_m, tau=t, edges=edges, gas=gas, criterion=criterion)
            for t in taus]
    cents = [np.array(r["regions"][0]["centroid_xr_m"]) for r in runs if r["regions"]]
    spread = max((float(np.linalg.norm(a - b)) for a in cents for b in cents), default=None)
    mn, gm, _ = normal_mach(cells, gas)
    gn = gm * rt_m / p0_pa
    with np.errstate(invalid="ignore"):
        pos = gn[(gn > 0) & np.isfinite(mn) & (mn >= 1.0)]
    hist = None
    if pos.size:
        grid = np.geomspace(max(pos.min(), 1e-12), pos.max(), 25)
        cnt = np.array([(pos >= g).sum() for g in grid], dtype=float)
        hist = {"tau": grid.tolist(), "count": cnt.tolist(),
                "dcount_dln_tau": np.gradient(cnt, np.log(grid)).tolist() if grid.size > 1 else [],
                "role": "diagnostic only (Lovely 1999 PDF p.6 count-curve derivative)"}
    return {"taus": list(taus), "runs": runs, "dominant_centroid_spread_m": spread, "gradient_histogram": hist}


def read_cell_data(time_dir, *, names=None) -> CellData | ReadResult:
    """Cell data for the shock sensor from one time directory (C from writeCellCentres, U, p, gradp, T, Ma)."""
    nm = dict(C="C", U="U", p="p", gradp="gradp", T="T", Ma="Ma")
    nm.update(names or {})
    d = Path(time_dir)
    C = read_vol_field(d / nm["C"])
    if not C.ok:
        return ReadResult(UNAVAILABLE, f"cell centres: {C.reason}", str(d / nm["C"]))
    n = len(C.internal)
    req = {k: read_vol_field(d / nm[k], n_cells=n) for k in ("U", "p", "gradp")}
    bad = [f"{k}: {v.reason}" for k, v in req.items() if not v.ok]
    if bad:
        return ReadResult(UNAVAILABLE, "; ".join(bad), str(d))
    opt = {k: read_vol_field(d / nm[k], n_cells=n) for k in ("T", "Ma")}
    opt = {k: (v if v.ok else None) for k, v in opt.items()}
    if opt["T"] is None and opt["Ma"] is None:
        return ReadResult(UNAVAILABLE, "neither T nor Ma available for the sound speed", str(d))
    try:
        return cell_data_from_fields(C, req["U"], req["p"], req["gradp"], T=opt["T"], Ma=opt["Ma"])
    except ValueError as exc:
        return ReadResult(UNAVAILABLE, f"cell data invalid: {exc}", str(d))


def cell_data_from_fields(C: VolField, U: VolField, p: VolField, gradp: VolField, T: VolField | None = None,
                          Ma: VolField | None = None) -> CellData:
    for f in (C, U, p, gradp) + tuple(x for x in (T, Ma) if x is not None):
        if not f.ok:
            raise ValueError(f"{f.path}: {f.reason}")
    n = len(C.internal)

    def full(f, ncmp):
        v = np.asarray(f.internal, dtype=float)
        if f.internal_uniform and len(v) != n:
            v = np.tile(v.reshape(1, -1), (n, 1)) if ncmp > 1 else np.full(n, float(np.ravel(v)[0]))
        return v

    return CellData(full(C, 3), full(U, 3), full(p, 1), full(gradp, 3),
                    T_k=full(T, 1) if T is not None else None, Ma=full(Ma, 1) if Ma is not None else None)


# --------------------------------------------------------------------------- writer template v2 monitors
# Field files the v2 monitors write into time directories (uniform ex, multiply pEx, components Ux/Uy/Uz,
# magSqr(Uz)); they are bookkeeping, never inputs of an extraction.
MONITOR_IGNORED_FIELDS = ("ex", "pEx", "Ux", "Uy", "Uz", "magSqr(Uz)")
NON_DIAGNOSTIC = {"exitPlaneLine": "U_z (cellPoint interpolation removes the wedge-normal point component; not a swirl "
                                   "diagnostic: use swirlMax/swirlMeanSqr/inletU)",
                  "axisLine": "U_z (same reason)"}
ENTROPY_POLICY_THRESHOLD = 0.02  # POLICY (opus_c_fix V2): max one-sided s' at any write
PER_STEP_MONITORS = ("inletMassFlow", "outletMassFlow", "inletJ", "outletJ", "inletP", "outletP", "wallFxProbe")
INTERVAL_MONITORS = ("swirlMax", "swirlMeanSqr", "Tmin", "inletU")


def is_monitor_bookkeeping_field(name) -> bool:
    return str(name) in MONITOR_IGNORED_FIELDS


def read_monitor_histories(case_dir, names=PER_STEP_MONITORS + INTERVAL_MONITORS) -> dict:
    """Every postProcessing/<fo>/<time>/{surfaceFieldValue,volFieldValue}.dat of the v2 monitors (restart
    directories concatenated in time order by read_dat_history)."""
    out = {}
    for n in names:
        files = postprocessing_files(case_dir, n, "surfaceFieldValue.dat") or \
            postprocessing_files(case_dir, n, "volFieldValue.dat")
        out[n] = read_dat_history(files)
    return out


def _col(h: DatHistory, prefix):
    key = next((c for c in h.columns[1:] if c.startswith(prefix)), None)
    if key is None:
        raise ValueError(f"{h.path}: no column {prefix!r} in {h.columns}")
    return np.asarray(h.values[key], dtype=float)


def _on(t_ref, h: DatHistory, prefix, comp=None):
    v = _col(h, prefix)
    if v.ndim == 2:
        v = v[:, 0 if comp is None else comp]
    idx = np.searchsorted(h.time_s, t_ref)
    ok = (idx < len(h.time_s)) & (np.abs(h.time_s[np.minimum(idx, len(h.time_s) - 1)] - t_ref)
                                  <= 1e-12 * np.maximum(1.0, np.abs(t_ref)))
    return np.where(ok, v[np.minimum(idx, len(v) - 1)], np.nan)


def cf_series(hist: dict, *, p0_pa, A_star_wedge_m2) -> dict:
    """Per-step C_F series from the v2 monitors (outward S_f; inlet and outlet planes are x = const, so the
    pressure flux is -P_in and +P_out):
        J_in,o = sum(phi U)_x,inlet - areaIntegrate(p)_inlet;  J_out,o = sum(phi U)_x,outlet + areaIntegrate(p)_outlet
        W_x = areaNormalIntegrate(pEx)_wall = sum_wall p S_f,x
        CF_wall = (-J_in,o - W_x)/(p0 A*)  (the cf_vac_cross_check form of control_volume_balance)
        CF_out = J_out,o/(p0 A*)
    The window means agree by discrete conservation, so their agreement is NOT an independent check of CF_out."""
    need = ("inletJ", "outletJ", "inletP", "outletP", "wallFxProbe", "inletMassFlow", "outletMassFlow")
    bad = [k for k in need if k not in hist or not hist[k].ok]
    if bad:
        return {"status": UNAVAILABLE, "reason": f"missing monitors {bad}"}
    t = np.asarray(hist["wallFxProbe"].time_s, dtype=float)
    norm = float(p0_pa) * float(A_star_wedge_m2)
    jin = _on(t, hist["inletJ"], "sum(U)") - _on(t, hist["inletP"], "areaIntegrate(p)")
    jout = _on(t, hist["outletJ"], "sum(U)") + _on(t, hist["outletP"], "areaIntegrate(p)")
    wx = _on(t, hist["wallFxProbe"], "areaNormalIntegrate(pEx)")
    mi = _on(t, hist["inletMassFlow"], "sum(phi)")
    mo = _on(t, hist["outletMassFlow"], "sum(phi)")
    m = np.isfinite(jin) & np.isfinite(jout) & np.isfinite(wx) & np.isfinite(mi) & np.isfinite(mo)
    t, jin, jout, wx, mi, mo = (a[m] for a in (t, jin, jout, wx, mi, mo))
    return {"status": AVAILABLE, "t_s": t, "cf_wall": (-jin - wx) / norm, "cf_out": jout / norm,
            "W_x_norm": wx / norm, "mdot_in_raw": mi, "mdot_out_raw": mo,
            "mass_imbalance": np.abs(mi + mo) / np.abs(mo), "n_dropped_unaligned": int((~m).sum()),
            "form": "CF_wall = (J_in - W_x)/(p0 A*), CF_out = J_out/(p0 A*); per step"}


def swirl_series(hist: dict) -> dict:
    """swirlMax (maxMag Uz), swirlMeanSqr (volAverage magSqr Uz), Tmin (min T, min p), inletU (areaAverage U)."""
    out = {"status": AVAILABLE}
    for k, col in (("swirlMax", "maxMag(Uz)"), ("swirlMeanSqr", "volAverage(magSqr(Uz))")):
        h = hist.get(k)
        if h is None or not h.ok:
            return {"status": UNAVAILABLE, "reason": f"{k} unavailable"}
        out[k] = dict(t_s=np.asarray(h.time_s), value=_col(h, col))
    h = hist.get("Tmin")
    if h is not None and h.ok:
        out["Tmin"] = dict(t_s=np.asarray(h.time_s), T_min_k=_col(h, "min(T)"), p_min_pa=_col(h, "min(p)"))
    h = hist.get("inletU")
    if h is not None and h.ok:
        U = _col(h, "areaAverage(U)")
        out["inletU"] = dict(t_s=np.asarray(h.time_s), U=U, U_z=U[:, 2] if U.ndim == 2 else None,
                             angle_deg=np.degrees(np.arctan2(U[:, 1], U[:, 0])) if U.ndim == 2 else None)
    return out


def entropy_excess(p_pa, T_k, gas: GasModel, *, p0_pa, T0_k) -> np.ndarray:
    """s' = -(s - s_0)/R per cell on the inlet isentrope: constant gamma ln(p/p0) - g/(g-1) ln(T/T0); NASA-7
    ln(p/p0) - (s0(T) - s0(T0))/R.  s' > 0 is an entropy undershoot below the inflow value (second-law violation
    of an inviscid solution without a shock upstream)."""
    p, T = np.asarray(p_pa, float), np.asarray(T_k, float)
    if gas.model == "constant_gamma":
        g = gas.gamma
        return np.log(p / p0_pa) - g / (g - 1.0) * np.log(T / T0_k)
    return np.log(p / p0_pa) - (gas.s0(T) - gas.s0(np.array(T0_k))) / gas.R_J_per_kgK


def entropy_diagnostic(case_dir, gas: GasModel, *, p0_pa, T0_k, threshold=ENTROPY_POLICY_THRESHOLD) -> dict:
    """One-sided max s' over every written time directory (t > 0) with p and T; threshold labelled POLICY."""
    rows = []
    for d in list_time_dirs(case_dir):
        if float(d.name) <= 0.0:
            continue
        pf, Tf = read_vol_field(d / "p"), read_vol_field(d / "T")
        if not (pf.ok and Tf.ok) or pf.internal_uniform or Tf.internal_uniform:
            continue
        sp = entropy_excess(pf.internal, Tf.internal, gas, p0_pa=p0_pa, T0_k=T0_k)
        rows.append(dict(time=d.name, s_prime_max=float(sp.max()), n_over_threshold=int((sp > threshold).sum()),
                         T_min_k=float(np.min(Tf.internal)), T_max_k=float(np.max(Tf.internal))))
    if not rows:
        return {"status": UNAVAILABLE, "reason": "no written p and T fields after t = 0"}
    worst = max(r["s_prime_max"] for r in rows)
    return {"status": AVAILABLE, "threshold": threshold, "threshold_label": "POLICY", "per_write": rows,
            "s_prime_max": worst, "passed": bool(worst <= threshold)}


# --------------------------------------------------------------------------- synthetic writers (test fixtures)
# These reproduce the cited OpenFOAM-13 layouts so that readers and the B1 CFD0 checker can be tested without
# OpenFOAM. They are fixtures, not evidence about runtime output.
_FOAM_BANNER = "/*--------------------------------*- C++ -*----------------------------------*\\\n" \
               "  synthetic fixture (moc_ext_cfd_extract), OpenFOAM-13 layout\n" \
               "\\*---------------------------------------------------------------------------*/\n"


def _g6(v):
    return format(float(np.float32(v)), ".6g")


def _ascii_block(vals):
    parts = []
    for i, v in enumerate(vals):
        parts.append(v)
        parts.append("\n" if (i > 0 and i % 10 == 0) else " ")
    return "".join(parts) + "\n"


def write_vtk_polydata(path, points, faces, cell_data=None, *, binary=False, title="sampleSurface"):
    """vtkWritePolyData layout (vtkWriteOps.C:184-202, vtkWritePolyDataTemplates.C:100-236)."""
    cell_data = cell_data or {}
    P = np.asarray(points, dtype=float)
    out = bytearray(b"# vtk DataFile Version 2.0\n" + title.encode() + b"\n" +
                    (b"BINARY\n" if binary else b"ASCII\n") + b"DATASET POLYDATA\n")

    def fl(vals):
        v = np.asarray(vals, dtype=float).ravel()
        if binary:
            out.extend(v.astype(">f4").tobytes() + b"\n")
        else:
            out.extend(_ascii_block([_g6(x) for x in v]).encode())

    def it(vals):
        v = np.asarray(vals, dtype=np.int64).ravel()
        if binary:
            out.extend(v.astype(">i4").tobytes() + b"\n")
        else:
            out.extend(_ascii_block([str(int(x)) for x in v]).encode())

    out.extend(f"POINTS {len(P)} float\n".encode())
    fl(P)
    nn = sum(len(f) for f in faces)
    out.extend(f"POLYGONS {len(faces)} {len(faces) + nn}\n".encode())
    it([x for f in faces for x in [len(f), *f]])
    if cell_data:
        out.extend(f"CELL_DATA {len(faces)}\nFIELD attributes {len(cell_data)}\n".encode())
        for name, v in cell_data.items():
            v = np.asarray(v, dtype=float)
            nc = 1 if v.ndim == 1 else v.shape[1]
            out.extend(f"{name} {nc} {len(v)} float\n".encode())
            fl(v)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(bytes(out))
    return Path(path)


def write_raw_set(path, columns, rows, segments=None):
    """rawSetWriter layout: '#' header of names, space-separated rows, blank lines between segments."""
    rows = np.asarray(rows, dtype=float)
    seg = np.zeros(len(rows), dtype=int) if segments is None else np.asarray(segments)
    lines = ["# " + " ".join(f"{c:>22}" for c in columns)]
    for k, row in enumerate(rows):
        if k and seg[k] != seg[k - 1]:
            lines.extend(["", ""])
        lines.append(" ".join(f"{v:22.15g}" for v in row))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_dat_history(path, *, selection, n_faces, area, columns, times, values):
    """surfaceFieldValue .dat layout (surfaceFieldValue.C:403-434, 734-751; writeFile.C:109-144)."""
    w = 15 + 8
    lines = [f"# {'Selection':<{w - 2}}: {selection}", f"# {'Faces':<{w - 2}}: {n_faces}",
             f"# {'Area':<{w - 2}}: {area:.15e}", f"# {'Time':<{w - 2}}" + "".join("\t" + c for c in columns)]
    for t, row in zip(times, values):
        cells = ["(" + " ".join(f"{x:.15e}" for x in v) + ")" if np.ndim(v) == 1 else f"{float(v):.15e}"
                 for v in row]
        lines.append(f"{t:>{w}.15g}" + "".join("\t" + c for c in cells))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def _foam_header(cls, obj, note=None):
    s = _FOAM_BANNER + "FoamFile\n{\n    format      ascii;\n    class       %s;\n" % cls
    if note:
        s += f'    note        "{note}";\n'
    return s + f"    object      {obj};\n}}\n// * * * * //\n\n"


def _fmt_item(v):
    v = np.atleast_1d(np.asarray(v, dtype=float))
    return f"{v[0]:.15g}" if v.size == 1 else "(" + " ".join(f"{x:.15g}" for x in v) + ")"


def _list_text(items, compound=None):
    n = len(items)
    pre = f"{compound} " if compound else ""
    if n < 11:
        return pre + f"{n}(" + " ".join(_fmt_item(v) for v in items) + ")"
    return pre + f"\n{n}\n(\n" + "\n".join(_fmt_item(v) for v in items) + "\n)\n"


def write_foam_field(path, *, name, cls, internal, boundary=None, dimensions="[0 0 0 0 0 0 0]"):
    """Vol field layout (GeometricField.C:2093-2095; Field.C:666-693; UListIO.C:34-53, 94-160)."""
    v = np.asarray(internal, dtype=float)
    cmp_name = "List<scalar>" if cls == "volScalarField" else "List<vector>"
    if v.ndim == 0 or (v.ndim == 1 and cls == "volVectorField"):
        body = "uniform " + _fmt_item(v)
    else:
        body = "nonuniform " + _list_text(list(v), cmp_name)
    bnd = ""
    for pname, entries in (boundary or {}).items():
        bnd += f"    {pname}\n    {{\n" + "".join(f"        {k} {val};\n" for k, val in entries.items()) + "    }\n"
    text = (_foam_header(cls, name) + f"dimensions      {dimensions};\n\ninternalField   {body};\n\n"
            f"boundaryField\n{{\n{bnd}}}\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
    return Path(path)


def write_poly_mesh(mesh_dir, *, points, faces, owner, neighbour, boundary, n_cells):
    """ASCII polyMesh layout (CompactIOList.C:366-386 faceList in ASCII; polyBoundaryMesh.C:1192-1211)."""
    d = Path(mesh_dir)
    d.mkdir(parents=True, exist_ok=True)
    note = f"nPoints:{len(points)}  nCells:{n_cells}  nFaces:{len(faces)}  nInternalFaces:{len(neighbour)}"
    (d / "points").write_text(_foam_header("vectorField", "points") + _list_text(list(points)) + "\n")
    ftxt = f"\n{len(faces)}\n(\n" + "\n".join(f"{len(f)}(" + " ".join(str(int(i)) for i in f) + ")" for f in faces)
    (d / "faces").write_text(_foam_header("faceList", "faces") + ftxt + "\n)\n")
    (d / "owner").write_text(_foam_header("labelList", "owner", note) + _list_text([int(i) for i in owner]) + "\n")
    (d / "neighbour").write_text(_foam_header("labelList", "neighbour", note) +
                                 _list_text([int(i) for i in neighbour]) + "\n")
    b = f"{len(boundary)}\n(\n"
    for p in boundary:
        b += (f"    {p['name']}\n    {{\n        type            {p['type']};\n"
              + (f"        inGroups        List<word> 1({p['type']});\n" if p.get('inGroups') else "")
              + f"        nFaces          {p['nFaces']};\n        startFace       {p['startFace']};\n    }}\n")
    (d / "boundary").write_text(_foam_header("polyBoundaryMesh", "boundary") + b + ")\n")
    return d
