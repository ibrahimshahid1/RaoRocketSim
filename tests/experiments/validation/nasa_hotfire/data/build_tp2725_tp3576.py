"""N3 transcription builder: emits the N3 transcription JSONs from rows typed off the page images.

Every row below was typed from the 150/300/400-dpi page renders (PNG) and
cross-checked against pdftotext -layout. Conversions are computed here.
"""
import hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(parents=True, exist_ok=True)
REVIEWER = "claude-agent-n3 2026-12-05"
STATE = "TRANSCRIBED_AGENT_REVIEWED_NOT_OWNER_REVIEWED"

PSI = 6894.757293168  # Pa
LBF = 4.4482216152605  # N
LBM = 0.45359237  # kg
FT = 0.3048
IN = 0.0254


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def v(value, unit, origin, loc, si=None, si_unit=None, alt=None, alt_unit=None, note=None):
    d = {"value": value, "unit": unit}
    if alt is not None:
        d["printed_alt"] = alt
        d["printed_alt_unit"] = alt_unit
    if si is not None:
        d["si"] = si
        d["si_unit"] = si_unit
    d["origin"] = origin
    d["locator"] = loc
    if note:
        d["note"] = note
    return d


def null(reason, loc=None):
    d = {"value": None, "note": reason}
    if loc:
        d["locator"] = loc
    return d


# ----------------------------------------------------------------- TP-2725
pdf25 = ROOT / "src/lrekit/data/raw/ntrs_19870015990/source.pdf"
L_T1 = "TP-2725 PDF p6 (printed p4) Table I"
L_T2 = "TP-2725 PDF p6 (printed p4) Table II"
L_T3 = "TP-2725 PDF p7 (printed p5) Table III"
L_F3 = "TP-2725 PDF p5 (printed p3) Figure 3 coordinate table"
L_T4 = "TP-2725 PDF p23 (printed p21) Table IV"

# Table II upper: reading eps Pce_kN Pce_psia OF Pfi_kN Pfi_psia Tfi_K Tfi_R Poi_kN Poi_psia Toi_K Toi_R mdot_kgs mdot_lbs
t2u = """
112 1030 2482 360.0 3.84 3061 444.0 285.6 514.1 2809 407.4 279.2 502.5 0.5266 1.161
113 1030 2461 356.9 4.36 2956 428.8 284.2 511.5 2818 408.7 277.0 498.6 0.5334 1.176
114 1030 2488 360.9 5.08 2912 422.4 283.9 511.1 2890 419.2 275.8 496.4 0.5543 1.222
115 1030 2450 355.3 5.49 2843 412.4 283.5 510.3 2870 416.3 275.9 496.6 0.5552 1.224
117 1030 2456 356.2 3.19 3160 458.3 281.1 506.0 2735 396.7 275.1 495.2 0.5094 1.123
120 1030 2449 355.2 4.30 2950 427.8 294.4 529.9 2803 406.6 287.5 517.5 0.5316 1.172
121 1030 2482 360.0 4.11 3013 437.0 295.0 531.0 2832 410.7 288.3 518.9 0.5293 1.167
123 1030 2449 355.2 3.19 3152 457.2 295.6 532.0 2732 396.2 289.4 521.0 0.5039 1.111
124 1030 2492 361.4 2.78 3328 482.7 295.9 532.6 2752 399.1 289.5 521.1 0.5058 1.115
125 1030 2441 354.0 3.74 3028 439.1 296.3 533.3 2763 400.7 289.2 520.6 0.5135 1.132
136 427.5 2383 345.6 3.04 3123 452.9 292.1 525.7 2648 384.1 287.6 517.7 0.4917 1.084
137 427.5 2457 356.8 4.29 2965 430.0 291.2 524.2 2813 408.0 285.0 531.0 0.5330 1.175
"""
# Table II lower: reading Fv_N Fv_lb Pa_kN Pa_psia cstar_ms cstar_fts eta_cstar CF eta_CF Isp eta_Isp
t2l = """
112 2422 544.4 0.2682 0.0389 2424 7953 96.4 1.917 97.3 468.9 92.9
113 2409 541.6 0.2592 0.0376 2366 7762 95.8 1.914 95.3 460.4 90.5
114 2457 552.3 0.2530 0.0367 2305 7562 95.3 1.941 94.0 451.9 88.8
115 2448 550.4 0.2530 0.0367 2261 7418 94.9 1.967 93.7 449.7 88.3
117 2364 531.5 0.2461 0.0357 2473 8115 97.2 1.892 98.4 473.4 94.9
120 2429 546.1 0.2544 0.0369 2382 7815 95.9 1.923 96.0 466.1 91.8
121 2459 552.9 0.2654 0.0385 2403 7885 96.2 1.921 96.6 473.6 93.5
123 2377 534.3 0.2592 0.0376 2477 8128 97.2 1.881 97.7 481.1 96.2
124 2336 536.4 0.2441 0.0354 2502 8208 97.8 1.857 97.8 481.3 97.3
125 2406 541.0 0.2420 0.0351 2433 7984 96.5 1.912 97.4 477.8 94.6
136 2228 500.9 0.3916 0.0568 2487 8158 97.4 1.823 96.0 462.3 93.6
137 2365 531.6 0.3916 0.0568 2384 7822 96.0 1.877 94.8 452.6 90.2
"""
# Table III: reading eps Pce_kN Pce_psia OF mdot_kgs mdot_lbs cstar_ms cstar_fts Fv_N Fv_lb CF etaCF ODE ODK MOC TDKBLM Isp_adj etaIsp_adj
t3 = """
112 1030 2482 360.0 3.84 0.5034 1.1099 2502.37 8209.89 2383.18 535.76 1.8917 96.09 504.8 498.45 494.211 482.714 465.34 92.18
113 1030 2461 356.9 4.36 0.5065 1.11667 2466.65 8092.70 2393.78 538.144 1.916 95.37 507.4 498.44 494.622 481.921 461.68 90.99
114 1030 2488 360.9 5.08 0.5245 1.15628 2408.94 7903.35 2467.18 554.644 1.9527 94.56 509.2 496.89 493.59 479.678 457.13 89.77
115 1030 2450 355.3 5.49 0.5243 1.15595 2373.03 7785.52 2452.14 551.263 1.9708 93.98 509.5 494.77 491.734 476.894 452.57 88.83
120 1030 2449 355.2 4.30 0.5027 1.10834 2473.29 8114.47 2378.05 534.607 1.9125 95.42 507.8 499.02 495.126 482.347 462.57 91.09
121 1030 2482 360.0 4.11 0.5066 1.1169 2487.25 8160.27 2399.67 539.468 1.9044 95.75 507.0 499.21 495.287 483.006 464.65 91.65
137 427.5 2457 356.8 4.29 0.5051 1.11352 2473.41 8114.85 2332.30 524.321 1.8669 94.23 502.0 494.19 480.215 470.87 452.035 90.05
"""
# Figure 3 coordinates (TP-2725): x_cm x_in r_cm r_in
f3_25 = """
0.0000 0.0000 1.2700 0.5000
0.3929 0.1547 1.4371 0.5658
0.4641 0.1827 1.4961 0.5890
0.6068 0.2389 1.6190 0.6374
0.7503 0.2954 1.7404 0.6852
0.8230 0.3240 1.8031 0.7099
1.3246 0.5215 2.2426 0.8829
1.7844 0.7025 2.6515 1.0438
2.3777 0.9361 3.1643 1.2458
3.2062 1.2623 4.2001 1.6536
7.0256 2.7660 6.6703 2.6261
7.8931 3.1075 7.2426 2.8514
9.6269 3.7901 8.3320 3.2803
10.6505 4.1931 8.9433 3.5210
11.6738 4.5960 9.5341 3.7536
12.9022 5.0796 10.2189 4.0232
15.3429 6.0405 11.5108 4.5318
16.5392 6.5115 12.1150 4.7697
19.5651 7.7028 13.5702 5.3426
23.3688 9.2003 15.2710 6.0122
25.4869 10.0342 16.1651 6.3642
29.5410 11.6303 17.7871 7.0028
33.7297 13.2794 19.3558 7.6204
36.2996 14.2912 20.2705 7.9805
38.8696 15.3030 21.1524 8.3277
41.4193 16.3068 21.9977 8.6605
47.2194 18.5903 23.8201 9.3780
51.1703 20.1458 24.9895 9.8384
55.1213 21.7013 26.1064 10.2781
60.4944 23.8167 27.5486 10.8459
71.1091 27.9957 30.1694 11.8777
76.2211 30.0083 31.3365 12.3372
90.6396 35.6849 34.3444 13.5214
105.0371 41.3532 36.9933 14.5643
113.0838 44.5212 38.3365 15.0931
128.5725 50.6191 40.6598 16.0078
"""


def rows(block):
    return [l.split() for l in block.strip().splitlines()]


def contour(block, loc):
    out = []
    for i, (xc, xi, rc, ri) in enumerate(rows(block)):
        xc, xi, rc, ri = map(float, (xc, xi, rc, ri))
        out.append({"i": i, "x_cm": xc, "x_in": xi, "r_cm": rc, "r_in": ri,
                    "x_m": round(xc / 100, 7), "r_m": round(rc / 100, 7),
                    "cm_vs_in_residual_cm": {"x": round(xc - xi * 2.54, 4), "r": round(rc - ri * 2.54, 4)}})
    return {"locator": loc, "origin": "measured_design_geometry",
            "note": "Axial distance from throat and wall radius as printed (cm and in.). 'measured_design_geometry' = as-designed hardware coordinates (Rao inviscid contour + BLIMP-J displacement), not an as-built survey.",
            "points": out}


def tp2725():
    up = {r[0]: r for r in rows(t2u)}
    lo = {r[0]: r for r in rows(t2l)}
    td = {r[0]: r for r in rows(t3)}
    cases = []
    for rd in up:
        u = up[rd]; l = lo[rd]
        eps = float(u[1])
        c = {
            "reading": int(rd),
            "configuration": "full_1030" if eps > 1000 else "truncated_427.5",
            "propellants": "GH2 / GO2 (both gaseous; TP-2725 PDF p5 'Test Hardware')",
            "area_ratio": v(eps, "-", "measured_design_geometry", L_T2,
                            note="Nominal exit area ratio as printed. Figure 3 coordinates give (40.6598/1.2700)^2 = 1025.0 at the exit; Table IV integrates to 1025.0."),
            "chamber_pressure_effective": v(float(u[2]), "kN/m2", "derived_by_author", L_T2, si=float(u[2]) * 1e3, si_unit="Pa",
                                             alt=float(u[3]), alt_unit="psia",
                                             note="Effective chamber pressure P_c,e: estimate of nozzle-throat total pressure; method in TP-2720 (ref. 3), not restated in TP-2725 (PDF p9 text)."),
            "mixture_ratio": v(float(u[4]), "O/F mass", "measured", L_T2),
            "fuel_injection_pressure": v(float(u[5]), "kN/m2", "measured", L_T2, si=float(u[5]) * 1e3, si_unit="Pa", alt=float(u[6]), alt_unit="psia"),
            "fuel_injection_temperature": v(float(u[7]), "K", "measured", L_T2, si=float(u[7]), si_unit="K", alt=float(u[8]), alt_unit="R"),
            "oxidizer_injection_pressure": v(float(u[9]), "kN/m2", "measured", L_T2, si=float(u[9]) * 1e3, si_unit="Pa", alt=float(u[10]), alt_unit="psia"),
            "oxidizer_injection_temperature": v(float(u[11]), "K", "measured", L_T2, si=float(u[11]), si_unit="K", alt=float(u[12]), alt_unit="R"),
            "propellant_mass_flow": v(float(u[13]), "kg/s", "measured", L_T2, si=float(u[13]), si_unit="kg/s", alt=float(u[14]), alt_unit="lb/s"),
            "vacuum_thrust": v(float(l[1]), "N", "measured", L_T2, si=float(l[1]), si_unit="N", alt=float(l[2]), alt_unit="lb",
                               note="Measured thrust corrected to vacuum (correction method in TP-2720 ref. 3)."),
            "ambient_pressure": v(float(l[3]), "kN/m2", "measured", L_T2, si=float(l[3]) * 1e3, si_unit="Pa", alt=float(l[4]), alt_unit="psia"),
            "cstar": v(float(l[5]), "m/s", "derived_by_author", L_T2, si=float(l[5]), si_unit="m/s", alt=float(l[6]), alt_unit="ft/s"),
            "cstar_efficiency": v(float(l[7]), "percent", "derived_by_author", L_T2, note="Relative to ODE (TDK ODE module) c*."),
            "vacuum_thrust_coefficient": v(float(l[8]), "-", "derived_by_author", L_T2),
            "vacuum_thrust_coefficient_efficiency": v(float(l[9]), "percent", "derived_by_author", L_T2, note="Relative to one-dimensional equilibrium (ODE) C_F,V (Figure 7 caption, PDF p9)."),
            "vacuum_isp": v(float(l[10]), "s", "derived_by_author", L_T2, si=float(l[10]) * 9.80665, si_unit="N*s/kg (x g0=9.80665)"),
            "vacuum_isp_efficiency": v(float(l[11]), "percent", "derived_by_author", L_T2, note="Relative to ODE Isp (Figure 5 caption, PDF p8)."),
        }
        if rd in td:
            t = td[rd]
            c["tdk_blm_laminar"] = {
                "origin": "author_computed",
                "code": "TDK Dec-1984 (v2.4) with BLM, laminar boundary layer",
                "locator": L_T3,
                "predicted_mass_flow": v(float(t[5]), "kg/s", "author_computed", L_T3, si=float(t[5]), si_unit="kg/s", alt=float(t[6]), alt_unit="lb/s"),
                "predicted_cstar": v(float(t[7]), "m/s", "author_computed", L_T3, si=float(t[7]), si_unit="m/s", alt=float(t[8]), alt_unit="ft/s"),
                "predicted_vacuum_thrust": v(float(t[9]), "N", "author_computed", L_T3, si=float(t[9]), si_unit="N", alt=float(t[10]), alt_unit="lb"),
                "predicted_vacuum_thrust_coefficient": v(float(t[11]), "-", "author_computed", L_T3),
                "predicted_vacuum_thrust_coefficient_efficiency": v(float(t[12]), "percent", "author_computed", L_T3),
                "isp_ode": v(float(t[13]), "s", "author_computed", L_T3, note="TDK ODE module, 1-D equilibrium."),
                "isp_odk": v(float(t[14]), "s", "author_computed", L_T3, note="TDK ODK module, 1-D kinetics."),
                "isp_moc": v(float(t[15]), "s", "author_computed", L_T3, note="TDK MOC, 2-D inviscid nonequilibrium on actual contour."),
                "isp_tdk_blm_laminar": v(float(t[16]), "s", "author_computed", L_T3),
                "isp_tdk_blm_laminar_adjusted": v(float(t[17]), "s", "author_computed", L_T3, note="TDK/BLM Isp multiplied by measured eta_c* (energy-release adjustment, PDF p7 text)."),
                "isp_efficiency_adjusted": v(float(t[18]), "percent", "author_computed", L_T3),
            }
        else:
            c["tdk_blm_laminar"] = null("TDK could not run to completion for O/F below 3.84 (PDF p7 text); no TDK result for this reading.", L_T3)
        cases.append(c)

    wall = [
        {"area_ratio": 388.01, "pw_over_pce": 0.0002294},
        {"area_ratio": 499.97, "pw_over_pce": 0.0001648},
        {"area_ratio": 635.04, "pw_over_pce": 0.0001213},
        {"area_ratio": 799.98, "pw_over_pce": 0.0000861},
        {"area_ratio": 974.94, "pw_over_pce": 0.0000732},
    ]
    t4_rows = [
        ["427.50 to 499.97", 0.54749, -1.304734, 0.01186, False],
        ["499.97 to 635.04", 0.47666, -1.282441, 0.01905, False],
        ["635.04 to 799.98", 1.7719, -1.485888, 0.01682, False],
        ["799.98 to 974.94", 0.02019, -0.816495, 0.01387, False],
        ["974.94 to 1025.0", 0.02019, -0.816495, 0.00359, True],
    ]

    doc = {
        "schema": "lrekit.validation.nasa_hotfire.transcription/v1",
        "source": {
            "id": "ntrs_19870015990",
            "report": "NASA TP-2725 (AIAA-87-2069)",
            "title": "Comparison of Theoretical and Experimental Thrust Performance of a 1030:1 Area Ratio Rocket Nozzle at a Chamber Pressure of 2413 kN/m2 (350 psia)",
            "authors": ["Tamara A. Smith", "Albert J. Pavli", "Kenneth J. Kacynski"],
            "date": "August 1987",
            "pdf": "src/lrekit/data/raw/ntrs_19870015990/source.pdf",
            "pdf_pages": 24,
            "sha256": sha(pdf25),
            "page_convention": "PDF page numbers are 1-based in the PDF file; printed page = PDF page - 2.",
        },
        "review": {
            "reviewer": REVIEWER,
            "review_state": STATE,
            "method": "Pages rendered with pdftoppm at 150 dpi (and 300/400 dpi crops for every table cell) and read as images; pdftotext -layout used only as a cross-check. Every number below was read from the image. Unit pairs (SI vs US) were cross-checked numerically; inconsistencies are listed under transcription_notes, never silently corrected.",
            "pages_read": [3, 4, 5, 6, 7, 8, 9, 10, 11, 23],
        },
        "related_campaign": {
            "statement": "TP-2725, TP-2726 (Kacynski, Pavli, Smith 1987, heat transfer on the same 1030:1 nozzle; repo id ntrs_19870015991) and TP-2720 (Pavli, Kacynski, Smith 1987, experimental thrust performance; ref. 3) report ONE test campaign: same hardware, same RETF altitude capsule, same readings. They must not be treated as independent groups. TP-3576 (1996) re-tests the same nozzle contour (Figure 6 coordinates match except two rows, see tp3576.json) with a different (water-cooled) chamber, LOX instead of GOX, and 5-7x higher chamber pressure; it is a related-hardware campaign, not independent geometry.",
            "independent_groups_in_this_file": 1,
        },
        "facility_and_hardware": {
            "facility": v("NASA Lewis RETF altitude test capsule; capsule pressure 0.207-0.34 kN/m2 (0.03-0.05 psia)", "text", "measured", "TP-2725 PDF p4 text"),
            "injector": v("36 GO2 shower-head elements; GH2 through porous face plate", "text", "measured_design_geometry", "TP-2725 PDF p5 text"),
            "chamber": v("solid copper, uncooled heat-sink, 15.24 cm (6 in.) long, ID 5.2197 cm (2.055 in.); firings < 3 s", "text", "measured_design_geometry", "TP-2725 PDF p5 text"),
            "nozzle_sections": v("throat section (nickel, ceramic-coated, water jacket to eps~5) to eps 29.9; carbon-steel heat-sink section to eps 427.5; carbon-steel extension to eps 1030; 0.635 cm walls", "text", "measured_design_geometry", "TP-2725 PDF p5 text"),
            "boundary_layer_state": v("laminar over entire nozzle (inferred by the authors from measured vs predicted heat flux, ref. 8 = TP-2726)", "text", "derived_by_author", "TP-2725 PDF p7 text"),
        },
        "geometry": {
            "contour_type": v("Rao optimum (Rao Nozzle Contour Program) + BLIMP-J boundary-layer displacement correction", "text", "measured_design_geometry", "TP-2725 PDF p5 text"),
            "throat_radius": v(1.27, "cm", "measured_design_geometry", L_T1, si=0.0127, si_unit="m", alt=0.5, alt_unit="in.", note="TDK variable RSI"),
            "throat_area_from_radius": v(round(math.pi * 1.27 ** 2, 4), "cm2", "derived_by_us", "pi*RSI^2 from Table I", si=math.pi * 0.0127 ** 2, si_unit="m2"),
            "contraction_ratio": v(4.223, "-", "measured_design_geometry", L_T1, note="TDK ECRAT"),
            "inlet_wall_radius_over_rt": v(2.0, "-", "measured_design_geometry", L_T1, note="TDK RI"),
            "inlet_angle": v(25.0, "deg", "measured_design_geometry", L_T1, note="TDK THETAI"),
            "upstream_throat_radius_over_rt": v(2.0, "-", "measured_design_geometry", L_T1, note="TDK RWTU"),
            "downstream_throat_radius_over_rt": v(0.4, "-", "measured_design_geometry", L_T1, note="TDK RWTD"),
            "attachment_angle": v(39.41, "deg", "measured_design_geometry", L_T1, note="TDK THETA"),
            "exit_angle_full": v(7.94, "deg", "measured_design_geometry", L_T1, note="TDK THE"),
            "exit_angle_truncated": v(15.5, "deg", "measured_design_geometry", L_T1 + " footnote b"),
            "nozzle_length_full": v(128.5725, "cm", "measured_design_geometry", L_F3, si=1.285725, si_unit="m", alt=50.6191, alt_unit="in.", note="Last tabulated axial station (throat to exit)."),
            "exit_radius_full": v(40.6598, "cm", "measured_design_geometry", L_F3, si=0.406598, si_unit="m", alt=16.0078, alt_unit="in."),
            "exit_area_ratio_from_contour": v(round((40.6598 / 1.27) ** 2, 2), "-", "derived_by_us", L_F3 + " ((r_exit/r_t)^2)"),
            "contour": contour(f3_25, L_F3),
        },
        "uncertainty": {
            "thrust_stand": v("13.34 kN (3000 lb) full scale; designed 2-sigma variation < +/-0.1 % of full scale (= +/-13.3 N, about 0.55 % of a 2400 N reading)", "text", "measured", "TP-2725 PDF p4 text"),
            "thrust_calibration_load_cell": v("2-sigma variation < +/-0.05 % of full scale", "text", "measured", "TP-2725 PDF p4 text"),
            "mass_flow": null("Not stated in TP-2725; refers to TP-2720 (ref. 3), which is not in this repo."),
            "chamber_pressure": null("Not stated in TP-2725."),
            "isp_cf_cstar": null("No combined uncertainty for Isp, C_F or c* stated in TP-2725."),
            "pressure_integration": v("Integration of TDK pressures at the tap locations gave dCF 0.0600 vs TDK's direct 0.0610 for eps 427.5-1030; authors conclude integration accurate within 2 %", "text", "derived_by_author", "TP-2725 PDF p23 'Integration Uncertainty'"),
        },
        "cases": cases,
        "wall_static_pressure": {
            "reading": 112,
            "locator": L_T4,
            "table_title_as_printed": "TABLE IV.-SAMPLE CALCULATION [Nozzle contour, 1000:1; area ratio, 1030; mixture ratio, 3.84.]",
            "chamber_pressure_reference": "P_c,e of reading 112 (2482 kN/m2) -- inferred from O/F 3.84 and area ratio 1030 matching reading 112 only.",
            "origin": "measured",
            "note": "Only five tabulated wall-pressure points exist in TP-2725 (Table IV, extension region). Full distributions for readings 115 and 137 exist only as log-log plots (Figures 9 and 10, PDF p9-p10); they were NOT digitized because tabulated wall pressures exist (here and in TP-3576 Table III at the same tap area ratios).",
            "points": [{**p, "unit": "-", "origin": "measured"} for p in wall],
            "author_power_law_segments": {
                "origin": "derived_by_author",
                "form": "p_w/P_c,e = a * eps^b, integrated: dCF_V = int p_w/P_c,e d eps",
                "rows": [{"integration_region": r[0], "a": r[1], "b": r[2], "dCF_V": r[3], "extrapolated": r[4]} for r in t4_rows],
                "total_dCF_V": 0.06519,
            },
        },
        "derived_by_author_extension_gain": {
            "locator": "TP-2725 PDF p10 text tables (repeated in Summary of Results, PDF p11)",
            "experimental": [
                {"mixture_ratio": 3.04, "inviscid_thrust_gain_N": 80.07, "inviscid_thrust_gain_lb": 18.00, "actual_thrust_gain_N": 69.21, "actual_thrust_gain_lb": 15.56, "drag_N": 10.86, "drag_lb": 2.44, "drag_percent_of_total_vacuum_thrust": 0.45, "inviscid_gain_percent_of_total": 3.35, "actual_gain_percent": 2.90, "origin": "derived_by_author"},
                {"mixture_ratio": 4.29, "inviscid_thrust_gain_N": 82.69, "inviscid_thrust_gain_lb": 18.59, "actual_thrust_gain_N": 55.69, "actual_thrust_gain_lb": 12.52, "drag_N": 27.00, "drag_lb": 6.07, "drag_percent_of_total_vacuum_thrust": 1.11, "inviscid_gain_percent_of_total": 3.40, "actual_gain_percent": 2.29, "origin": "derived_by_author"},
            ],
            "tdk_predicted": [
                {"mixture_ratio": 4.29, "inviscid_thrust_gain_N": 62.34, "inviscid_thrust_gain_lb": 14.02, "actual_thrust_gain_N": 45.75, "actual_thrust_gain_lb": 10.29, "drag_N": 16.59, "drag_lb": 3.73, "drag_percent_of_total_vacuum_thrust": 0.71, "origin": "author_computed"},
            ],
            "note": "Inviscid gain = pressure integral of measured wall pressures from eps 427.5 to 1030; actual gain = measured full minus truncated thrust (readings 136/137 vs full-contour readings). How full-contour thrust at O/F 3.04 was obtained (no full-contour reading at 3.04) is not stated.",
        },
        "author_loss_breakdown_text": {
            "locator": "TP-2725 PDF p8 and p9 text",
            "origin": "author_computed",
            "full_1030": {"kinetic_loss_percent_of_max_isp": [1.3, 2.89], "divergence_loss_percent": [0.60, 0.84], "laminar_bl_loss_percent": [2.3, 2.9], "mixture_ratio_range": [3.84, 5.49]},
            "truncated_427.5_reading_137": {"kinetic_loss_percent": 1.6, "divergence_loss_percent": 2.8, "laminar_bl_loss_percent": 1.9, "adjusted_tdk_isp_s": 452.04, "experimental_isp_s": 452.6, "turbulent_bl_isp_s": 441.28},
            "tdk_vs_experiment_summary": "Isp,V within 0.12-1.9 %; C_F,V within +/-1.3 %; wall pressure within ~+/-5 % except eps~12 and ~1000 where predictions are 15 % low (PDF p11).",
        },
        "absent_fields": {
            "wall_static_pressure_other_readings": "Plotted only (Figs. 9, 10); not tabulated.",
            "throat_reynolds_number": "Not tabulated in TP-2725 (TP-3576 PDF p3 quotes 3.11-4.14e5 for this campaign).",
            "mass_flow_uncertainty": "Not stated (see TP-2720).",
            "wall_temperatures": "Listed only inside the TDK input decks (Appendix A); not transcribed.",
            "tdk_input_decks": "Appendix A (PDF p11-p22) not transcribed; RS/ZS arrays there are TDK inputs normalized by throat radius.",
        },
        "transcription_notes": [
            "Reading 124 vacuum thrust is printed as 2336 N and 536.4 lb. 536.4 lb = 2386.0 N. Isp check: 2386/(0.5058*9.80665) = 481.0 s vs printed 481.3 s, while 2336 N gives 470.9 s. The throat area implied by C_F (F/(P_c,e C_F)) is 5.156 cm2 with 2386 N, matching readings 120-125 (5.155-5.160 cm2), but 5.048 cm2 with 2336 N. INFERENCE: the N value is a typo for 2386. Value kept as printed; the comparison script uses the printed Isp, C_F and c*, which are consistent with 536.4 lb.",
            "Throat area implied by the printed C_F (A = F_V/(P_c,e C_F,V), derived_by_us) clusters by reading group: about 5.088 cm2 for readings 112-117, 5.157 cm2 for 120-125, 5.128 cm2 for 136-137, versus the 5.067 cm2 geometric area (pi*1.27^2). INFERENCE: TP-2725's C_F uses a per-test-day (hot or measured) throat area defined in TP-2720.",
            "Reading 137 oxidizer injection temperature is printed 285.0 K and 531.0 R. 285.0 K = 513.0 R. The R value equals reading 121's fuel temperature in R. INFERENCE: one of the two is a typo; the K value matches TDK Appendix A input for reading 137 ('G285.00' on PDF p21).",
            "Figure 3 row 10 (x = 3.2062 cm): radius printed 4.2001 cm / 1.6536 in (self-consistent). TP-3576 Figure 6 prints 3.8572 cm / 1.5186 in for the same station. The 4.2001 value implies a wall slope of 51 deg between rows 9-10, steeper than the 39.41 deg attachment angle; 3.8572 gives 40 deg. INFERENCE: TP-2725's value is a typo; TP-3576 is likely correct. Both kept as printed in their own files.",
            "Figure 3 row 34: TP-2725 prints 105.0371 cm / 41.3532 in (41.3532*2.54 = 105.037, self-consistent); TP-3576 prints 105.3071 cm (digit transposition there).",
            "Exit area ratio: Table II says 1030; contour gives 1025.0 and Table IV integrates to 1025.0; TP-3576 calls the same contour 1025:1. Wall-pressure Table IV title says 'Nozzle contour, 1000:1'.",
            "Abstract (PDF p3, p24) gives drag 10.85 N at O/F 3.04; body table (PDF p10) and Summary (PDF p11) give 10.86 N.",
            "Definition check (derived_by_us): F_V/(P_c,e*pi*1.27^2 cm^2) for reading 112 = 1.926 vs printed C_F,V 1.917; P_c,e*A_t/mdot = 2388 m/s vs printed c* 2424 m/s; C_F*c*/g0 = 473.8 s vs printed Isp 468.9 s. So the printed C_F, c* and Isp are NOT mutually consistent through a single geometric throat area; c* and C_F definitions (hot throat area, discharge coefficient, etc.) are in TP-2720, not in this report. Isp = F_V/(mdot*g0) is consistent (469.0 s). Treat Isp as the least-processed observable.",
            "Chamber diameter 5.2197 cm (2.055 in.) here; TP-3576 Figure 4 prints 5.22 (2.005), an inch typo there.",
        ],
    }
    return doc


# ----------------------------------------------------------------- TP-3576
pdf76 = ROOT / "src/lrekit/data/raw/ntrs_19960042495/source.pdf"
M_T2 = "TP-3576 PDF p18 (printed p16) Table II"
M_T2c = "TP-3576 PDF p19 (printed p17) Table II concluded"
M_T3 = "TP-3576 PDF p20 (printed p18) Table III"
M_T3c = "TP-3576 PDF p21 (printed p19) Table III concluded"
M_F6 = "TP-3576 PDF p8 (printed p6) Figure 6"

# Table II p18 top: reading At_cm2 At_in2 eps Pca_MPa Pca_psia PcT_MPa PcT_psia Pce_MPa Pce_psia OF
m2a = """
569 5.067 0.7854 1025 12.485 1810.8 12.448 1805.3 12.326 1787.7 3.89
570 5.067 0.7854 1025 12.867 1866.1 12.797 1856.0 12.645 1834.0 5.97
571 5.067 0.7854 1025 12.675 1838.3 12.621 1830.4 12.488 1811.1 4.70
575 5.067 0.7854 1025 14.562 2111.9 14.502 2103.3 14.350 2081.2 4.65
576 5.067 0.7854 1025 14.850 2153.8 14.775 2142.9 14.605 2118.2 5.68
577 5.067 0.7854 1025 14.429 2092.7 14.373 2084.6 14.225 2063.1 4.47
580 5.067 0.7854 1025 16.586 2405.5 16.531 2397.5 16.364 2373.3 4.27
601 5.007 0.7760 440 12.993 1884.4 12.923 1874.3 12.768 1851.8 6.15
602 5.007 0.7760 440 12.740 1847.7 12.681 1839.2 12.542 1819.0 5.11
603 5.007 0.7760 440 12.621 1830.4 12.581 1824.7 12.457 1806.7 4.01
"""
# p18 bottom: reading Fv_N Fv_lbf Pa_kPa Pa_psia cstar_ms cstar_fts eta_cstar
m2b = """
569 11863 2667.1 1.491 0.2162 2476 8124 98.9
570 12957 2913.0 1.342 0.1947 2330 7643 98.6
571 12392 2785.9 1.313 0.1905 2448 8033 99.7
575 14179 3187.7 1.470 0.2132 2448 8033 99.5
576 14904 3350.8 1.510 0.2190 2372 7782 99.4
577 14010 3149.8 1.446 0.2097 2467 8094 99.8
580 16109 3621.7 1.582 0.2295 2490 8170 100.2
601 12498 2809.7 0.9143 0.1326 2328 7637 99.2
602 11923 2680.5 0.7812 0.1133 2416 7925 99.5
603 11450 2574.1 0.6943 0.1007 2497 8192 100.0
"""
# p19 top: reading Pfi_MPa Pfi_psia Tfi_K Tfi_R Poi_MPa Poi_psia Toi_K Toi_R mdot_kgs mdot_lbs
m2c = """
569 16.563 2402.2 297.1 534.8 13.509 1959.3 112.6 202.6 2.522 5.561
570 15.316 2221.3 297.1 534.8 14.393 2087.4 117.8 212.1 2.751 6.064
571 15.863 2300.7 297.3 535.1 13.967 2025.6 121.6 218.8 2.584 5.697
575 18.317 2656.6 296.3 533.3 16.138 2340.6 108.6 195.4 2.970 6.547
576 17.837 2586.9 296.8 534.2 16.778 2433.3 111.6 200.9 3.120 6.878
577 18.353 2661.8 296.8 534.3 15.998 2320.3 115.0 207.0 2.922 6.441
580 21.422 3106.9 298.9 538.1 18.521 2686.1 106.6 191.8 3.329 7.340
601 15.311 2220.6 300.7 541.3 14.480 2100.1 109.1 196.3 2.746 6.054
602 15.570 2258.2 299.5 539.1 14.011 2032.1 109.6 197.2 2.600 5.731
603 16.431 2383.1 299.3 538.8 13.707 1987.9 113.0 203.4 2.498 5.506
"""
# p19 bottom: reading CF etaCF Isp etaIsp
m2d = """
569 1.900 96.8 479.6 95.8
570 2.022 96.3 480.4 95.0
571 1.958 97.3 489.0 96.9
575 1.950 97.1 486.9 96.9
576 2.014 97.0 487.2 96.4
577 1.944 97.3 489.0 97.1
580 1.943 97.9 493.4 98.2
601 1.955 94.0 464.1 93.2
602 1.899 94.2 467.7 93.7
603 1.836 94.2 467.5 94.1
"""
# Table III wall static pressures kPa (psia); '-' = not measured at that tap for that nozzle
WP_EPS_1025 = [100, 200, 300, 388, 500, 635, 800, 975]
WP_EPS_440 = [101.2, 202.4, 303.6, 392.7]
wp1025 = {
    569: [(13.34, 1.935), (5.766, 0.8362), (3.476, 0.5041), (2.522, 0.3658), (1.789, 0.2594), (1.351, 0.1959), (1.008, 0.1462), (0.7853, 0.1139)],
    570: [(14.39, 2.087), (6.281, 0.9109), (3.929, 0.5699), (2.990, 0.4337), (2.224, 0.3225), (1.624, 0.2356), (1.197, 0.1736), (0.9163, 0.1329)],
    571: [(14.90, 2.161), (6.470, 0.9383), (3.895, 0.5649), (2.832, 0.4108), (2.035, 0.2952), (1.496, 0.2169), (1.105, 0.1602), (0.8550, 0.1240)],
    575: [(17.03, 2.470), (7.350, 1.066), (4.456, 0.6462), (3.252, 0.4717), (2.299, 0.3335), (1.687, 0.2446), (1.247, 0.1809), (0.9646, 0.1399)],
    576: [(17.20, 2.495), (7.426, 1.077), (4.656, 0.6753), (3.512, 0.5093), (2.535, 0.3676), (1.854, 0.2689), (1.362, 0.1975), (1.048, 0.1520)],
    577: [(16.80, 2.436), (7.302, 1.059), (4.410, 0.6396), (3.232, 0.4688), (2.289, 0.3320), (1.674, 0.2428), (1.246, 0.1807), (0.9550, 0.1385)],
    580: [(19.09, 2.769), (8.253, 1.197), (4.955, 0.7186), (3.609, 0.5234), (2.549, 0.3697), (1.872, 0.2715), (1.380, 0.2002), (1.069, 0.1551)],
}
wp440 = {
    601: [(14.78, 2.143), (6.847, 0.9930), (4.028, 0.5842), (3.026, 0.4389)],
    602: [(14.79, 2.145), (6.723, 0.9750), (4.003, 0.5805), (2.968, 0.4305)],
    603: [(13.68, 1.984), (6.172, 0.8952), (3.725, 0.5403), (2.755, 0.3996)],
}
f6_76 = f3_25.replace("3.2062 1.2623 4.2001 1.6536", "3.2062 1.2623 3.8572 1.5186").replace("105.0371 41.3532", "105.3071 41.3532")
assert f6_76 != f3_25


def tp3576():
    a = {r[0]: r for r in rows(m2a)}; b = {r[0]: r for r in rows(m2b)}
    c_ = {r[0]: r for r in rows(m2c)}; d = {r[0]: r for r in rows(m2d)}
    cases = []
    for rd in a:
        A, B, C, D = a[rd], b[rd], c_[rd], d[rd]
        eps = float(A[3]); pce = float(A[8])
        cs = {
            "reading": int(rd),
            "configuration": "full_1025" if eps > 1000 else "truncated_440",
            "propellants": "GH2 / LOX (TP-3576 PDF p4 text: gaseous hydrogen fuel circuit, liquid oxygen oxidizer circuit)",
            "throat_area": v(float(A[1]), "cm2", "measured", M_T2, si=float(A[1]) * 1e-4, si_unit="m2", alt=float(A[2]), alt_unit="in.2",
                             note="Average of daily throat-diameter measurements; one value per hardware piece (PDF p9 text)."),
            "area_ratio": v(eps, "-", "measured_design_geometry", M_T2),
            "chamber_pressure_injector_end": v(float(A[4]), "MPa", "measured", M_T2, si=float(A[4]) * 1e6, si_unit="Pa", alt=float(A[5]), alt_unit="psia"),
            "chamber_pressure_momentum_corrected": v(float(A[6]), "MPa", "derived_by_author", M_T2, si=float(A[6]) * 1e6, si_unit="Pa", alt=float(A[7]), alt_unit="psia"),
            "chamber_pressure_effective": v(pce, "MPa", "derived_by_author", M_T2, si=pce * 1e6, si_unit="Pa", alt=float(A[9]), alt_unit="psia",
                                            note="P_c,e = P_c,T * (0.994 - 0.00099 O/F); correlation calibrated in eps 10.7/4 sea-level firings with P_c,e = F_V/(C_F,V,TDK * A_t) (Eqs. 3-5, Fig. 7, PDF p9-p10). P_c,e therefore embeds a TDK thrust-coefficient calibration."),
            "mixture_ratio": v(float(A[10]), "O/F mass", "measured", M_T2),
            "vacuum_thrust": v(float(B[1]), "N", "measured", M_T2, si=float(B[1]), si_unit="N", alt=float(B[2]), alt_unit="lbf",
                               note="Measured thrust with aneroid correction plus Pa*A_exit vacuum correction (Eq. 2, PDF p8-p9)."),
            "ambient_pressure": v(float(B[3]), "kPa", "measured", M_T2, si=float(B[3]) * 1e3, si_unit="Pa", alt=float(B[4]), alt_unit="psia"),
            "cstar": v(float(B[5]), "m/s", "derived_by_author", M_T2, si=float(B[5]), si_unit="m/s", alt=float(B[6]), alt_unit="ft/s", note="c* = P_c,e A_t / mdot (Eq. 6)."),
            "cstar_efficiency": v(float(B[7]), "percent", "derived_by_author", M_T2, note="Relative to CEC ODE c* with measured inlet enthalpy (Eq. 9)."),
            "fuel_injection_pressure": v(float(C[1]), "MPa", "measured", M_T2c, si=float(C[1]) * 1e6, si_unit="Pa", alt=float(C[2]), alt_unit="psia"),
            "fuel_injection_temperature": v(float(C[3]), "K", "measured", M_T2c, si=float(C[3]), si_unit="K", alt=float(C[4]), alt_unit="R"),
            "oxidizer_injection_pressure": v(float(C[5]), "MPa", "measured", M_T2c, si=float(C[5]) * 1e6, si_unit="Pa", alt=float(C[6]), alt_unit="psia"),
            "oxidizer_injection_temperature": v(float(C[7]), "K", "measured", M_T2c, si=float(C[7]), si_unit="K", alt=float(C[8]), alt_unit="R"),
            "propellant_mass_flow": v(float(C[9]), "kg/s", "measured", M_T2c, si=float(C[9]), si_unit="kg/s", alt=float(C[10]), alt_unit="lbm/s"),
            "vacuum_thrust_coefficient": v(float(D[1]), "-", "derived_by_author", M_T2c, note="C_F,V = F_V/(P_c,e A_t) (Eq. 7)."),
            "vacuum_thrust_coefficient_efficiency": v(float(D[2]), "percent", "derived_by_author", M_T2c, note="Relative to CEC ODE C_F,V (Eq. 10)."),
            "vacuum_isp": v(float(D[3]), "s", "derived_by_author", M_T2c, si=float(D[3]) * 9.807, si_unit="N*s/kg (x g=9.807 as printed in Symbols)", note="I_sp,V = F_V/(mdot g) (Eq. 8)."),
            "vacuum_isp_efficiency": v(float(D[4]), "percent", "derived_by_author", M_T2c, note="Relative to CEC ODE Isp (Eq. 11)."),
            "tdk_prediction": null("TP-3576 gives no TDK prediction for the altitude readings (TDK C_F appears only in Table I for the eps 10.7/4 calibration firings)."),
        }
        iv = int(rd)
        taps = wp1025.get(iv) or wp440.get(iv)
        epss = WP_EPS_1025 if iv in wp1025 else WP_EPS_440
        cs["wall_static_pressure"] = {
            "locator": f"{M_T3}; {M_T3c}" if iv in wp1025 else M_T3,
            "origin": "measured",
            "points": [{"area_ratio": e, "p_kPa": p, "p_psia": q, "p_Pa": p * 1e3, "p_over_pce": p * 1e3 / (pce * 1e6)} for e, (p, q) in zip(epss, taps)],
            "note": "p_over_pce derived_by_us = p / P_c,e of the same reading. The 440:1 nozzle taps are labelled 101.2/202.4/303.6/392.7, i.e. the 1025:1 tap labels times 5.067/5.007 (= 1.012), consistent with the same tap stations and a different throat piece.",
        }
        cases.append(cs)

    doc = {
        "schema": "lrekit.validation.nasa_hotfire.transcription/v1",
        "source": {
            "id": "ntrs_19960042495",
            "report": "NASA TP-3576",
            "title": "Experimental Performance of a High-Area-Ratio Rocket Nozzle at High Combustion Chamber Pressure",
            "authors": ["Robert S. Jankovsky", "John M. Kazaroff", "Albert J. Pavli"],
            "date": "June 1996",
            "pdf": "src/lrekit/data/raw/ntrs_19960042495/source.pdf",
            "pdf_pages": 24,
            "sha256": sha(pdf76),
            "page_convention": "PDF page numbers are 1-based in the PDF file; printed page = PDF page - 2.",
        },
        "review": {
            "reviewer": REVIEWER,
            "review_state": STATE,
            "method": "Pages rendered with pdftoppm at 150 dpi and 300 dpi crops, read as images; pdftotext -layout used as a cross-check only. SI/US pairs cross-checked numerically.",
            "pages_read": [3, 4, 6, 7, 8, 9, 10, 11, 18, 19, 20, 21],
        },
        "related_campaign": {
            "statement": "Same nozzle contour family as TP-2725/TP-2726/TP-2720 (the 1030:1 = 1025:1 nozzle; Figure 6 coordinates match TP-2725 Figure 3 except two rows) and the same RETF altitude capsule; different chamber (water-cooled copper), LOX instead of GOX, P_c 12.3-16.4 MPa vs 2.4 MPa, turbulent rather than laminar boundary layer (throat Re 1.43-2.05e6 vs 3.1-4.1e5, PDF p3). Treat as a related-hardware campaign; the 1025:1 and 440:1 readings within this file share hardware and must be grouped together.",
            "independent_groups_in_this_file": 1,
        },
        "facility_and_hardware": {
            "injector": v("porous face plate for GH2, 36 LOX tubes; GH2/GO2 torch igniter", "text", "measured_design_geometry", "TP-3576 PDF p6 text; Figure 3 PDF p7"),
            "chamber": v("water-cooled copper, same contour as TP-2720 chamber; 15.24 cm (6 in.) long, diameter 5.22 cm, throat diameter 2.54 cm (1 in.), 25 deg convergence", "text", "measured_design_geometry", "TP-3576 PDF p6 text; Figure 4 PDF p7"),
            "altitude_capsule_pressure": v("about 4.1 kPa before firing, pumped to about 1.4 kPa during firing; ~3 s firings with ~0.5 s steady state", "text", "measured", "TP-3576 PDF p7 text"),
            "flow_attachment": v("All reported altitude data are with attached flow (no sudden wall-pressure rise)", "text", "derived_by_author", "TP-3576 PDF p11 text"),
        },
        "geometry": {
            "contour_type": v("modified Rao contour (Summary, PDF p3); design process in TP-2720", "text", "measured_design_geometry", "TP-3576 PDF p3 and p6"),
            "throat_area_1025": v(5.067, "cm2", "measured", M_T2, si=5.067e-4, si_unit="m2", alt=0.7854, alt_unit="in.2"),
            "throat_area_440": v(5.007, "cm2", "measured", M_T2, si=5.007e-4, si_unit="m2", alt=0.7760, alt_unit="in.2"),
            "throat_diameter_nominal": v(2.54, "cm", "measured_design_geometry", "TP-3576 PDF p3 and Figure 4 PDF p7", si=0.0254, si_unit="m", alt=1.0, alt_unit="in."),
            "contraction_ratio": null("Not stated numerically in TP-3576; (5.22/2.54)^2 = 4.22 (derived_by_us), matching TP-2725 ECRAT 4.223."),
            "exit_angle": null("Not stated in TP-3576 (TP-2725 Table I gives 7.94 deg full, 15.5 deg truncated at 427.5)."),
            "truncation_area_ratio": v(440, "-", "measured_design_geometry", M_T2, note="TP-2725 truncation is 427.5; relation between the two truncations not stated."),
            "contour": contour(f6_76, M_F6),
        },
        "uncertainty": {
            "thrust_stand": v("17.8 kN (4000 lbf) full scale; designed 2-sigma variation < +/-0.1 % of full scale (+/-17.8 N, about 0.12-0.16 % of the 11-16 kN readings); calibrated in situ at altitude pressure against a NIST-traceable reference load cell with 2-sigma < +/-0.05 % FS", "text", "measured", "TP-3576 PDF p4 text"),
            "venturi_discharge_coefficient": v("+/-0.5 % of full scale (CEES calibration, NIST traceable)", "text", "measured", "TP-3576 PDF p8 text"),
            "chamber_pressure": null("No numerical uncertainty stated for P_c,a or P_c,e. P_c,e relies on a TDK-calibrated correlation (Fig. 7, scatter roughly +/-1 % by eye, not quantified)."),
            "isp_cf_cstar": null("No combined uncertainty stated."),
        },
        "cases": cases,
        "not_transcribed": {
            "table_I_atmospheric_tests": "PDF p16-p17: eps 10.7 and 4 calibration firings. Their P_c,e is defined from TDK C_F (Eq. 5), so their C_F is TDK by construction; not a nozzle-model observation.",
            "table_IV_wall_temperatures": "PDF p23-p24, outside-wall thermocouples; heat-transfer data, not needed for N3.",
            "figure_fits": "Least-squares fits printed in Figures 8, 10-13 (PDF p11-p14) are author regressions of the tabulated data; not transcribed.",
        },
        "transcription_notes": [
            "Figure 6 row 10 radius 3.8572 cm / 1.5186 in differs from TP-2725 Figure 3 (4.2001 / 1.6536); see tp2725.json note. Figure 6 row 34 axial 105.3071 cm vs 41.3532 in (= 105.037 cm): digit transposition in TP-3576.",
            "Figure 4 prints chamber diameter '5.22 (2.005)'; 5.22 cm = 2.055 in. (TP-2725 PDF p5 gives 5.2197 cm (2.055 in.)).",
            "Definition check (derived_by_us) for reading 569: F_V/(P_c,e A_t) = 11863/(12.326e6*5.067e-4) = 1.8994 (printed 1.900); P_c,e A_t/mdot = 2476.5 m/s (printed 2476); F_V/(mdot*9.807) = 479.6 s (printed 479.6). TP-3576 values are internally consistent with Eqs. 6-8.",
            "Report-implied ODE references (derived_by_us): C_F,V,ODE = C_F,V/eta_CF etc.; efficiencies printed to 0.1 % so implied references carry about +/-0.05 % rounding.",
        ],
    }
    return doc


if __name__ == "__main__":
    for name, doc in (("tp2725.json", tp2725()), ("tp3576.json", tp3576())):
        (OUTDIR / name).write_text(json.dumps(doc, indent=1) + "\n")
        print("wrote", OUTDIR / name, len(doc["cases"]), "cases")
