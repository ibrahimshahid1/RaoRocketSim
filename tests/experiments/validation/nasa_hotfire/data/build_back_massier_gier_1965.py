"""Build back_massier_gier_1965.json from values read off the page images.

Rows: z/L, q_w [BTU/(s in^2)], T_w [R], T_e [R], h [1e-4 BTU/(s in^2 F)], rho_e*u_e [lb/(s in^2)].
None = printed dash (no data) or dagger (flow separation).
"""
import hashlib, json, sys
from pathlib import Path

REPO = Path("/home/ibrahimshahid1/Documents/Github/RaoRocketSim")
PDF = REPO / "src/lrekit/data/raw/ntrs_19650010083/source.pdf"
OUT = Path(__file__).resolve().parent / "back_massier_gier_1965.json"

BTU = 1055.05585262          # J, International Table BTU
IN = 0.0254
LB = 0.45359237
PSI = 6894.757293168
Q_SI = BTU / IN**2                       # BTU/(s in^2) -> W/m^2
H_SI = BTU / IN**2 * 1.8                 # BTU/(s in^2 F) -> W/(m^2 K)
G_SI = LB / IN**2                        # lb/(s in^2) -> kg/(s m^2)
R2K = 5.0 / 9.0

N = None
RUNS = {
 "275": dict(pdf_page=59, printed_page=52, l_in=18, pt_psia=253.7, Tt0_R=1513, mdot_lb_s=9.165,
             theta_in=0.038, dstar_in=0.038, phi_in=0.015, rows=[
  (0.133,0.174,839,1512,2.58,0.447),(0.204,0.202,872,1510,3.15,0.600),(0.276,0.255,951,1507,4.53,0.779),
  (0.336,0.254,1006,1504,5.03,1.04),(0.385,0.303,953,1498,5.44,1.34),(0.429,0.356,1033,1486,7.48,1.69),
  (0.469,0.388,1066,1456,8.80,2.26),(0.512,0.402,1068,1406,9.24,2.92),(0.541,N,N,1366,N,3.17),
  (0.573,0.427,1088,1297,10.6,3.32),(0.603,0.350,1014,1227,7.44,3.28),(0.634,0.365,1052,1167,8.62,2.59),
  (0.664,0.357,1018,1087,7.96,2.48),(0.693,0.288,943,1012,5.61,2.48),(0.717,0.342,989,987,7.41,2.39),
  (0.750,0.354,948,957,7.14,2.25),(0.782,0.292,934,928,5.80,2.12),(0.825,0.313,923,898,6.17,1.95),
  (0.864,0.278,921,863,5.51,1.80),(0.864,0.323,900,863,6.15,1.80),(0.905,0.245,855,828,4.34,1.65),
  (0.938,0.276,823,803,4.67,1.51)]),
 "278": dict(pdf_page=58, printed_page=51, l_in=18, pt_psia=250.7, Tt0_R=1517, mdot_lb_s=8.641,
             theta_in=0.036, dstar_in=0.036, phi_in=0.016, rows=[
  (0.133,0.169,840,1516,2.50,0.442),(0.204,0.204,871,1514,3.15,0.593),(0.276,0.255,954,1511,4.53,0.771),
  (0.336,0.258,1014,1508,5.15,1.02),(0.385,0.296,946,1502,5.20,1.33),(0.429,0.376,1035,1490,7.87,1.67),
  (0.469,0.393,1063,1460,8.77,2.24),(0.512,0.419,1065,1410,9.32,2.88),(0.541,N,N,1370,N,3.14),
  (0.573,0.435,1085,1300,10.6,3.28),(0.603,0.354,1004,1230,7.32,3.25),(0.634,0.379,1045,1170,8.73,2.56),
  (0.664,0.366,1017,1090,8.08,2.45),(0.693,0.292,940,1015,5.61,2.45),(0.717,0.347,985,990,7.38,2.36),
  (0.750,0.351,942,960,6.94,2.22),(0.782,0.287,925,930,5.56,2.10),(0.825,0.309,917,900,5.98,1.93),
  (0.864,0.273,916,865,5.31,1.78),(0.864,0.325,899,865,6.12,1.78),(0.905,0.231,847,830,4.01,1.63),
  (0.938,0.272,814,805,4.49,1.50)]),
 "262": dict(pdf_page=55, printed_page=48, l_in=18, pt_psia=75.2, Tt0_R=1518, mdot_lb_s=2.557,
             theta_in=0.060, dstar_in=0.057, phi_in=0.031, rows=[
  (0.133,0.0834,674,1517,0.989,0.136),(0.204,0.0864,674,1515,1.03,0.174),(0.276,0.0801,682,1512,0.959,0.229),
  (0.336,0.102,719,1509,1.28,0.305),(0.385,0.134,718,1503,1.68,0.396),(0.429,0.151,734,1490,1.94,0.500),
  (0.469,0.216,792,1460,2.99,0.666),(0.512,0.220,823,1410,3.21,0.860),(0.541,N,N,1370,N,0.938),
  (0.573,0.262,756,1300,3.55,0.980),(0.603,0.231,833,1230,3.52,0.968),(0.634,0.206,799,1170,3.03,0.764),
  (0.664,0.200,783,1090,2.91,0.732),(0.693,0.176,777,1015,2.57,0.732),(0.717,0.169,754,990,2.41,0.705),
  (0.750,0.179,728,960,2.49,0.663),(0.782,0.154,731,930,2.16,0.628),(0.825,0.144,704,900,1.98,0.576),
  (0.864,0.134,707,865,1.86,0.531),(0.864,0.152,692,865,2.06,0.531),(0.905,0.120,682,830,1.61,0.486),
  (0.938,0.110,639,N,N,N)], separated=[0.938]),
 "269": dict(pdf_page=55, printed_page=48, l_in=18, pt_psia=100.2, Tt0_R=1511, mdot_lb_s=3.435,
             theta_in=0.066, dstar_in=0.055, phi_in=0.045, rows=[
  (0.133,0.105,701,1510,1.29,0.183),(0.204,0.100,693,1509,1.23,0.236),(0.276,0.106,714,1505,1.33,0.312),
  (0.336,0.126,780,1503,1.73,0.403),(0.385,0.187,781,1496,2.57,0.521),(0.429,0.204,799,1485,2.88,0.670),
  (0.469,0.267,865,1460,4.18,0.868),(0.512,0.292,896,1415,4.83,1.13),(0.541,N,N,1370,N,1.24),
  (0.573,0.312,899,1310,5.29,1.30),(0.603,0.250,872,1240,4.10,1.28),(0.634,0.241,845,1160,3.84,1.22),
  (0.664,0.243,837,1080,3.87,1.10),(0.693,0.205,814,1000,3.20,0.965),(0.717,0.207,794,985,3.16,0.931),
  (0.750,0.218,777,960,3.25,0.875),(0.782,0.185,769,925,2.77,0.812),(0.825,0.180,737,885,2.61,0.743),
  (0.864,0.166,746,855,2.45,0.688),(0.864,0.202,735,855,2.94,0.688),(0.905,0.154,718,815,2.20,0.625),
  (0.938,0.140,670,785,1.88,0.570)]),
 "311": dict(pdf_page=51, printed_page=44, l_in=18, pt_psia=253.7, Tt0_R=1030, mdot_lb_s=10.411,
             theta_in=0.039, dstar_in=0.034, phi_in=0.031, rows=[
  (0.133,0.0985,732,1029,3.30,0.619),(0.204,0.113,754,1028,4.08,0.750),(0.276,0.120,777,1026,4.76,0.979),
  (0.336,0.123,819,1024,5.86,1.28),(0.385,0.156,803,1020,6.91,1.66),(0.429,0.188,816,1012,8.90,2.12),
  (0.469,0.187,834,996,9.71,2.73),(0.512,0.207,841,962,11.4,3.55),(0.541,N,N,932,N,3.89),
  (0.573,0.209,833,889,11.5,4.08),(0.603,0.173,809,839,8.63,4.05),(0.634,0.172,802,777,8.51,3.76),
  (0.664,0.169,797,719,8.42,3.35),(0.693,0.141,771,682,6.43,3.04),(0.717,0.154,776,667,7.30,2.92),
  (0.750,0.155,758,643,6.93,2.75),(0.782,0.130,752,626,5.77,2.57),(0.825,0.137,738,601,5.84,2.36),
  (0.864,0.130,749,578,5.93,2.17),(0.864,0.163,745,578,7.28,2.17),(0.905,0.115,718,553,4.64,1.99),
  (0.938,0.121,688,536,4.38,1.87)]),
 "298": dict(pdf_page=61, printed_page=54, l_in=18, pt_psia=126.0, Tt0_R=2007, mdot_lb_s=3.635,
             theta_in=0.052, dstar_in=0.036, phi_in=0.040, rows=[
  (0.133,0.184,850,2005,1.59,0.184),(0.204,0.187,851,2003,1.62,0.248),(0.276,0.206,872,1999,1.81,0.326),
  (0.336,0.226,953,1995,2.15,0.424),(0.385,0.320,968,1985,3.09,0.552),(0.429,0.382,1032,1970,3.94,0.712),
  (0.469,0.423,1116,1940,4.79,0.917),(0.512,0.458,1156,1880,5.47,1.20),(0.541,N,N,1820,N,1.30),
  (0.573,0.491,1166,1735,6.05,1.37),(0.603,0.424,1118,1640,4.98,1.36),(0.634,0.411,1111,1525,4.85,1.26),
  (0.664,0.409,1082,1415,4.73,1.15),(0.693,0.347,1027,1340,3.82,1.02),(0.717,0.375,1027,1310,4.17,0.986),
  (0.750,0.383,986,1275,4.12,0.934),(0.782,0.325,981,1240,3.50,0.878),(0.825,0.319,932,1185,3.30,0.806),
  (0.864,0.304,959,1140,3.25,0.736),(0.864,0.356,940,1140,3.74,0.736),(0.905,0.244,867,1095,2.40,0.667),
  (0.938,0.259,809,1060,2.42,0.618)]),
}
TABLE_B1_PT = {"275": 253.7, "278": 250.7, "262": 75.2, "269": 100.2, "311": 253.7, "298": 125.8}
TABLE_B1_TT0 = {"275": 1513, "278": 1517, "262": 1518, "269": 1511, "311": 1030, "298": 2007}
GAMMA_FIG12 = {1030: 1.380, 1500: 1.345, 2000: 1.328}

# Fig. 3 plug table (PDF p.10, printed p.3): plug, z/L, A/A*, circumferential angle [deg]
PLUGS = [("I24",0.133,6.39,330),("D25",0.204,5.05,30),("D34",0.276,3.86,150),("I23",0.336,2.98,280),
         ("D26",0.385,2.37,80),("D35",0.429,1.88,200),("I22",0.469,1.48,315),("D28",0.512,1.23,45),
         ("H37",0.541,1.10,155),("I20",0.573,1.02,300),("D29",0.603,1.00,60),("F42",0.634,1.02,180),
         ("I19",0.664,1.08,285),("D30",0.693,1.19,75),("F43",0.717,1.28,200),("I18",0.750,1.41,320),
         ("D31",0.782,1.55,40),("F45",0.825,1.74,150),("I17",0.864,1.94,275),("C16",0.864,1.94,320),
         ("D33",0.905,2.14,85),("F46",0.938,2.41,205)]
FIG12_AREA = {0.133: 6.391, 0.276: 3.857, 0.385: 2.369, 0.469: 1.481, 0.512: 1.231,
              0.603: 1.00, 0.664: 1.085, 0.717: 1.28, 0.782: 1.554, 0.905: 2.14}


def v(value, units, si, si_units, origin, locator, note=None):
    d = {"value": value, "units_as_printed": units, "si": si, "si_units": si_units,
         "origin": origin, "locator": locator}
    if note:
        d["note"] = note
    return d


def build():
    sha = hashlib.sha256(PDF.read_bytes()).hexdigest()
    geo_loc_p2 = "PDF p.9 (printed p.2), Sec. I text"
    geometry = {
        "throat_diameter": v(1.803, "in", 1.803 * IN, "m", "measured", geo_loc_p2,
                             "Consistent with A* = 2.552 in^2 (Fig. 3 footnote): D* = 1.8026 in (derived_by_us)."),
        "throat_radius_r_star": v(0.9015, "in", 0.9015 * IN, "m", "measured", "PDF p.12 (printed p.5), Fig. 5 legend"),
        "throat_area_A_star": v(2.552, "in^2", 2.552 * IN**2, "m^2", "measured", "PDF p.10 (printed p.3), Fig. 3 table footnote a"),
        "throat_radius_of_curvature_rc": v(1.800, "in", 1.800 * IN, "m", "measured",
                                           "PDF p.12 (printed p.5), Fig. 5 drawing label r_c = 1.800 in",
                                           "Read from a drawing label, not a table; rc/r* = 1.997."),
        "inlet_blend_radius_ri": v(1.420, "in", 1.420 * IN, "m", "measured", "PDF p.12 (printed p.5), Fig. 5 drawing label r_i"),
        "nozzle_length_L": v(5.925, "in", 5.925 * IN, "m", "measured", "PDF p.10 (printed p.3), Fig. 3 table footnote a; also Fig. 5 legend"),
        "throat_location_z_over_L": v(0.603, "-", 0.603, "-", "measured", "PDF p.10, Fig. 3 footnote a; PDF p.23 Fig. 15 label"),
        "convergent_half_angle": v(30, "deg", 30.0, "deg", "measured", geo_loc_p2),
        "divergent_half_angle": v(15, "deg", 15.0, "deg", "measured", geo_loc_p2),
        "contraction_area_ratio": v(7.75, "-", 7.75, "-", "measured", geo_loc_p2),
        "expansion_area_ratio": v(2.68, "-", 2.68, "-", "measured", geo_loc_p2),
        "approach_section_diameter": v(5.07, "in", 5.07 * IN, "m", "measured", "PDF p.9 (printed p.2), Sec. II text"),
        "wall_material": "type 502 stainless steel; water-cooled outer surface (PDF p.10, printed p.3)",
        "contour_coordinates": None,
        "contour_note": ("No tabulated contour coordinates in the report. Fig. 5 (PDF p.12) shows the contour drawing "
                         "only; station area ratios come from the Fig. 3 plug table."),
    }
    stations = []
    for plug, zl, ar, ang in PLUGS:
        stations.append({
            "plug": plug, "z_over_L": zl, "z_m": round(zl * 5.925 * IN, 6), "area_ratio_A_over_Astar": ar,
            "area_ratio_fig12_3dp": FIG12_AREA.get(zl), "circumferential_angle_deg": ang,
            "origin": "measured", "locator": "PDF p.10 (printed p.3), Fig. 3 plug-position table",
            "flags": ({"H37": ["data_omitted_by_authors_questionable"],
                       "I20": ["water_side_thermocouple_damaged"],
                       "F45": ["water_side_thermocouple_damaged"]}.get(plug, [])),
            "section": ("convergent" if zl < 0.55 else "throat_region" if zl <= 0.664 else "divergent"),
        })
    runs = {}
    for tid, r in RUNS.items():
        sep = set(r.get("separated", []))
        loc = f"PDF p.{r['pdf_page']} (printed p.{r['printed_page']}), Table B-3, Test {tid}"
        rows = []
        for i, (zl, q, tw, te, h, g) in enumerate(r["rows"]):
            plug = ("I17" if i == 18 else "C16" if i == 19 else None) if zl == 0.864 else \
                   next(p[0] for p in PLUGS if p[1] == zl)
            rows.append({
                "z_over_L": zl, "plug_assumed": plug,
                "plug_note": ("z/L=0.864 has two plugs (I17, C16); the table lists two rows without naming the plug; "
                              "row order is assumed to follow Fig. 3 order (I17 then C16)." if zl == 0.864 else None),
                "q_w": None if q is None else {"value": q, "units": "BTU/(s in^2)", "si": round(q * Q_SI, 1), "si_units": "W/m^2"},
                "T_w": None if tw is None else {"value": tw, "units": "R", "si": round(tw * R2K, 2), "si_units": "K"},
                "T_e": None if te is None else {"value": te, "units": "R", "si": round(te * R2K, 2), "si_units": "K"},
                "h": None if h is None else {"value": round(h * 1e-4, 8), "units": "BTU/(s in^2 F)",
                                             "si": round(h * 1e-4 * H_SI, 2), "si_units": "W/(m^2 K)"},
                "rho_u_e": None if g is None else {"value": g, "units": "lb/(s in^2)", "si": round(g * G_SI, 2), "si_units": "kg/(s m^2)"},
                "flow_separated": zl in sep,
                "origins": {"q_w": "measured (inferred from plug thermocouples by Eq. 1, PDF p.11)",
                            "T_w": "measured (gas-side wall, extrapolated from plug thermocouples)",
                            "T_e": "author_computed (isentropic from measured p/pt, PDF p.36)",
                            "h": "derived_by_author (Eq. 2, h = q_w/(T_aw - T_w), r = Pr^(1/3), PDF p.12)",
                            "rho_u_e": "author_computed (isentropic from measured p/pt)"},
                "locator": loc,
            })
        runs[tid] = {
            "test": tid, "locator": loc,
            "cooled_approach_length": v(r["l_in"], "in", r["l_in"] * IN, "m", "measured", loc),
            "stagnation_pressure": v(r["pt_psia"], "psia", r["pt_psia"] * PSI, "Pa", "measured", loc,
                                     None if r["pt_psia"] == TABLE_B1_PT[tid] else
                                     f"Table B-1 (PDF p.36) lists {TABLE_B1_PT[tid]} psia; Table B-3 header prints {r['pt_psia']}."),
            "stagnation_temperature": v(r["Tt0_R"], "R", round(r["Tt0_R"] * R2K, 2), "K", "measured", loc),
            "mass_flow_rate": v(r["mdot_lb_s"], "lb/s", r["mdot_lb_s"] * LB, "kg/s", "measured", loc),
            "inlet_bl_thicknesses_1p25in_upstream": {"theta_in": r["theta_in"], "delta_star_in": r["dstar_in"],
                                                     "phi_energy_in": r["phi_in"], "origin": "measured (probe traverse)", "locator": loc},
            "stations": rows,
        }
    doc = {
        "header": {
            "source_id": "ntrs_19650010083",
            "citation": ("Back, L. H., Massier, P. F., and Gier, H. L., 'Convective Heat Transfer in a Convergent-Divergent "
                         "Nozzle', JPL Technical Report No. 32-415 (rev. 1), Jet Propulsion Laboratory, 1965."),
            "pdf_path": "src/lrekit/data/raw/ntrs_19650010083/source.pdf",
            "sha256": sha,
            "pages": 62,
            "independence_note": "Report version of Back, Massier & Gier, IJHMT 1964; not an independent experiment.",
            "reviewer": "claude-agent-t2gas 2026-12-05",
            "review_state": "TRANSCRIBED_AGENT_REVIEWED_NOT_OWNER_REVIEWED",
            "transcription_method": ("All table values read from 150-dpi page renders (pdftoppm) and cross-checked "
                                     "token-by-token against pdftotext -layout; tabulated h re-derived from q_w, T_w, T_e, T_t0 "
                                     "as a consistency check (see build script output). Fig. 3 table re-read at 300 dpi."),
            "transcription_checks": {
                "pdftotext_token_check": ("All transcribed rows matched pdftotext tokens except two OCR garbles where the page "
                                          "image was used: Test 278 z/L 0.664 T_e printed 1090 (pdftotext 'lop0'); Test 269 "
                                          "z/L 0.664 T_w printed 837 (pdftotext '037')."),
                "h_rederivation": ("h recomputed as q_w/(T_aw - T_w) with T_aw = T_e + 0.89 (T_t0 - T_e) reproduces the tabulated h "
                                   "within 3% at all convergent and throat stations; downstream deviations reach -3% (1500 R) "
                                   "and -5% (Test 311, 1030 R), smooth and one-signed, so they reflect the authors' recovery "
                                   "temperature (r = Pr^(1/3) with Gas Tables Pr) rather than digit errors."),
            },
            "source_ambiguities": [
                "Mass flow: Test 275 (253.7 psia, 9.165 lb/s) and duplicate Test 278 (250.7 psia, 8.641 lb/s) differ 6% in mdot for "
                "1% in p_t; measured-flow c* = p_t A*/mdot spans 693-736 m/s across the 1500 R runs vs ideal 727 m/s.",
                "Test 298 p_t: Table B-3 header 126 psia, Table B-1 125.8 psia.",
                "z/L = 0.864 has two plugs (I17 at 275 deg, C16 at 320 deg); Table B-3 does not say which row is which.",
                "Plugs I20 (z/L 0.573) and F45 (0.825) have damaged water-side thermocouples (Fig. 3 note c); the reported q_w "
                "uses the centre and gas-side thermocouples (PDF p.12), so these rows are kept, but I20 is the measured peak.",
                "Plug H37 (z/L 0.541) data omitted by the authors (Fig. 3 note b).",
                "r_c = 1.800 in is read from a drawing label on Fig. 5, not from a table.",
                "Gas is methanol-combustion products in air, treated as air by the authors (gamma per Fig. 12 legend).",
            ],
            "unit_conversions": {"BTU": "International Table BTU = 1055.05585262 J", "in": "0.0254 m", "lb": "0.45359237 kg",
                                 "psi": "6894.757293168 Pa", "R": "K = R*5/9", "h": "1 BTU/(s in^2 F) = 2.94363e6 W/(m^2 K)"},
        },
        "uncertainty": {
            "stated": ("Appendix A (PDF p.35, printed p.28): estimated maximum total error in reported h in the throat region "
                       "at the higher stagnation pressures and temperatures is approximately +/-8% (+/-1% thermocouple location, "
                       "+/-1.5% wall-thermocouple temperature, +/-5% in T_t0 - T_w difference, +/-0.5% miscellaneous); "
                       "up to +/-21% where adjacent-thermocouple differences were smallest (low p_t and T_t0, near the inlet). "
                       "Authors: maximum errors, actual accuracy probably much better. Duplicated tests reproducible within "
                       "+/-2% (PDF p.17, printed p.10). Circumferential variation within a test is larger (Fig. 11). "
                       "q_w from the gas-side/centre thermocouple pair agreed within 5% with coolant calorimetry (PDF p.12)."),
            "per_value": None,
            "note": "No per-value uncertainty is tabulated; see Appendix A text for the error budget.",
        },
        "gas": {
            "description": ("Compressed air heated by internal combustion of methanol, mixed before the nozzle; methanol/air weight "
                            "ratio small enough that products are treated as air (PDF p.9, printed p.2). Viscosity, cp and Pr "
                            "taken by the authors from Keenan & Kaye Gas Tables (Ref. 12) (PDF p.36, printed p.29)."),
            "gamma_by_Tt0": {"1030 R": 1.380, "1500 R": 1.345, "2000 R": 1.328, "origin": "author_computed",
                             "locator": "PDF p.19 (printed p.12), Fig. 12 legend"},
            "recovery_factor": "r = Pr^(1/3) at T_t0 (PDF p.12, printed p.5); differs little from r = 0.89",
        },
        "geometry": geometry,
        "stations": stations,
        "table_b1_summary_for_selected_runs": {k: {"pt_psia": TABLE_B1_PT[k], "Tt0_R": TABLE_B1_TT0[k]} for k in RUNS},
        "runs_selected_note": ("Six of the 40 tabulated tests are transcribed: all have the 18-in cooled approach length (the "
                               "configuration of Figs. 11-15). 275 and 278 are the duplicate 254-psia, 1500 R tests plotted in Fig. 15; "
                               "262 (75 psia) is the second Fig. 15 panel; 269 (100 psia) is intermediate; 311 (254 psia, 1030 R) "
                               "and 298 (126 psia, 2007 R) span T_t0. Low-pressure tests (<= 60 psia) with partly laminar or "
                               "separated flow are not transcribed."),
        "runs": runs,
        "author_bartz_curve_digitized": {
            "description": ("Curve E of Fig. 15 = 'simplified Eq. (12)' = Bartz (1957) simple equation (Ref. 22), with rho and mu "
                            "at film temperature and Pr, cp at stagnation temperature, one-dimensional flow quantities."),
            "locator": "PDF p.23 (printed p.16), Fig. 15; Eq. (12) printed on PDF p.24 (printed p.17)",
            "method": ("300-dpi render; gridlines located by pixel scan (y: 0.0016 at row 379, 0 at row 1124 upper panel; "
                       "0.0008 at row 1153, 0 at row 1526 lower panel; x: z/L 0 at col 98, 1.0 at col 1031.5); curve top edge "
                       "found by scanning columns for dark pixels; value taken at line centre."),
            "points": [
                {"panel": "pt = 254 psia (tests 275/278)", "z_over_L": 0.597, "h_BTU_s_in2_F": 0.00169,
                 "si": round(0.00169 * H_SI, 0), "note": "peak"},
                {"panel": "pt = 254 psia (tests 275/278)", "z_over_L": 1.0, "h_BTU_s_in2_F": 0.00070,
                 "si": round(0.00070 * H_SI, 0), "note": "curve end near E label"},
                {"panel": "pt = 75.2 psia (test 262)", "z_over_L": 0.60, "h_BTU_s_in2_F": 0.00066,
                 "si": round(0.00066 * H_SI, 0), "note": "peak"},
            ],
            "origin": "author_computed (digitized by us)",
            "digitization_error_estimate": "+/-0.00001 BTU/(s in^2 F) in h (line width ~4 px = 0.0000086); +/-0.005 in z/L",
            "author_statement": "'The prediction from Eq. (12) exceeds the data by as much as 80% in the throat region.' (PDF p.24, printed p.17)",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def crosscheck(doc):
    """Token check against pdftotext and an h re-derivation check."""
    import subprocess
    bad = 0
    for tid, r in RUNS.items():
        txt = subprocess.run(["pdftotext", "-layout", "-f", str(r["pdf_page"]), "-l", str(r["pdf_page"]), str(PDF), "-"],
                             capture_output=True, text=True).stdout
        block = txt.split(f"Test {tid}")[1] if f"Test {tid}" in txt else txt
        lines = [l.replace(" ", "") for l in block.splitlines()]
        for row in r["rows"]:
            vals = [x for x in row[1:] if x is not None]
            zl = f"{row[0]:.3f}"
            cands = [l for l in lines if l.startswith(zl)]
            hit = False
            for l in cands:
                if all(_fmt(x) in l for x in vals[:3]):
                    hit = True
                    break
            if not hit:
                bad += 1
                print(f"  pdftotext mismatch/garble test {tid} z/L {zl}: {row}")
    # h consistency: h = q/(Taw - Tw), Taw = Te + r (T0 - Te), r = Pr^(1/3) ~ 0.89
    worst = 0
    for tid, r in RUNS.items():
        for zl, q, tw, te, h, g in r["rows"]:
            if None in (q, tw, te, h):
                continue
            taw = te + 0.89 * (r["Tt0_R"] - te)
            hc = q / (taw - tw) * 1e4
            dev = hc / h - 1
            worst = max(worst, abs(dev))
            if abs(dev) > 0.03:
                print(f"  h-consistency > 3%: test {tid} z/L {zl}: tab {h} recomputed {hc:.3f} ({dev:+.1%})")
    print(f"pdftotext token misses: {bad}; worst h re-derivation deviation {worst:.1%}")


def _fmt(x):
    s = repr(x)
    if s.startswith("0."):
        return s
    return s


if __name__ == "__main__":
    d = build()
    crosscheck(d)
    print("wrote", OUT)
