"""Build tests/experiments/validation/nasa_hotfire/data/meyer_tm106985.json.

Values below were read from the 300 dpi page renders (pdftoppm -r 300 -gray)
with an affine axis calibration fitted to the printed tick marks, connected-
component / ring-filter marker detection, and visual overlay checks (scratch
scripts digi.py, skewticks.py, f910.py, f8cross.py in this folder).
"""
import hashlib, json, pathlib

REPO = pathlib.Path("/home/ibrahimshahid1/Documents/Github/RaoRocketSim")
PDF = REPO / "src/lrekit/data/raw/ntrs_19950024435/source.pdf"
OUT = REPO / "tests/experiments/validation/nasa_hotfire/data/meyer_tm106985.json"
sha = hashlib.sha256(PDF.read_bytes()).hexdigest()


def V(value, printed_units, si, si_units, origin, locator, unc=None, note=None):
    d = {"value": value, "printed_units": printed_units, "si": si,
         "si_units": si_units, "origin": origin, "locator": locator,
         "uncertainty": unc}
    if note:
        d["note"] = note
    return d


CM = 1e-2
# ---------------------------------------------------------------- Figure 4
# RDG 169, TS1.  x digitized (cm); y read on the left axis (K).  hx is
# read on the same frame: hx[MW/m2/K] = 0.03 * (y_left - 300) / 200
# (right axis 0..0.03 spans the same frame as 300..500 K; verified by
# mapping the right-axis tick pixels through the left calibration:
# 0.03->500.03, 0.02->433.30, 0.01->366.45, 0->299.61).
f4_tw = [(0.97, 352.7), (2.60, 396.9), (5.07, 410.4), (10.15, 420.8), (15.17, 428.7),
         (20.33, 431.7), (25.38, 437.4), (30.34, 440.1), (35.55, 442.3), (40.63, 406.7),
         (42.18, 380.4)]
f4_tb100 = [(1.02, 388.8), (2.60, 390.7), (5.10, 393.6), (10.15, 399.6), (15.19, 405.5),
            (20.33, 411.5), (25.37, 417.4), (30.35, 423.3), (35.55, 429.6), (40.62, 435.4),
            (42.21, 438.5)]
f4_hy = [(1.07, 405.7), (2.58, 359.3), (5.08, 353.3), (10.14, 351.1), (15.20, 350.1),
         (20.30, 351.3), (25.37, 351.6), (30.34, 352.8), (35.53, 355.2), (40.62, 392.9),
         (42.21, 482.3)]
nominal_ts1 = [0.78, 2.54, 5.08, 10.16, 15.24, 20.32, 25.40, 30.48, 35.56, 40.64, 42.42]
ts1_stations = []
for i in range(11):
    x = round((f4_tw[i][0] + f4_tb100[i][0] + f4_hy[i][0]) / 3, 2)
    hx = round(0.03 * (f4_hy[i][1] - 300.0) / 200.0, 5)
    loc = "PDF p.11 (printed p.9), Figure 4, RDG 169"
    ts1_stations.append({
        "station_index": i,
        "x_digitized_cm": x,
        "x_nominal_from_fig2_cm": nominal_ts1[i],
        "region": ("bus_end_effect" if i in (0, 1, 9, 10) else "central"),
        "Tw_outside": V(f4_tw[i][1], "K", f4_tw[i][1], "K", "measured", loc + ", open circles 'Tw'",
                        {"digitization_K": 1.0},
                        "Outside surface temperature (axis 'Outside Wall Temperature, K'); author corrected for "
                        "thermocouple voltage pickup (p.3-4). Thermocouple uncertainty not stated."),
        "Tb": V(round(f4_tb100[i][1] - 100.0, 1), "K (plotted as Tb + 100 K)", round(f4_tb100[i][1] - 100.0, 1), "K",
                "author_computed", loc + ", open squares 'Tb + 100 K'", {"digitization_K": 1.0},
                "Bulk temperature calculated from local heat input and GASP properties (p.4), not measured "
                "at the station. Plotted offset +100 K removed."),
        "h_x": V(hx, "MW/m^2/K", round(hx * 1e6, 1), "W/m^2/K", "derived_by_author",
                 loc + ", filled triangles 'h_x' (right axis)",
                 {"digitization_MW_m2K": 0.00025},
                 "Experimental coefficient from inside-wall temperature (1-D conduction with T-dependent k and "
                 "resistivity, iterative; p.3-4), local heat generation and computed Tb. Digitization error "
                 "includes ~0.0002 for bbox-centre vs triangle-centroid ambiguity."),
    })

# ---------------------------------------------------------------- Figure 7
# Nu_exp / Nu_calc (modified Taylor, Tw/Tb exponent -0.3), TS1, all stations
# of the twenty tests.  Clusters cannot be resolved into individual tests;
# the range of marker centres (envelope minus half marker height 0.045) is
# recorded.  Dashed reference lines digitize at 0.895 and 1.096 (+-10%).
f7 = [
    (1.2, 1.80, 2.17, "bus_end_effect"), (2.41, 1.13, 1.27, "bus_end_effect"),
    (5.08, 1.00, 1.10, "central"), (10.01, 0.97, 1.06, "central"),
    (15.30, 0.96, 1.03, "central"), (20.33, 0.98, 1.04, "central"),
    (25.26, 0.97, 1.06, "central"), (30.44, 1.00, 1.06, "central"),
    (35.55, 1.02, 1.10, "central"), (40.66, 1.28, 2.08, "bus_end_effect"),
    (42.3, 2.0, 2.65, "bus_end_effect"),
]
fig7 = [{"x_cm": x, "region": reg,
         "ratio_min": V(lo, "-", lo, "-", "derived_by_author", "PDF p.13 (printed p.11), Figure 7",
                        {"digitization": 0.02}),
         "ratio_max": V(hi, "-", hi, "-", "derived_by_author", "PDF p.13 (printed p.11), Figure 7",
                        {"digitization": 0.02})}
        for x, lo, hi, reg in f7]

# ---------------------------------------------------------------- Figure 8
loc8 = "PDF p.13 (printed p.11), Figure 8, RDG 285"
f8_concave = [(0.82, 621.4), (5.74, 643.0), (10.94, 634.1), (13.76, 615.8), (16.64, 606.6), (19.50, 607.0)]
f8_convex = [(5.74, 612.3), (11.55, 649.6), (14.06, 682.8), (16.64, 686.4), (19.20, 680.3)]
f8_bulk_x = [0.81, 5.74, 10.96, 13.71, 16.55, 19.33, 22.23, 24.23]
fig8 = {
    "concave_Tw_outside": [{"x_cm": x, "T": V(t, "K", t, "K", "measured", loc8 + ", open triangles 'Concave Wall'",
                                              {"digitization_K": 1.5})} for x, t in f8_concave],
    "convex_Tw_outside": [{"x_cm": x, "T": V(t, "K", t, "K", "measured", loc8 + ", open circles 'Convex Wall'",
                                             {"digitization_K": 1.0})} for x, t in f8_convex],
    "bulk_line_Tb_plus_325": {
        "form": "Tb + 325 K = a + b*x  (x in cm)", "a_K": 596.1, "b_K_per_cm": 4.300,
        "Tb_of_x": "Tb = 271.1 + 4.300*x  [K, x in cm]",
        "cross_marker_x_cm": f8_bulk_x,
        "origin": "author_computed", "locator": loc8 + ", 'Bulk Temperature + 325 K' line with x markers",
        "uncertainty": {"digitization_K": 2.0},
        "note": "Straight line fitted by us to 197 clean columns of the printed line; the x markers sit on the "
                "line within ~2 K. Bulk temperature is computed by the author from local heat input (p.4)."},
    "curvature_annotation_cm": {"start": 10.94, "end": 23.1, "origin": "author annotation",
                                "locator": loc8 + ", '<- CURVATURE ->' arrow"},
    "note": "Fig 8 wall temperatures are surface (outside) values; y-axis 'Surface Temperature, K'. "
            "Fig 10 has a convex point at 21.69 cm with no matching Fig 8 convex temperature.",
}

# ---------------------------------------------------------------- Figure 9
loc9 = "PDF p.14 (printed p.12), Figure 9"
f9 = [(5.72, 0.89, 0.98, [0.939], "straight"), (10.93, 0.99, 1.08, [1.033], "curve_entrance"),
      (13.78, 0.90, 1.04, [0.901, 0.964, 1.043], "in_bend"), (16.64, 1.00, 1.14, [0.998, 1.067, 1.140], "in_bend"),
      (19.46, 1.03, 1.19, [1.036, 1.116, 1.192], "in_bend")]
fig9 = [{"x_cm": x, "region": reg,
         "ratio_min": V(lo, "-", lo, "-", "derived_by_author", loc9, {"digitization": 0.02}),
         "ratio_max": V(hi, "-", hi, "-", "derived_by_author", loc9, {"digitization": 0.02}),
         "resolved_marker_centres": rc}
        for x, lo, hi, rc, reg in f9]

# ---------------------------------------------------------------- Figure 10
loc10 = "PDF p.14 (printed p.12), Figure 10, RDG 285"
IN = 2.54
f10_concave = [(0.327, 0.973), (2.239, 0.947), (4.275, 1.039), (5.411, 1.170), (6.555, 1.285), (7.669, 1.353)]
f10_convex = [(2.238, 1.064), (4.531, 0.987), (5.527, 0.904), (6.547, 0.918), (7.543, 0.967), (8.541, 0.914)]


def f10pt(xin, psi, wall):
    return {"x": V(xin, "in", round(xin * IN, 2), "cm", "measured", loc10, {"digitization_in": 0.02}),
            "psi_c": V(psi, "-", psi, "-", "derived_by_author", loc10 + (", open circles" if wall == "concave"
                                                                          else ", filled circles"),
                       {"digitization": 0.006},
                       "psi_c = Nu_x / Nu_calc, Nu_calc = 0.023 Re_b^0.8 Pr_b^0.4 (Tw/Tb)^-0.3 (straight-tube "
                       "modified Taylor fit from TS1); experimental curvature factor.")}


fig10 = {
    "concave": [f10pt(x, p, "concave") for x, p in f10_concave],
    "convex": [f10pt(x, p, "convex") for x, p in f10_convex],
    "taylor_step": {
        "concave_level": V(1.205, "-", 1.205, "-", "author_computed", loc10 + ", solid 'TAYLOR' line", {"digitization": 0.003}),
        "convex_level": V(0.830, "-", 0.830, "-", "author_computed", loc10 + ", solid 'TAYLOR' line", {"digitization": 0.003}),
        "concave_extent": V([4.30, 8.79], "in", [10.92, 22.33], "cm", "author_computed", loc10, {"digitization_in": 0.02}),
        "convex_extent": V([4.54, 8.55], "in", [11.53, 21.72], "cm", "author_computed", loc10, {"digitization_in": 0.02}),
        "note": "Concave extent 11.40 cm and convex 10.19 cm match (Rc +- 0.635 cm)*pi/4 = 11.26 / 10.26 cm, "
                "i.e. the 1.27 cm side lies in the bend plane and concave/convex are the 0.127 cm short walls "
                "(derived_by_us check). Kumakawa and Niino curves present but not digitized."},
}

data = {
    "header": {
        "source_id": "ntrs_19950024435",
        "citation": "Meyer, M. L., 'Electrically Heated Tube Investigation of Cooling Channel Geometry Effects', "
                    "NASA TM-106985 / AIAA-95-2500, June 1995 (31st Joint Propulsion Conference).",
        "file": "src/lrekit/data/raw/ntrs_19950024435/source.pdf",
        "sha256": sha,
        "pages": 16,
        "page_convention": "PDF page index (1-based) with the printed page number in parentheses; PDF p.3 = printed p.1.",
        "reviewer": "claude-agent-t2cool 2026-12-05",
        "review_state": "TRANSCRIBED_AGENT_REVIEWED_NOT_OWNER_REVIEWED",
        "linear_issue": "IBR-32 (ladder rung T2, coolant side)",
        "origin_vocabulary": {
            "measured": "instrument reading as plotted/tabulated by the author",
            "author_computed": "computed by the author from measurements (e.g. bulk T from heat input)",
            "derived_by_author": "experimental quantity reduced by the author through a model (h, Nu, ratios)",
            "derived_by_us": "computed here from transcribed values; method in 'derived_by_us' block",
        },
        "digitization_method": (
            "Pages rendered with pdftoppm -r 300 -gray (scan is 300 dpi CCITT). Axis frames are rotated 0.4-1.1 deg; "
            "an affine pixel->data map was least-squares fitted to the printed tick marks of each figure "
            "(max tick residual: Fig4 1.9 px, Fig7 1.6 px, Fig8 1.5 px, Fig9 2.1 px, Fig10 1.5 px). Marker centres "
            "from connected-component bounding boxes (isolated markers) or a ring/disc correlation filter "
            "(overlapping circles, Figs 8-10); every set overlaid on the page and checked visually. Triangle "
            "centres are bounding-box centres (centroid would be ~4.5 px lower). Overlapping clusters (Figs 7, 9) "
            "are recorded as centre ranges, not individual tests."),
        "stated_uncertainty": {
            "heat_balance": V("+-3% most tests, up to +-10% a few", "%", None, None, "measured",
                              "PDF p.6 (printed p.4), Analysis Procedure",
                              None, "Electrical power vs coolant enthalpy gain; larger values attributed to exit mixer "
                                    "thermal lag, not heat loss."),
            "temperature": None, "flow_rate": None, "pressure": None, "h_or_Nu": None,
            "note": "No instrument uncertainty for temperature, flow, pressure or h/Nu is stated. The author states "
                    "the 1-D wall-conduction reduction gives TS5 coefficients 'slightly high' (p.4) and that "
                    "short walls ran ~100 K hotter than long walls in the straight entrance region."},
    },
    "facility_and_method": {
        "coolant": "gaseous nitrogen (all data)", "locator": "PDF p.3/p.5/p.8 (printed p.1/3/6)",
        "heating": "resistive, DC supply through brazed copper busses; symmetric heating",
        "flow_measurement": "two venturis in series in run-tank dip tube (values not reported)",
        "bulk_states": "mixing chambers before and after test section (values not reported)",
        "data_record": "steady state, usually 10 samples at 1 s",
        "reduction": ("Thermocouple voltage-pickup correction (polarity reversal), inside wall temperature via "
                      "iterative 1-D conduction with T-dependent conductivity and resistivity, local heat "
                      "generation from measurements, bulk T from local heat input + GASP; h and bulk-property Nu. "
                      "TS5: corner heat split equally between adjacent walls (higher effective generation on short walls)."),
        "author_models": {
            "Table1_DittusBoelter": "Nu = 0.023 Re_b^0.8 Pr_b^0.4",
            "Table1_Taylor": "Nu = 0.023 Re_b^0.8 Pr_b^0.8 (Tw/Tb)^-(0.57 - 1.59/(X/D))  [Pr exponent printed 0.8 in "
                             "Table 1 (p.9), 0.4 in Fig 5 (p.12)]",
            "Table1_SiederTate": "Nu = 0.027 Re_b^0.8 Pr_b^0.8 (mu_b/mu_w)^0.14  [Pr exponent printed 0.8 in Table 1]",
            "modified_Taylor_fit": "Nu = 0.023 Re_b^0.8 Pr_b^0.4 (Tw/Tb)^-0.3 (regressed exponent, p.5, Figs 6, 7, 10)",
            "Taylor_curvature_factor": "psi_c = [Re (r_h/R_c)^2]^(+-0.05), + concave, - convex (p.2, Fig 9)",
            "locator": "PDF p.4 (printed p.2) theory; PDF p.9 (printed p.7) Table 1",
        },
        "tests_reduced": {"TS1": 20, "TS5_fig9": 5, "locator": "PDF p.7 (printed p.5)"},
    },
    "geometry": {
        "TS1": {
            "material": V("SS 304", None, None, None, "measured", "PDF p.9 (printed p.7), Table 2"),
            "inside_diameter": V(0.564, "cm", 0.564 * CM, "m", "measured", "Table 2"),
            "outside_diameter": V(0.635, "cm", 0.635 * CM, "m", "measured", "Table 2"),
            "wall_thickness": V(0.0355, "cm", 0.0355 * CM, "m", "derived_by_us", "Table 2 (OD-ID)/2"),
            "hydraulic_diameter": V(0.564, "cm", 0.564 * CM, "m", "derived_by_us", "Table 2 (circular)"),
            "aspect_ratio": V(1, "-", 1, "-", "derived_by_us", "Table 2 (circular)"),
            "heated_length": V(43.2, "cm", 0.432, "m", "measured", "Table 2; '43 cm heated section' p.6"),
            "unheated_entrance_length": V(15.2, "cm", 0.152, "m", "measured", "PDF p.10 (printed p.8), Figure 2"),
            "curvature": "none (straight)",
            "thermocouple_stations_nominal_cm": V(nominal_ts1, "cm", [round(v * CM, 5) for v in nominal_ts1], "m",
                                                  "derived_by_us", "Figure 2 spacing (0.78, 2.54, 5.08 cm marks)",
                                                  None, "Position datum ambiguous: Fig 2 '0.78 cm' marks next to each "
                                                        "bus; Fig 4 plots end stations at ~1.0 and ~42.2 cm."),
            "pressure_taps": "present (Fig 2 'PT'), no pressure data reported",
            "roughness": None, "roughness_note": "not stated",
        },
        "TS5": {
            "material": V("Inconel 718", None, None, None, "measured", "Table 2"),
            "inside_dimensions": V([0.127, 1.270], "cm", [0.127 * CM, 1.270 * CM], "m", "measured", "Table 2"),
            "outside_dimensions": V([0.381, 1.537], "cm", [0.381 * CM, 1.537 * CM], "m", "measured", "Table 2"),
            "wall_thickness": V(0.127, "cm", 0.127 * CM, "m", "measured", "PDF p.6 (printed p.4)",
                                None, "Table 2 implies 0.127 cm on the long walls and 0.1335 cm on the short walls."),
            "aspect_ratio": V(10, "-", 10, "-", "measured", "PDF p.5 (printed p.3); Table 2"),
            "hydraulic_diameter": V(0.2309, "cm", 0.2309 * CM, "m", "derived_by_us", "4A/P from Table 2 inside dims"),
            "heated_length": V(25.4, "cm", 0.254, "m", "measured", "Table 2"),
            "bend_angle": V(45, "deg", 0.7854, "rad", "measured", "Table 2; Figure 3"),
            "bend_mean_radius": V(13.7, "cm", 0.137, "m", "measured", "Table 2; Figure 3 'Rc = 137 mm'"),
            "Rc_over_Rh": V(120, "-", 120, "-", "measured", "PDF p.5 (printed p.3)", None,
                            "Consistent with R_h = D_h/2 (13.7/0.1155 = 118.7), not D_h/4 (237)."),
            "bend_plane": "plane of the larger (1.27 cm) dimension (p.3); concave/convex walls are the short walls",
            "bend_start": V("50 hydraulic diameters downstream of first copper bus", "D_h", 0.115, "m",
                            "measured", "PDF p.5 (printed p.3)", None,
                            "50 x 0.2309 = 11.5 cm; Fig 3 shows 115 mm; Fig 8 text '~Xi = 11 cm'; Fig 10 step "
                            "starts 10.92 cm (concave) / 11.53 cm (convex)."),
            "figure3_dimensions_mm": {"260": "upstream length (inferred: flange to first bus)",
                                      "115": "first bus to curve start", "29": "unlabelled, near exit bus",
                                      "86": "unlabelled, exit bus", "locator": "PDF p.11 (printed p.9), Figure 3"},
            "bend_exit_note": "Curve exit falls within copper-bus end effects; no post-bend recovery data (p.7).",
            "roughness": None, "roughness_note": "not stated (machined channel, EB-welded fourth side)",
        },
    },
    "operating_conditions": {
        "per_run": None,
        "per_run_note": "Mass flow, inlet pressure, heat flux and power are NOT published per run. Only ranges "
                        "(Table 3) and two reading numbers (RDG 169, RDG 285).",
        "table3_ranges": {
            "locator": "PDF p.9 (printed p.7), Table 3",
            "TS1": {"Re_b": [400000, 1500000], "Tw_over_Tb": [1, 2], "back_pressure_MPa": [2.1, 4.8, 8.3],
                    "inlet_T_K": "~280", "avg_heat_flux_MW_m2": [0.30, 0.84, 1.70]},
            "TS5": {"Re_b": [250000, 900000], "Tw_over_Tb": [1, 2], "back_pressure_MPa": [2.1, 4.5, 6.9],
                    "inlet_T_K": "~280", "avg_heat_flux_MW_m2": [0.34, 0.74, 1.31]},
            "origin": "measured (ranges)",
        },
        "abstract": "q'' up to 1.7 MW/m^2; inlet T 280 K (500 R); inlet pressure up to 1.0e7 N/m^2 (1500 psia) "
                    "(PDF p.3 and p.15).",
    },
    "observables": {
        "TS1_RDG169_fig4": ts1_stations,
        "TS1_all20_fig7_ratio_to_modified_Taylor": fig7,
        "TS1_fig5_fig6": "Nu_calc vs Nu_exp scatter (Taylor; modified Taylor), Nu_exp 500-1800, central stations "
                         "5-35 cm. Not digitized point-by-point; author: Taylor 'consistently higher ... within 20%' "
                         "(p.7), modified Taylor within +-10% (Fig 6). PDF p.12 (printed p.10).",
        "TS5_RDG285_fig8": fig8,
        "TS5_fig9_concave_ratio_to_modTaylor_times_Taylor_factor": fig9,
        "TS5_RDG285_fig10_curvature_factor": fig10,
        "pressure_drop": None,
        "pressure_drop_note": "No pressure-drop or friction data are reported for either test section.",
    },
    "derived_by_us": {
        "RDG285_Re_from_Taylor_level": {
            "method": "Taylor level psi_T = [Re (r_h/R_c)^2]^(+-0.05) inverted: Re (r_h/R_c)^2 = 1.205^20 = 41.7 "
                      "(concave), 0.830^-20 = 41.6 (convex); Re = 41.6 * 120^2.",
            "Re": 5.99e5, "uncertainty_rel": 0.06, "origin": "derived_by_us"},
        "see_also": "tests/experiments/validation/nasa_hotfire/t2_cool_compare.py for G, q'' and wall-correction "
                    "back-outs (results JSON).",
    },
    "ambiguities": [
        "Table 1 prints Pr^0.8 for Taylor and Sieder-Tate; Fig 5 prints Pr^0.4 for Taylor; Sieder-Tate is usually "
        "Pr^(1/3). The Table 1 forms are not used in the comparison.",
        "Per-run flow, pressure and power are absent; RDG 169 and RDG 285 pressures are unknown (one of the Table 3 "
        "back-pressure levels).",
        "Fig 4 / Fig 8 wall temperatures are outside surface values; correlations need the inside wall.",
        "Fig 10 shows a convex point at 21.69 cm that has no Fig 8 temperature.",
        "Fig 8 'CURVATURE' arrow runs 10.94-23.1 cm, longer than the 10.76 cm mean arc; Fig 10 Taylor steps give "
        "10.92-22.33 (concave) and 11.53-21.72 (convex).",
        "Station datum (bus face vs bus centre) for x is not stated.",
        "Fig 9 'five tests' show at most three resolvable markers per station (overlap).",
        "Fig 9 at 10.93 cm (ratio ~1.03) is consistent with the curvature factor not applied at that station.",
    ],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, indent=1) + "\n")
print("wrote", OUT, "sha", sha[:12])
