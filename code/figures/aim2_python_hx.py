"""Heat-exchanger results of Chapter 3 from the Python water-block runs, same heat on the three designs.

Sweep W13 of scr-heat-replica (results/waterblock_research_2026-10-27): heat on the module footprint,
annulus 7-13 mm, module plane cooled by the air, temperature marched with the flow where it is unsteady.
Each case gives R and c_air of  T_face - T_inlet = R P + c_air (T_ambient - T_inlet).  The 36 operating
points are the grid of the COMSOL sweep (flow, inlet, ambient 10 and 35 C), with the same 10 and 15.5 W on
all three designs in place of the two fluxes.  W3 (same set-up, mean flow) gives what W13 does not store:
hottest aluminium, peak of the heated face, heat balance.

Run:  python code/figures/aim2_python_hx.py [--store]    (--store re-copies the tables from the replica)
Writes tables to figures/aim2/sources/data/python/hx/ and heat-exchanger-performance.png.
Do not run aim2_model_figures.py afterwards: it would overwrite the figure with the COMSOL one.
"""
import os
import shutil
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from provenance import FIG, SOURCES, record  # noqa: E402

HX = SOURCES / "data" / "python" / "hx"
RES = Path(os.environ.get("HX_SWEEP_RESULTS", FIG.parents[1] / "code" / "ch3-heat-replica" / "results"
                           / "waterblock_research_2026-10-27"))
FILES = {"sweep_W13.csv": "tables/sweep_W13.csv", "cases_W9_W15.csv": "tables/cases.csv",
         "w13_equal_pumping.csv": "summary/w13_equal_pumping.csv", "corrected_W3.csv": "w1_w8/corrected_W3.csv",
         "cases_W1_W8.csv": "w1_w8/cases.csv"}
if "--store" in sys.argv:
    HX.mkdir(parents=True, exist_ok=True)
    for dst, src in FILES.items():
        shutil.copy2(RES / src, HX / dst)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
DES_C = {"v1": "#2b4c7e", "v2": "#d9822b", "v3": "#5a9e6f"}
DES_M = {"v1": "o", "v2": "s", "v3": "^"}
FLOWS, INLETS, AMB, LOADS = (0.10, 0.25, 0.50), (4.0, 10.0, 20.0), (10.0, 35.0), (10.0, 15.5)

w = pd.read_csv(HX / "sweep_W13.csv")
w = w[(w.coolant == "water") & w.flow_L_min.isin(FLOWS) & w.inlet_C.isin(INLETS)]
assert len(w) == 27 and w.valid.all()
rows = []
for r in w.itertuples():
    for a in AMB:
        for p in LOADS:
            rise = r.R_C_per_W * p + r.c_air * (a - r.inlet_C)
            rows.append(dict(design=r.design, flow_L_min=r.flow_L_min, inlet_C=r.inlet_C, ambient_C=a, power_W=p,
                             state=r.state, rise_from=r.rise_from, R_C_per_W=r.R_C_per_W, rise_C=rise,
                             face_C=r.inlet_C + rise, pressure_drop_kPa=r.pressure_drop_kPa))
d = pd.DataFrame(rows)
d.to_csv(HX / "hx_36points.csv", index=False)

out = []
for g, s in d.groupby("design"):
    y, tot = s.face_C, ((s.face_C - s.face_C.mean()) ** 2).sum()
    share = {k: 100 * sum(len(q) * (q.face_C.mean() - y.mean()) ** 2 for _, q in s.groupby(k)) / tot
             for k in ("inlet_C", "flow_L_min", "power_W", "ambient_C")}
    out.append(dict(design=g, rise_min=s.rise_C.min(), rise_max=s.rise_C.max(), rise_10W_min=s[s.power_W == 10].rise_C.min(),
                    rise_10W_max=s[s.power_W == 10].rise_C.max(), face_max=s.face_C.max(), margin_43=43 - s.face_C.max(),
                    **{"R_%.2f" % q: s[s.flow_L_min == q].R_C_per_W.mean() for q in FLOWS},
                    **{"Rmin_%.2f" % q: s[s.flow_L_min == q].R_C_per_W.min() for q in FLOWS},
                    **{"Rmax_%.2f" % q: s[s.flow_L_min == q].R_C_per_W.max() for q in FLOWS},
                    **{"dp_min_%.2f" % q: s[s.flow_L_min == q].pressure_drop_kPa.min() for q in FLOWS},
                    **{"dp_max_%.2f" % q: s[s.flow_L_min == q].pressure_drop_kPa.max() for q in FLOWS},
                    **{"share_" + k: v for k, v in share.items()}))
sm = pd.DataFrame(out)
sm.to_csv(HX / "hx_summary.csv", index=False)
print(sm.T.round(3).to_string())
print(w.groupby(["design", "state"]).size())
print("ratio to v1, same flow and inlet")
p = w.pivot_table(index=["flow_L_min", "inlet_C"], columns="design", values="R_C_per_W")
print((p.div(p.v1, axis=0)).agg(["min", "max"]).round(2))
q = w.pivot_table(index=["flow_L_min", "inlet_C"], columns="design", values="pressure_drop_kPa")
print((q.div(q.v1, axis=0)).agg(["min", "max"]).round(1))
print("superposition", w[["superposition_check_22C", "superposition_check_35C"]].abs().max().to_dict())
c = pd.read_csv(HX / "cases_W9_W15.csv")
c = c[c.case.isin(w.case)]
print("fluctuation", c.groupby("design").fluctuation_of_pressure_drop.agg(["min", "max"]))

t = pd.read_csv(HX / "corrected_W3.csv")
print(t.groupby("design")[["hottest_aluminium_C"]].max())
t15 = t[t.power_W == 15.5]
print("peak of the face above inlet, 15.5 W, by flow\n", t15.groupby(["design", "flow_L_min"]).heated_face_max_above_inlet.max().unstack())
w3 = pd.read_csv(HX / "cases_W1_W8.csv")
w3 = w3[w3.block == "W3"]
print("W3 heat balance, percent", (100 * w3.heat_balance_error_W.abs() / w3.heat_in_W).agg(["mean", "max"]).to_dict())
print(pd.read_csv(HX / "w13_equal_pumping.csv").query("coolant=='water' and inlet_C==4"))

# the 43 C limit is checked against the peak of the whole heat exchanger: the larger of the peak of the heated
# face and the hottest aluminium (in v3 the face is partly coolant, so the two differ); only W3 stored them
pk = t[t.power_W.isin(LOADS) & t.ambient_C.isin(AMB) & t.flow_L_min.isin(FLOWS) & t.inlet_C.isin(INLETS)].copy()
pk["face_peak_C"] = pk.inlet_C + pk.heated_face_max_above_inlet
pk["peak_C"] = pk[["face_peak_C", "hottest_aluminium_C"]].max(axis=1)
print("points where the hottest aluminium exceeds the face peak:", int((pk.hottest_aluminium_C > pk.face_peak_C + 1e-3).sum()))
pk.to_csv(HX / "hx_36points_peak.csv", index=False)
print(pk.groupby("design").peak_C.max())

# 2026-12-09 (post-defense change 3): the figure shows the heated face AVERAGED over the face, as in the
# defense deck (deck_hx_face.py). The single hottest node (pk above) stays the check against the 43 C limit in the
# text: in v3 it rises 3.9-5.3x as far above the inlet as the face average, where the face touches the coolant, in
# unsteady flow on meshes that do not resolve the wall layers, so it is an upper estimate (open point O-C3-9).
# All 36 points per design; colour = flow, filled = 15.5 W, open = 10 W, square = room 10 C, circle = room 35 C,
# small sideways offsets so that no point hides another (before, room-temperature pairs overlapped).
from matplotlib.lines import Line2D  # noqa: E402
FC = {0.10: "#c0392b", 0.25: "#d9822b", 0.50: "#2b4c7e"}
OFF = {0.10: -1.6, 0.25: 0.0, 0.50: 1.6}
AOFF, AMK = {10.0: -0.35, 35.0: 0.35}, {10.0: "s", 35.0: "o"}
assert d.groupby("design").size().eq(36).all()
fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.6), sharey=True, constrained_layout=True)
for ax, v in zip(axs, ("v1", "v2", "v3")):
    s = d[d.design == v]
    for r in s.itertuples():
        filled = r.power_W == 15.5
        ax.scatter(r.inlet_C + OFF[r.flow_L_min] + AOFF[r.ambient_C], r.face_C, s=20, marker=AMK[r.ambient_C],
                   color=FC[r.flow_L_min] if filled else "white", edgecolors=FC[r.flow_L_min], linewidths=1.0,
                   zorder=3)
    ax.axhline(43, color="#922b21", lw=1.2)
    ax.set_ylim(0, 47)
    ax.set_xlim(0, 25)
    ax.set_xticks(list(INLETS))
    ax.set_title(f"{v}  (max {s.face_C.max():.1f} °C)", fontsize=10)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
axs[0].set_ylabel("TEC hot side, averaged\nover the face (°C)")
axs[1].set_xlabel("Coolant inlet temperature (°C)")
axs[0].text(0.6, 44, "43 °C limit, IEC 60601-1", color="#922b21", fontsize=8.5, va="bottom")
h = [Line2D([], [], ls="", marker="o", color=FC[f], ms=6, label=f"{f:.2f} L/min") for f in FC]
h += [Line2D([], [], ls="", marker="o", mfc="k", mec="k", ms=6, label="15.5 W"),
      Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=6, label="10 W"),
      Line2D([], [], ls="", marker="s", mfc="white", mec="k", ms=6, label="room 10 °C"),
      Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=6, label="room 35 °C")]
blank = Line2D([], [], ls="", label=" ")
h = [h[0], h[3], h[1], h[4], h[2], blank, h[5], h[6]]
fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
print("face average max", d.groupby("design").face_C.max().round(2).to_dict())
dst = FIG / "heat-exchanger-performance.png"
fig.savefig(dst, bbox_inches="tight", facecolor="white")
plt.close(fig)
record(__file__, [dst], sorted(HX / f for f in FILES) + [HX / "hx_36points.csv", HX / "hx_summary.csv"],
       origins={"python": "scr-heat-replica results/waterblock_research_2026-10-27, code 735b4f3, results ef68008"},
       notes="Same heat on the three heat exchangers: sweep W13 (water) with the superposition of each case; W3 for hottest aluminium and heat balance. Since 2026-12-09 the figure plots the face-AVERAGE temperature (hx_36points.csv, as the defense deck); the hottest node (hx_36points_peak.csv) is the 43 C check in the text.")
