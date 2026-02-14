# app.py
# Dash app: click country on choropleth -> highlight border + show 3D PCA (logP, logA, logV)
# Map layout mimics your Matplotlib: missing countries whitesmoke + borders only for data + horizontal colorbar below map

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, no_update
from functools import lru_cache

# =========================================================
# 0) Paths
# =========================================================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EXCEL = os.path.join(DATA_DIR, "UCDB_indicators.xlsx")

# =========================================================
# 1) Parameters / Columns
# =========================================================
AREA_TH = 100
MINN = 10

ISO_COL  = "ISO_A3"
AREA_COL = "UC_area"
POP_COL  = "2025_P"
A_COL    = "2025_A_residential"
V_COL    = "2025_V_residential"
NAME_COL = "Country_name"   # optional

# ---- map style (close to your Matplotlib) ----
MAP = dict(
    cmap="Blues",
    missing_color="whitesmoke",
    edgecolor_data="rgba(0,0,0,0.20)",
    linewidth_data=0.8,
    highlight_edgecolor="black",
    highlight_lw=3.0,
    clip_lo=2,
    clip_hi=98,
    gamma=0.65,
)

CBAR = dict(
    ticks=[0, 0.05, 0.10, 0.15, 0.20, 0.25],
    font="Arial",
    fs_tick=8,
    fs_label=10,
    label="β_h",
    shrink=0.90,          # like your shrink=0.9
)

# =========================================================
# 2) Load Excel + Filter
# =========================================================
if not os.path.exists(EXCEL):
    raise FileNotFoundError(f"[ERROR] Excel not found: {EXCEL}")

df = pd.read_excel(EXCEL)

need = [ISO_COL, AREA_COL, POP_COL, A_COL, V_COL]
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError(f"[ERROR] Missing columns in UCDB_indicators.xlsx: {missing}")

df[ISO_COL] = df[ISO_COL].astype(str).str.strip().str.upper()
if NAME_COL in df.columns:
    df[NAME_COL] = df[NAME_COL].astype(str).str.strip()

df = df[
    df[ISO_COL].notna() &
    np.isfinite(df[AREA_COL]) & (df[AREA_COL] >= AREA_TH) &
    np.isfinite(df[POP_COL]) & (df[POP_COL] > 0) &
    np.isfinite(df[A_COL]) & (df[A_COL] > 0) &
    np.isfinite(df[V_COL]) & (df[V_COL] > 0)
].copy()

# =========================================================
# 3) PCA helpers (cov-eig PC1 in log space, matching your beta logic)
# =========================================================
def pc1_from_logPAV(logP, logA, logV):
    X = np.column_stack([logP, logA, logV])
    C = np.cov(X.T, bias=False)
    eigvals, eigvecs = np.linalg.eigh(C)  # ascending
    idx = int(np.argmax(eigvals))
    pc1 = eigvecs[:, idx]

    # Force direction: d(logP) > 0
    if pc1[0] < 0:
        pc1 = -pc1
    if np.isclose(pc1[0], 0.0):
        return None
    return pc1

def beta_h_from_subdf(sub):
    logP = np.log10(sub[POP_COL].to_numpy(float))
    logA = np.log10(sub[A_COL].to_numpy(float))
    logV = np.log10(sub[V_COL].to_numpy(float))
    pc1 = pc1_from_logPAV(logP, logA, logV)
    if pc1 is None:
        return np.nan
    beta_A = float(pc1[1] / pc1[0])
    beta_V = float(pc1[2] / pc1[0])
    return float(beta_V - beta_A)

@lru_cache(maxsize=512)
def country_pca(iso):
    iso = str(iso).strip().upper()
    sub = df[df[ISO_COL] == iso]
    if len(sub) < MINN:
        return None

    logP = np.log10(sub[POP_COL].to_numpy(float))
    logA = np.log10(sub[A_COL].to_numpy(float))
    logV = np.log10(sub[V_COL].to_numpy(float))

    pc1 = pc1_from_logPAV(logP, logA, logV)
    if pc1 is None:
        return None

    X = np.column_stack([logP, logA, logV])
    mean = X.mean(axis=0)
    Xc = X - mean

    scores = Xc @ pc1
    t_min, t_max = float(scores.min()), float(scores.max())
    line = np.vstack([mean + t_min * pc1, mean + t_max * pc1])

    beta_A = float(pc1[1] / pc1[0])
    beta_V = float(pc1[2] / pc1[0])
    beta_h = float(beta_V - beta_A)

    name = iso
    if NAME_COL in sub.columns:
        try:
            name = str(sub[NAME_COL].mode().iat[0])
        except Exception:
            name = iso

    return {
        "iso": iso,
        "name": name,
        "n": int(len(sub)),
        "logP": logP,
        "logA": logA,
        "logV": logV,
        "line": line,
        "beta_A": beta_A,
        "beta_V": beta_V,
        "beta_h": beta_h,
    }

# =========================================================
# 4) Compute beta_h per country (for map)
# =========================================================
rows = []
for iso, sub in df.groupby(ISO_COL):
    if len(sub) < MINN:
        continue
    bh = beta_h_from_subdf(sub)
    if np.isfinite(bh):
        cname = None
        if NAME_COL in sub.columns:
            try:
                cname = str(sub[NAME_COL].mode().iat[0])
            except Exception:
                cname = None
        rows.append({"ISO_A3": iso, "beta_h": float(bh), "n": int(len(sub)), "name": cname})

beta_df = pd.DataFrame(rows).sort_values("beta_h").reset_index(drop=True)
iso_with_data = beta_df["ISO_A3"].tolist()
default_iso = iso_with_data[0] if len(iso_with_data) > 0 else None

print(f"[INFO] data countries: {len(iso_with_data)}")

# =========================================================
# 5) Clip + PowerNorm-like gamma transform (to mimic Matplotlib PowerNorm)
# =========================================================
if len(beta_df) > 0:
    vals = beta_df["beta_h"].to_numpy(float)
    vmin = float(np.nanpercentile(vals, MAP["clip_lo"]))
    vmax = float(np.nanpercentile(vals, MAP["clip_hi"]))
    if np.isclose(vmin, vmax):
        vmin -= 1e-9
        vmax += 1e-9

    clipped = np.clip(vals, vmin, vmax)
    t = (clipped - vmin) / (vmax - vmin)
    z_plot = t ** float(MAP["gamma"])          # 0..1
    beta_df["z_plot"] = z_plot
else:
    vmin, vmax = 0.0, 1.0
    beta_df["z_plot"] = []

# =========================================================
# 6) Figure builders
# =========================================================
def make_map(selected_iso):
    """
    Build a two-row figure:
      row1: choropleth map
      row2: horizontal gradient bar (acts like your Matplotlib colorbar axis)
    """
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.93, 0.07],
        vertical_spacing=0.02,
        specs=[[{"type": "geo"}],
               [{"type": "xy"}]]
    )

    # --- (A) base layer: all countries filled as missing_color, no borders
    # We use Plotly internal geometry by ISO-3; provide a wide list so most countries fill.
    # (You can keep it simple: fill ONLY data countries as base is also okay, but this mimics "missing = whitesmoke".)
    base_locations = iso_with_data  # at least guarantee these exist
    # if you want "almost all countries" filled: add a hard-coded ISO list; but usually landcolor already looks similar.
    # Here we do: landcolor whitesmoke + no borders (closest to your Matplotlib missing fill).
    # So we don't need a base choropleth for every country.

    # --- (B) data layer: only data countries colored, with borders
    if len(beta_df) > 0:
        custom = np.stack(
            [beta_df["n"].to_numpy(int), beta_df["name"].fillna("").to_numpy(str), beta_df["beta_h"].to_numpy(float)],
            axis=1
        )
        fig.add_trace(
            go.Choropleth(
                locations=beta_df["ISO_A3"],
                z=beta_df["z_plot"],              # transformed 0..1
                locationmode="ISO-3",
                colorscale=MAP["cmap"],
                zmin=0.0, zmax=1.0,
                showscale=False,                  # we build our own horizontal bar below
                marker_line_color=MAP["edgecolor_data"],
                marker_line_width=MAP["linewidth_data"],
                customdata=custom,
                hovertemplate=(
                    "ISO: %{location}<br>"
                    "%{customdata[1]}<br>"
                    "β_h: %{customdata[2]:.3f}<br>"
                    "n: %{customdata[0]}<extra></extra>"
                ),
                name="Data"
            ),
            row=1, col=1
        )

    # --- (C) highlight selected country: transparent fill + thick border
    if selected_iso is not None:
        selected_iso = str(selected_iso).strip().upper()
        fig.add_trace(
            go.Choropleth(
                locations=[selected_iso],
                z=[0],
                locationmode="ISO-3",
                colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                showscale=False,
                marker_line_color=MAP["highlight_edgecolor"],
                marker_line_width=MAP["highlight_lw"],
                hoverinfo="skip",
                name="Selected"
            ),
            row=1, col=1
        )

    # --- geo style: mimic your Matplotlib (no coastlines, no global borders, missing = whitesmoke)
    fig.update_geos(
        row=1, col=1,
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showcountries=False,           # important: only data countries show borders (via trace marker_line_width)
        showland=True,
        landcolor=MAP["missing_color"],
        bgcolor="white",
    )

    # --- (D) horizontal gradient bar (row2) like Matplotlib colorbar axis
    # Build gradient x in ORIGINAL beta_h values, but z uses transformed 0..1 so it matches the map.
    x = np.linspace(vmin, vmax, 256)
    if vmax > vmin:
        z = ((x - vmin) / (vmax - vmin)) ** float(MAP["gamma"])
    else:
        z = np.zeros_like(x)

    fig.add_trace(
        go.Heatmap(
            x=x,
            y=[0],
            z=[z],
            colorscale=MAP["cmap"],
            zmin=0.0, zmax=1.0,
            showscale=False,
            hoverinfo="skip"
        ),
        row=2, col=1
    )

    # ticks (use your fixed list, but only keep those within [vmin, vmax])
    tickvals = [t for t in CBAR["ticks"] if (t >= vmin - 1e-12 and t <= vmax + 1e-12)]
    if len(tickvals) == 0:
        tickvals = [vmin, vmax]

    ticktext = [f"{t:g}" for t in tickvals]

    # shrink bar width centered (like your shrink=0.9)
    sh = float(CBAR["shrink"])
    sh = max(0.1, min(1.0, sh))
    pad = (1.0 - sh) / 2.0
    fig.update_xaxes(domain=[pad, 1 - pad], row=2, col=1)

    fig.update_xaxes(
        row=2, col=1,
        side="top",
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        ticks="",
        showgrid=False,
        zeroline=False,
        tickfont=dict(family=CBAR["font"], size=CBAR["fs_tick"]),
        title=dict(text=CBAR["label"], font=dict(family=CBAR["font"], size=CBAR["fs_label"])),
    )
    fig.update_yaxes(
        row=2, col=1,
        visible=False,
        showgrid=False,
        zeroline=False
    )

    fig.update_layout(
        font=dict(family=CBAR["font"]),
        height=820,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig

def make_pca_3d(selected_iso):
    if selected_iso is None:
        fig = go.Figure()
        fig.update_layout(
            title="No country selected",
            height=820,
            margin=dict(l=0, r=0, t=60, b=0),
        )
        return fig

    res = country_pca(selected_iso)
    if res is None:
        fig = go.Figure()
        fig.update_layout(
            title=f"{selected_iso}: insufficient data (n < {MINN})",
            height=820,
            margin=dict(l=0, r=0, t=60, b=0),
        )
        return fig

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=res["logP"], y=res["logA"], z=res["logV"],
        mode="markers",
        marker=dict(size=3),
        name="Cities"
    ))

    line = res["line"]
    fig.add_trace(go.Scatter3d(
        x=line[:, 0], y=line[:, 1], z=line[:, 2],
        mode="lines",
        line=dict(width=6),
        name="PC1"
    ))

    # ✅ title: β_A, β_V, β_h, n (no EVR1)
    fig.update_layout(
        title=(
            f"{res['name']} (ISO={res['iso']})<br>"
            f"β_A={res['beta_A']:.2f} | β_V={res['beta_V']:.2f} | β_h={res['beta_h']:.2f} | n={res['n']}"
        ),
        font=dict(family=CBAR["font"]),
        margin=dict(l=0, r=0, t=70, b=0),
        scene=dict(
            xaxis_title="log P",
            yaxis_title="log A",
            zaxis_title="log V",
        ),
        height=820
    )
    return fig

# =========================================================
# 7) Dash App
# =========================================================
app = Dash(__name__)
server = app.server

app.layout = html.Div(
    style={"display": "flex", "gap": "12px", "padding": "10px"},
    children=[
        html.Div(
            style={"flex": "1.05"},
            children=[
                html.Div(
                    "Click a data country on the map to update the 3D PCA plot:",
                    style={"margin": "4px 0 8px 0"}
                ),
                dcc.Graph(
                    id="map",
                    figure=make_map(default_iso),
                    config={"displayModeBar": True},
                    style={"height": "840px"},
                ),
            ],
        ),
        html.Div(
            style={"flex": "1.0"},
            children=[
                dcc.Graph(
                    id="pca3d",
                    figure=make_pca_3d(default_iso),
                    config={"displayModeBar": True},
                    style={"height": "840px"},
                ),
            ],
        ),
    ],
)

@app.callback(
    Output("map", "figure"),
    Output("pca3d", "figure"),
    Input("map", "clickData"),
)
def update_on_click(clickData):
    if not clickData or "points" not in clickData or len(clickData["points"]) == 0:
        return no_update, no_update

    iso = clickData["points"][0].get("location", None)
    if iso is None:
        return no_update, no_update

    iso = str(iso).strip().upper()
    if iso not in iso_with_data:
        return no_update, no_update

    return make_map(iso), make_pca_3d(iso)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8050"))
    app.run(debug=True, host="0.0.0.0", port=port)
