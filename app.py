import streamlit as st
import pandas as pd
import pydeck as pdk
import numpy as np

st.set_page_config(
    page_title="Demand-Supply Imbalance Forecast",
    layout="wide",
    page_icon="\U0001f5fa\ufe0f",
)

# -- Session state defaults ---------------------------------------------------

if "opacity" not in st.session_state:
    st.session_state.opacity = 80
if "layer_on" not in st.session_state:
    st.session_state.layer_on = True
if "chosen_hour_idx" not in st.session_state:
    st.session_state.chosen_hour_idx = 0

# -- Global CSS ---------------------------------------------------------------

st.markdown(
    """
    <style>
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Desktop: consistent page margins ── */
    .block-container {
        padding-left: 3rem !important;
        padding-right: 3rem !important;
        padding-top: 1.5rem !important;
        max-width: 860px !important;
        margin: 0 auto !important;
    }

    /* ── Shared styles (all breakpoints) ── */
    .time-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #111827;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 999px;
        padding: 8px 28px;
        font-size: 1.6rem;
        font-weight: 700;
        color: #f9fafb;
        letter-spacing: 0.02em;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .time-sub {
        font-size: 0.7rem;
        color: #6b7280;
        text-align: center;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    /* ── Slider thumb — 1.75rem on all viewports ── */
    input[type=range]::-webkit-slider-thumb {
        width: 1.75rem !important;
        height: 1.75rem !important;
        margin-top: -0.7rem !important;
        border-radius: 100% !important;
    }
    input[type=range]::-moz-range-thumb {
        width: 1.75rem !important;
        height: 1.75rem !important;
        border-radius: 100% !important;
    }
    /* Also target the Streamlit-generated thumb class for robustness */
    [class*="st-emotion-cache"][style*="border-radius: 100%"],
    .st-emotion-cache-11xx4re {
        height: 1.75rem !important;
        width: 1.75rem !important;
    }

    /* ── Toggle: hide label text, vertically center ── */
    div[data-testid="stToggle"] {
        display: flex;
        align-items: center;
        padding-top: 0 !important;
        margin-top: 0 !important;
        gap: 0 !important;
    }
    div[data-testid="stToggle"] > label > div:last-child {
        display: none !important;  /* hides the text span next to the toggle */
    }

    /* ── Visibility row ── */
    .vis-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 8px 0 12px 0;
        padding: 0 2px;
    }
    .vis-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #374151;
        white-space: nowrap;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        min-width: 70px;
    }

    /* ── Legend ── */
    .legend-bar {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-top: 8px;
        flex-wrap: wrap;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    @media (max-width: 768px) {
        html, body,
        [data-testid="stAppViewContainer"],
        [data-testid="stApp"] {
            overflow-x: hidden !important;
            max-width: 100vw !important;
        }
        .block-container {
            padding: 1rem 1.25rem 0 1.25rem !important;
            max-width: 100% !important;
        }
        [data-testid="stAppViewBlockContainer"] {
            max-width: 100% !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }
        iframe, [data-testid="stDeckGlJsonChart"] {
            max-width: 100% !important;
            width: 100% !important;
        }
        div[data-testid="stButton"] > button {
            border-radius: 12px !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
            line-height: 1.2 !important;
            padding: 0.6rem 0.4rem !important;
            width: 100% !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
            gap: 6px !important;
            min-width: 0 !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            min-width: 0 !important;
            overflow: hidden !important;
        }
        /* Even bigger thumb on touch screens */
        input[type=range]::-webkit-slider-thumb {
            width: 1.75rem !important;
            height: 1.75rem !important;
            margin-top: -0.75rem !important;
        }
        input[type=range]::-moz-range-thumb {
            width: 1.75rem !important;
            height: 1.75rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -- Data loading -------------------------------------------------------------

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data.csv")
    df["datetime"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="mixed",
    )
    df["hour"] = df["datetime"].dt.hour
    df["date_only"] = df["datetime"].dt.date
    return df


try:
    df = load_data()
except FileNotFoundError:
    st.error("`data.csv` not found - place the file in the same folder as `app.py`.")
    st.stop()

# -- Sidebar ------------------------------------------------------------------

with st.sidebar:
    st.header("Filters")
    dates = sorted(df["date_only"].unique())
    date_sel = st.selectbox("\U0001f4c5 Date", dates, format_func=str)
    services = sorted(df["service_group"].dropna().unique().tolist())
    svc_sel = st.selectbox("\U0001f68c Service Group", services)

# -- Prepare day data ---------------------------------------------------------

@st.cache_data
def prepare_day(_df: pd.DataFrame, date_sel, svc_sel):
    df_day = _df[
        (_df["date_only"] == date_sel) & (_df["service_group"] == svc_sel)
    ].copy()

    if df_day.empty:
        return None, 1.0, [], (None, None)

    df_agg = (
        df_day.groupby(["hour", "h3_bin_id"], as_index=False)["supply_imbalance"].sum()
    )
    abs_bound = float(df_agg["supply_imbalance"].abs().max()) or 1.0

    try:
        import h3 as _h3
        import numpy as _np
        centroid_map = {cid: _h3.cell_to_latlng(str(cid)) for cid in df_agg["h3_bin_id"].unique()}
        df_agg["lat"] = df_agg["h3_bin_id"].map(lambda c: centroid_map[c][0])
        df_agg["lon"] = df_agg["h3_bin_id"].map(lambda c: centroid_map[c][1])
        coords = list(centroid_map.values())
        center = (
            float(_np.mean([c[0] for c in coords])),
            float(_np.mean([c[1] for c in coords])),
        )
    except Exception:
        df_agg["lat"] = 0.0
        df_agg["lon"] = 0.0
        center = (None, None)

    hours_data = {
        int(h): df_agg[df_agg["hour"] == h].reset_index(drop=True)
        for h in sorted(df_agg["hour"].unique())
    }
    return hours_data, abs_bound, sorted(hours_data.keys()), center


hours_data, abs_bound, hours, center = prepare_day(df, date_sel, svc_sel)

if hours_data is None:
    st.warning("No data for the selected filters.")
    st.stop()

lat = center[0] if center[0] is not None else 1.3521
lon = center[1] if center[1] is not None else 103.8198

# -- Clamp hour index (safe: widget not yet rendered) -------------------------

if st.session_state.chosen_hour_idx >= len(hours):
    st.session_state.chosen_hour_idx = len(hours) - 1

# Store bounds in session state so callbacks can access them (callbacks run
# before the script body, so local variables like `hours` aren't available)
st.session_state._hour_max = len(hours) - 1


def _go_prev():
    st.session_state.chosen_hour_idx = max(0, st.session_state.chosen_hour_idx - 1)


def _go_next():
    st.session_state.chosen_hour_idx = min(
        st.session_state._hour_max, st.session_state.chosen_hour_idx + 1
    )


chosen_hour = hours[st.session_state.chosen_hour_idx]

# -- Hour helpers -------------------------------------------------------------

def fmt_hour(h: int) -> str:
    if h == 0:
        return "12:00 AM"
    if h < 12:
        return f"{h}:00 AM"
    if h == 12:
        return "12:00 PM"
    return f"{h - 12}:00 PM"

# -- Top bar ------------------------------------------------------------------

# Slider first — key= owns the state; callbacks from Prev/Next run before this
# so they can safely modify chosen_hour_idx before the widget reads it.
st.slider(
    "hour_slider",
    min_value=0,
    max_value=len(hours) - 1,
    key="chosen_hour_idx",
    label_visibility="collapsed",
)
# Derive everything from the slider's now-committed value
chosen_hour = hours[st.session_state.chosen_hour_idx]
is_first = st.session_state.chosen_hour_idx == 0
is_last  = st.session_state.chosen_hour_idx == len(hours) - 1

# Big time pill — rendered after the slider so it always reflects the drag position
st.markdown(
    f"""
    <div style="text-align:center; padding: 2px 0 8px 0;">
      <div class="time-sub">Forecast time</div>
      <div class="time-pill">{fmt_hour(chosen_hour)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Prev / Next — equal width, always side by side
btn_prev, btn_next = st.columns(2)
with btn_prev:
    st.button("\u25c0  Prev", key="prev_hour", on_click=_go_prev,
              use_container_width=True, disabled=is_first)
with btn_next:
    st.button("Next  \u25b6", key="next_hour", on_click=_go_next,
              use_container_width=True, disabled=is_last)

# -- Visibility controls (toggle | label | slider, no card background) -------

tog_col, lbl_col, sld_col = st.columns([1, 2, 6])
with tog_col:
    new_layer_on = st.toggle(
        "on",
        value=st.session_state.layer_on,
        key="layer_toggle",
        label_visibility="collapsed",
    )
    if new_layer_on != st.session_state.layer_on:
        st.session_state.layer_on = new_layer_on
        st.rerun()
with lbl_col:
    st.markdown(
        "<div style='display:flex;align-items:center;height:100%;padding-top:6px;"
        "font-size:0.85rem;font-weight:600;color:#374151;"
        "font-family:-apple-system,BlinkMacSystemFont,&quot;Segoe UI&quot;,sans-serif;'>"
        "Visibility</div>",
        unsafe_allow_html=True,
    )
with sld_col:
    new_opacity = st.slider(
        "opacity_ctrl",
        min_value=10,
        max_value=100,
        value=st.session_state.opacity,
        step=5,
        disabled=not st.session_state.layer_on,
        format="%d%%",
        label_visibility="collapsed",
    )
    if new_opacity != st.session_state.opacity:
        st.session_state.opacity = new_opacity
        st.rerun()

# -- Colour computation -------------------------------------------------------

alpha = int(st.session_state.opacity * 255 / 100) if st.session_state.layer_on else 0
df_h = hours_data.get(chosen_hour, hours_data[hours[0]]).copy()


def to_rgba(val: float) -> list:
    t = max(-1.0, min(1.0, float(val) / abs_bound))
    if t < 0:
        fade = 1.0 + t
        return [255, int(255 * fade), int(255 * fade), alpha]
    else:
        return [int(255 * (1.0 - t)), 220, int(255 * (1.0 - t)), alpha]


df_h["color"] = df_h["supply_imbalance"].apply(to_rgba)

# -- Layer --------------------------------------------------------------------

layer = pdk.Layer(
    "H3HexagonLayer",
    data=df_h,
    pickable=st.session_state.layer_on,
    stroked=False,
    filled=True,
    extruded=False,
    coverage=1.0,
    get_hexagon="h3_bin_id",
    get_fill_color="color",
    line_width_min_pixels=0,
)

# -- Deck ---------------------------------------------------------------------

deck = pdk.Deck(
    layers=[layer],
    initial_view_state=pdk.ViewState(
        latitude=lat,
        longitude=lon,
        zoom=10,
        pitch=0,
        bearing=0,
    ),
    tooltip={  # type: ignore[arg-type]
        "html": (
            "<div style='font-family:sans-serif;font-size:13px;'>"
            "<b>H3 Cell:</b> {h3_bin_id}<br/>"
            "<b>Imbalance:</b> {supply_imbalance}"
            "</div>"
        ),
        "style": {
            "backgroundColor": "#111827",
            "color": "#f9fafb",
            "padding": "6px 10px",
            "borderRadius": "6px",
            "border": "1px solid #374151",
        },
    },
    map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
)

st.pydeck_chart(deck, width="stretch", key=f"map-{chosen_hour}-{alpha}")

# -- Legend -------------------------------------------------------------------

st.markdown(
    """
    <div class="legend-bar">
      <span style="font-size:12px;font-weight:600;color:#e5e7eb;">Legend</span>
      <span style="font-size:12px;color:#f87171;">&bull; Deficit</span>
      <div style="
        background: linear-gradient(to right, #ef4444, #ffffff, #22c55e);
        width: 140px; height: 10px; border-radius: 4px; border: 1px solid #4b5563;
        flex-shrink: 0;
      "></div>
      <span style="font-size:12px;color:#4ade80;">&bull; Surplus</span>
    </div>
    """,
    unsafe_allow_html=True,
)
