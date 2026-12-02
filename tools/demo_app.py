"""Sketch2Sim demo: upload a photo of a hand-drawn DC circuit, check/fix what was detected, get voltages and currents.

    streamlit run tools/demo_app.py

Uses the frozen tracer settings (config/frozen.json) and your trained detector. Values (ohms, volts) are typed in by the user,
as the proposal allows instead of OCR.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import demo_core as dc


def _wide(fn, *a, old_kw, **k):
    """Call a Streamlit widget at full width on both new (width='stretch') and old (use_container_width / use_column_width) versions."""
    try:
        return fn(*a, width="stretch", **k)
    except Exception:
        return fn(*a, **old_kw, **k)


def show_image(img, caption):
    return _wide(st.image, img, caption=caption, old_kw={"use_column_width": True})


def editor(df, **k):
    return _wide(st.data_editor, df, old_kw={"use_container_width": True}, **k)


def table(df):
    return _wide(st.dataframe, df, old_kw={"use_container_width": True}, hide_index=True)


st.set_page_config(page_title="Sketch2Sim", layout="wide")
st.title("Sketch2Sim")
st.caption("Photo of a hand-drawn DC circuit  →  detected parts and nets  →  fix anything wrong  →  voltages and currents")

with st.sidebar:
    st.header("Settings")
    model_path = st.text_input("Detector weights", "models/baseline_v2.pt")
    cfg_path = st.text_input("Tracer config", "config/frozen.json")
    conf = st.slider("Detector confidence", 0.05, 0.90, 0.25, 0.05)
    show_wires = st.checkbox("Tint traced wires by net", value=False)
    local_path = st.text_input("…or a local image path (optional)", "")

up = st.file_uploader("Photo of your circuit", type=["jpg", "jpeg", "png"])
if up is not None:
    img_bytes, img_name = up.getvalue(), up.name
elif local_path and Path(local_path).exists():
    img_bytes, img_name = Path(local_path).read_bytes(), Path(local_path).name
else:
    st.info("Upload a photo, or give a local image path in the sidebar. Black or dark pen on plain paper works best.")
    st.stop()


@st.cache_resource(show_spinner="Loading detector…")
def get_model(path):
    return dc.load_model(path)


@st.cache_data(show_spinner="Detecting parts and tracing wires…")
def process(data, model_path, cfg_path, conf):
    import io
    cfg = dc.load_config(cfg_path)
    rgb, results, blob = dc.run_pipeline(Image.open(io.BytesIO(data)), get_model(model_path), cfg, conf)
    return rgb, results, blob


try:
    rgb, results, blob = process(img_bytes, model_path, cfg_path, conf)
except Exception as e:                                   # missing weights, unreadable image, ...
    st.error(f"Could not process the image: {e}")
    st.stop()

key = hashlib.md5(img_bytes + f"{model_path}{cfg_path}{conf}".encode()).hexdigest()[:10]
if st.session_state.get("key") != key:                    # new photo or new settings: rebuild the editable tables
    st.session_state["key"] = key
    st.session_state["parts"], st.session_state["terms"] = dc.build_tables(results)
    st.session_state["ver"] = 0                           # bumped when a part is added by hand, to reload the editors
ver = st.session_state.get("ver", 0)

if not results:
    st.warning("No parts were detected. Try lowering the confidence in the sidebar, or a clearer photo.")
    st.stop()

tab1, tab2 = st.tabs(["1. Check detection and connections", "2. Simulation"])

with tab1:
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Parts")
        st.caption("Fix the type, type in the value (e.g. 200, 2.2k, 9), tick the box to swap the + / − (or anode / cathode) ends, "
                   "or untick 'use' to drop a wrong detection. For a switch type 'closed' or 'open'.")
        parts = editor(
            st.session_state["parts"], key=f"parts_{key}_{ver}", hide_index=True,
            disabled=["id", "detected as"],
            column_config={"type": st.column_config.SelectboxColumn("type", options=list(dc.KIND_LABEL.values()), required=True),
                           "value": st.column_config.TextColumn("value"),
                           "use": st.column_config.CheckboxColumn("use")})
        st.subheader("Connections")
        st.caption("Each terminal has a node number. Terminals with the same number are wired together; node 0 is ground. "
                   "Change a number to fix a wrong connection.")
        terms = editor(
            st.session_state["terms"], key=f"terms_{key}_{ver}", hide_index=True,
            disabled=["part", "terminal", "x", "y", "wire found"],
            column_config={"node": st.column_config.NumberColumn("node", step=1, min_value=0, format="%d")})
        terms["node"] = terms["node"].astype(int)
        if not terms["wire found"].all():
            miss = terms[~terms["wire found"]]
            st.warning("No wire was found at: " + ", ".join(f"part {int(r.part)} terminal {int(r.terminal)}" for r in miss.itertuples())
                       + ". Give those terminals the right node number.")
        with st.expander("Add a part the detector missed"):
            st.caption("Give the node numbers its two ends connect to (use the numbers shown on the photo; 0 = ground). "
                       "For a source the first node is the + end; for an LED or diode it is the anode (the flat side of the triangle).")
            with st.form(f"add_{key}_{ver}"):
                c1, c2, c3, c4 = st.columns(4)
                a_type = c1.selectbox("type", dc.ADDABLE)
                a_val = c2.text_input("value", "", placeholder="e.g. 330, 9, 2.0, closed")
                a_n1 = c3.number_input("+ / anode / end 1 node", min_value=0, step=1, value=1)
                a_n2 = c4.number_input("− / cathode / end 2 node", min_value=0, step=1, value=0)
                if st.form_submit_button("Add part"):
                    st.session_state["parts"], st.session_state["terms"] = dc.add_part(parts, terms, a_type, a_val, int(a_n1), int(a_n2))
                    st.session_state["ver"] = ver + 1
                    (getattr(st, "rerun", None) or st.experimental_rerun)()
        added = parts[parts["detected as"] == "added by hand"]
        if len(added):
            st.caption("Added by hand (not drawn on the photo): " + ", ".join(f"part {int(r.id)} ({r.type})" for r in added.itertuples()))
    sim, problems, names = dc.simulate(parts, terms)
    with left:
        show_image(dc.annotate(rgb, results, parts, terms, blob, None, names, show_wires),
                   "Detected parts (red boxes) and terminals (dots, labelled with their node number)")

with tab2:
    if sim is None:
        for p in problems:
            st.error(p)
    else:
        for p in problems:
            st.warning(p)
        left, right = st.columns([3, 2])
        with left:
            show_image(dc.annotate(rgb, results, parts, terms, blob, sim, names, False),
                       "Node voltages (relative to ground) and per-part voltage / current")
        with right:
            rows = []
            for p in sim["parts"]:
                rows.append({"part": p["name"], "type": dc.KIND_LABEL[p["kind"]],
                             "voltage across": dc.si(abs(p["v"]), "V"),
                             "current": (dc.si(p["delivered"], "A") + " delivered") if p["kind"] == "V" else dc.si(abs(p["i"]), "A"),
                             "power": dc.si(abs(p["p"]), "W"), "note": p.get("state", "")})
            st.subheader("Parts")
            table(pd.DataFrame(rows))
            st.subheader("Nodes")
            table(pd.DataFrame({"node": list(sim["node_v"]), "voltage": [dc.si(v, "V") for v in sim["node_v"].values()]})
                  .sort_values("node"))
            st.caption("Voltages are measured against node 0 (ground). A source's current is the current it delivers. "
                       "An LED is modelled as a switch plus a fixed forward drop (the value you type, default 2.0 V).")
            with st.expander("Netlist (paste into LTspice to cross-check)"):
                st.code(dc.spice_netlist(sim["inputs"]), language="text")
