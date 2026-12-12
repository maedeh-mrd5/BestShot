"""Review the suggestions: groups are shown side by side with the reason for each suggestion.

Run on your computer:
  streamlit run app/streamlit_app.py
Inputs: the pipeline_result.json produced by scripts/run_pipeline.py and the folder with the
original images (the JSON stores image names, so the folder may be anywhere).
The final decision is always yours; the app never deletes or modifies your photos.
"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.components.group_view import show_group  # noqa: E402
from app.export import build_decisions, copy_kept, decisions_json  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

st.set_page_config(page_title="Photo culling", layout="wide")
st.title("Photo culling assistant")


@st.cache_data(show_spinner=False)
def index_images(folder: str) -> dict:
    return {p.name: str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}


st.sidebar.header("Input")
result_path = st.sidebar.text_input("pipeline_result.json", value="outputs/results/pipeline_result.json")
images_dir = st.sidebar.text_input("Images folder", value="data/photos")
only_multi = st.sidebar.checkbox("Only groups with 2+ images", value=True)

if not Path(result_path).exists():
    st.info("Run scripts/run_pipeline.py first, then enter the path of its JSON output in the sidebar.")
    st.stop()
if not Path(images_dir).exists():
    st.info("Enter the folder that contains the original images.")
    st.stop()

data = json.loads(Path(result_path).read_text(encoding="utf-8"))
groups = [g for g in data["groups"] if len(g["images"]) > 1 or not only_multi]
name_to_path = index_images(images_dir)
if not groups:
    st.warning("No groups to show.")
    st.stop()

meta = data["meta"]
st.sidebar.markdown(f"**{meta['n_images']}** images · **{meta['n_groups']}** groups")

if "pos" not in st.session_state:
    st.session_state.pos = 0
pos = min(st.session_state.pos, len(groups) - 1)

nav1, nav2, nav3 = st.columns([1, 4, 1])
if nav1.button("◀ Previous", disabled=pos == 0):
    st.session_state.pos = pos - 1
    st.rerun()
labels = [f"Group {g['group_id']} ({len(g['images'])} images)" for g in groups]
picked = nav2.selectbox("Go to group", range(len(groups)), index=pos, format_func=lambda i: labels[i])
if picked != pos:
    st.session_state.pos = picked
    st.rerun()
if nav3.button("Next ▶", disabled=pos == len(groups) - 1):
    st.session_state.pos = pos + 1
    st.rerun()

if "decisions" not in st.session_state:
    st.session_state.decisions = {}
decisions_state = st.session_state.decisions
show_group(groups[pos], name_to_path, decisions_state)

# Decisions of ALL groups: images never shown keep the default (keep only the suggested best).
all_keep = {}
for g in data["groups"]:
    for item in g["images"]:
        all_keep[item["name"]] = decisions_state.get(item["name"], item["name"] == g["best"])

st.divider()
st.subheader("Export your decisions")
decisions = build_decisions(data["groups"], all_keep)
st.write(f"Keeping **{len(decisions['kept'])}** images, rejecting **{len(decisions['rejected'])}**.")
st.download_button("Download decisions.json", decisions_json(decisions), file_name="decisions.json",
                   mime="application/json")
dest = st.text_input("Copy kept images to this folder (originals stay untouched)", value="outputs/kept")
if st.button("Copy kept images"):
    st.success(f"Copied {copy_kept(decisions['kept'], name_to_path, dest)} images to {dest}")
