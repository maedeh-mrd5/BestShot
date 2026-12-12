"""Streamlit tool for collecting HUMAN choices: 'which image is the best in each group?'.

Run it on your own computer (not on Kaggle):
  streamlit run tools/make_annotation_app.py
Then give each friend the same images folder + groups.json; every annotator writes their own CSV
(annotations_<name>.csv). Put all CSVs in one folder and pass --annotations "folder/annotations*.csv"
to scripts/run_eval.py. Suggestions of the system are NOT shown here, to avoid biasing people.
"""
import csv
import json
import random
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Best-shot annotation", layout="wide")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@st.cache_data(show_spinner=False)
def index_images(folder: str) -> dict:
    return {p.name: str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}


@st.cache_data(show_spinner=False)
def load_thumb(path: str, max_side: int = 900) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


def read_done(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["group_id"]: r["best_image"] for r in csv.DictReader(f)}


def write_all(csv_path: Path, annotator: str, answers: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["annotator", "group_id", "best_image"])
        for g, b in answers.items():
            w.writerow([annotator, g, b])


st.sidebar.header("Setup")
annotator = st.sidebar.text_input("Your name (no spaces)", value="")
images_dir = st.sidebar.text_input("Images folder", value="data/eval_ranking/images")
groups_path = st.sidebar.text_input("groups.json", value="data/eval_ranking/groups.json")
out_dir = st.sidebar.text_input("Output folder", value="data/eval_ranking")

if not annotator or not Path(groups_path).exists() or not Path(images_dir).exists():
    st.info("Fill in your name, the images folder and the path of groups.json in the sidebar.")
    st.stop()

groups = {g: names for g, names in json.loads(Path(groups_path).read_text(encoding="utf-8")).items() if len(names) >= 2}
name_to_path = index_images(images_dir)
csv_path = Path(out_dir) / f"annotations_{annotator}.csv"

if "answers" not in st.session_state or st.session_state.get("annotator") != annotator:
    st.session_state.answers = read_done(csv_path)
    st.session_state.annotator = annotator
    st.session_state.pos = 0

gids = sorted(groups)
answers = st.session_state.answers
done = sum(g in answers for g in gids)
st.sidebar.progress(done / max(len(gids), 1), text=f"{done}/{len(gids)} groups done")

pos = min(st.session_state.pos, len(gids) - 1)
gid = gids[pos]
names = list(groups[gid])
random.Random(gid).shuffle(names)          # hide the burst order (the first shot is not special)

st.subheader(f"Group {pos + 1}/{len(gids)}  ({gid})")
st.caption("Pick the image you would keep. Judge sharpness, open eyes, expression and exposure.")

cols = st.columns(min(len(names), 4))
for i, n in enumerate(names):
    with cols[i % len(cols)]:
        if n in name_to_path:
            st.image(load_thumb(name_to_path[n]), caption=f"#{i + 1}", use_container_width=True)
        else:
            st.warning(f"{n} not found")

options = [f"#{i + 1}" for i in range(len(names))]
current = names.index(answers[gid]) if gid in answers and answers[gid] in names else None
choice = st.radio("Best image", options, index=current, horizontal=True, key=f"choice_{gid}")

c1, c2, c3 = st.columns(3)
if c1.button("Previous", disabled=pos == 0):
    st.session_state.pos = pos - 1
    st.rerun()
if c2.button("Save and next", type="primary", disabled=choice is None):
    answers[gid] = names[options.index(choice)]
    write_all(csv_path, annotator, answers)
    st.session_state.pos = min(pos + 1, len(gids) - 1)
    st.rerun()
if c3.button("Skip", disabled=pos == len(gids) - 1):
    st.session_state.pos = pos + 1
    st.rerun()

if done == len(gids):
    st.success(f"All groups are annotated. Your file: {csv_path}")
