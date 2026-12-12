from typing import Dict

import streamlit as st
from PIL import Image, ImageOps

from .score_panel import show_score_panel


@st.cache_data(show_spinner=False)
def load_thumb(path: str, max_side: int = 900) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


def show_group(group: dict, name_to_path: Dict[str, str], decisions: Dict[str, bool], per_row: int = 4) -> None:
    """Show all images of a group side by side with their scores and a Keep checkbox.

    `decisions` is a dict kept in st.session_state. Streamlit forgets the state of widgets that are
    not on screen, so every checkbox value is copied into this dict to survive group navigation.
    """
    images = group["images"]
    suggested = set(group["suggested"])
    for start in range(0, len(images), per_row):
        row = images[start:start + per_row]
        cols = st.columns(per_row)
        for col, item in zip(cols, row):
            with col:
                with st.container(border=True):
                    name = item["name"]
                    badge = "⭐ Best" if name == group["best"] else ("✔ Suggested" if name in suggested else "")
                    st.markdown(f"**{badge}**" if badge else "&nbsp;")
                    path = name_to_path.get(name)
                    if path:
                        st.image(load_thumb(path), caption=name, use_container_width=True)
                    else:
                        st.error(f"{name}: file not found in the images folder")
                    show_score_panel(item)
                    decisions[name] = st.checkbox(
                        "Keep", value=decisions.get(name, name == group["best"]), key=f"keep_{name}")
