import streamlit as st

LABELS = {
    "sharpness": "Sharpness",
    "face_sharpness": "Face sharpness",
    "exposure": "Exposure",
    "eyes": "Eyes open",
    "expression": "Smile",
    "aesthetic": "Aesthetic",
}
FLAG_TEXT = {"eyes_closed": "Someone has closed eyes"}


def show_score_panel(item: dict) -> None:
    """Show why the system ranks this image where it does (one bar per active criterion)."""
    st.markdown(f"**Total: {item['total']:.2f}**  ·  rank {item['rank']}")
    for crit, value in item["scores"].items():
        if value is None:               # criterion inactive in this group (e.g. no faces)
            continue
        st.progress(float(min(max(value, 0.0), 1.0)), text=f"{LABELS.get(crit, crit)}: {value:.2f}")
    for flag in item.get("flags", []):
        st.warning(FLAG_TEXT.get(flag, flag))
