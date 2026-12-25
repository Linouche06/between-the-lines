"""Streamlit viewer for evidence in short English dialogues."""
from html import escape
from pathlib import Path
from time import perf_counter

import joblib
import streamlit as st

from src.inference import predict
from src.preprocessing import parse, tokens

MODEL = Path("models/pipeline.joblib")
EXAMPLES = {
    "Scholarship": """Lea: They offered me a full scholarship!
Max: When do you leave?
Lea: I'm so happy!""",
    "Bad news": """Maya: I have some bad news.
Noah: What happened?
Maya: My dog died yesterday.
Noah: I'm so sorry to hear that.""",
    "Flight": """Sam: The flight has been cancelled.
Alex: What? Are you kidding me?""",
    "Neutral": """Sam: The door is open.
Alex: The meeting starts at ten.""",
    "A difficult case": """Alex: The venue canceled our booking.
Sam: The caterer sent us the menu.
Alex: I am so angry!""",
}


@st.cache_resource
def load_model() -> dict:
    """Load the locally trained estimators once per server."""
    return joblib.load(MODEL)


def highlight(text: str, selected: set[int]) -> str:
    """Merge adjacent selected tokens and escape user text before display."""
    words = tokens(text)
    parts = []
    cursor = 0
    for i in sorted(selected):
        if i - 1 not in selected:
            start = words[i].start()
            parts.append(escape(text[cursor:start]))
        if i + 1 not in selected:
            cursor = words[i].end()
            parts.append(f"<mark>{escape(text[start:cursor])}</mark>")
    return "".join(parts) + escape(text[cursor:])


st.set_page_config(page_title="Between the Lines", page_icon="💬", layout="wide")
st.html("""<style>
.block-container {max-width:1120px; padding-top:3.5rem}
h1 {letter-spacing:-.045em}
mark {background:#b3efe2;color:#073b36;border-radius:4px;padding:2px}
.turn {padding:12px 16px;margin-bottom:10px;border-left:3px solid #94a3b8;
       background:#8499b112;border-radius:0 10px 10px 0;overflow-wrap:anywhere}
.hit {border-color:#159780}
.turn small {display:block;opacity:.75;margin-bottom:6px}
</style>""")
st.title("Between the Lines")
st.write("Which words might explain a reaction? Edit a conversation and select a message.")
if not MODEL.exists():
    st.error("Train the pipeline with python train.py --demo-only before starting the demo.")
    st.stop()

model = load_model()
left, right = st.columns([1, 1.1], gap="large")
with left:
    example = st.selectbox("Try a conversation", list(EXAMPLES))
    text = st.text_area("One message per line", EXAMPLES[example], height=190, key=example)
    try:
        turns = parse(text)
    except ValueError as error:
        st.warning(str(error))
        st.stop()
    target = st.selectbox("Reaction to explain", range(len(turns)), index=len(turns)-1,
                          format_func=lambda i: f"{i+1} · {turns[i][0]} — {turns[i][1][:50]}")
    window = st.radio("Messages the model can see", ["Full history", "Previous + reaction", "Reaction only"])
    start = {"Full history": 0, "Previous + reaction": max(0, target-1), "Reaction only": target}[window]
    history = turns[start:target+1]
    st.caption("The emotion classifier reads the reaction. Earlier messages help locate its cause.")

with right:
    before = perf_counter()
    result = predict(model, history)
    elapsed = (perf_counter() - before) * 1000
    st.subheader(result["emotion"].title())
    st.caption(f"Emotion confidence {result['confidence']:.1%} · Model estimate")
    if not result["spans"]:
        st.info("Neutral reaction." if result["emotion"] == "neutral" else "No clear cause found in view.")
    for i, (speaker, message) in enumerate(history):
        chosen = i in result["spans"]
        role = " · reaction" if i == len(history)-1 else ""
        score = "" if result["emotion"] == "neutral" else f" · link {result['links'][i]:.0%}"
        title = f"{i+start+1} · {escape(speaker)}{role}{score}"
        body = highlight(message, result["spans"].get(i, set()))
        st.html(f'<div class="turn {"hit" if chosen else ""}"><small>{title}</small>{body}</div>')
    st.caption(f"Teal lines mark predicted causes at a link score of {model['threshold']:.0%} or higher. "
               "Highlights show the words selected by the span model.")
    st.caption(f"{elapsed:.1f} ms inference · {MODEL.stat().st_size / 1e6:.2f} MB saved model")
with st.expander("Why look farther back?"):
    st.write("In the RECCON-DD test split, 535 of 1,767 cause links reach back at least two turns. "
             "Try the scholarship conversation, then hide the first message. "
             "Does the model still have enough evidence to explain the reaction?")
    st.write("The model learns from annotated conversations. It can misread sarcasm, "
             "politeness and uncommon emotions. Try the difficult case to see one failure.")
