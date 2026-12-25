"""Streamlit viewer for evidence in short English dialogues."""
from html import escape
from pathlib import Path
from time import perf_counter

import joblib
import streamlit as st

from src.inference import compare
from src.preprocessing import load, parse, tokens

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
    "Cancelled venue": """Alex: The venue canceled our booking.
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


EXAMPLES["Negation"] = "Alex: I'm not happy at all"
CASES = {"Watch · annotated": ("te_935", 4), "Welcome · annotated": ("te_665", 4),
         "Divorce · annotated": ("tr_9708", 4)}


@st.cache_data
def annotated() -> dict:
    """Select real annotated examples for display only."""
    return {(e.dialogue, len(e.turns)): e for e in load("test") if e.dialogue in
            {key for key, _ in CASES.values()}}


def sources(result: dict, start: int) -> str:
    """Use absolute turn numbers even when history is cropped."""
    return ", ".join(str(i+start+1) for i in result["spans"]) or "None"


def cards(turns: list, result: dict, start: int, human: bool = False) -> None:
    """Draw a link from every selected source to the chosen reaction."""
    for i, (speaker, text) in enumerate(turns):
        local = i - start
        selected = local in result["spans"]
        spans = result["spans"].get(local, set())
        kind = "excluded" if local < 0 else "selected" if selected else ""
        tag = "outside window" if local < 0 else "reaction" if i == len(turns)-1 else ""
        if selected:
            tag += f"  ·  {i+1} → {len(turns)}"
            if not spans:
                tag += "  ·  no words selected"
        values = result.get("links")
        if local >= 0 and values is not None and result["emotion"] != "neutral":
            tag += f"  ·  link {values[local]:.2f}"
        text_html = highlight(text, spans)
        st.html(f'<div class="turn {kind} {"gold" if human else ""}">'
                f'<small>{i+1} &nbsp; {escape(speaker)} &nbsp; {tag}</small>{text_html}</div>')


st.set_page_config(page_title="Between the Lines", page_icon="↗", layout="wide")
st.html("""<style>
.block-container {max-width:1230px;padding-top:4.75rem}
h1 {letter-spacing:-.045em} h3 {letter-spacing:-.025em}
.eyebrow {color:#15867d;letter-spacing:.14em;font-size:.76rem;font-weight:750}
.turn {padding:12px 16px;margin-bottom:7px;border-left:3px solid #91a5b5;
 background:#8499b112;border-radius:0 9px 9px 0;overflow-wrap:anywhere}
.turn small {display:block;opacity:.8;margin-bottom:5px;font-weight:600}
.selected {border-color:#08877a;background:#0d948810}
mark {background:#bcf0df;color:#063834;border-radius:4px;padding:1px 2px}
.gold.selected {border-color:#b07421;background:#eeae3514}
.gold mark {background:#ffe0a2;color:#55380c} .excluded {opacity:.52}
</style><div class="eyebrow">CONVERSATION LAB &nbsp; / &nbsp; RECCON–DD</div>""")
st.title("Between the Lines")
st.write("Which message explains a reaction? Change the conversation and compare six answers.")
if not MODEL.exists():
    st.error("Download the data and encoders, then run python train.py --demo-only.")
    st.stop()
model = load_model()
left, right = st.columns([.92, 1.15], gap="large")
with left:
    example = st.selectbox("Conversation", list(EXAMPLES) + list(CASES))
    case = annotated()[CASES[example]] if example in CASES else None
    original = "\n".join(f"{a}: {t}" for a, t in case.turns) if case else EXAMPLES[example]
    text = st.text_area("One message per line", original, key=example, height=160)
    try:
        turns = parse(text)
    except ValueError as error:
        st.warning(str(error))
        st.stop()
    target = st.selectbox("Reaction to explain", range(len(turns)), index=len(turns)-1,
                          format_func=lambda i: f"{i+1} · {turns[i][0]} — {turns[i][1][:45]}")
    window = st.radio("Available history", ["Full history", "Previous + reaction", "Reaction only"])
    start = {"Full history": 0, "Previous + reaction": max(0, target-1), "Reaction only": target}[window]
    shift = st.slider("Link threshold adjustment", -0.20, 0.30, 0.0, step=.05,
                      help="Moves both Context and Tone check cutoffs. Zero reproduces the fitted settings.")
    near, far, minimum = model["policies"]["reach"]
    st.caption(f"Context and Tone check · near {near+shift:.2f} · distant {far+shift:.2f} · "
               f"minimum emotion score {minimum:.2f}. Scores are uncalibrated.")
    if case and turns != case.turns:
        st.info("Edited example. The original annotations no longer apply.")
    if example == "Scholarship":
        st.caption("Compare Both turns, Gated rule and Context. The first two can only select the last "
                   "two messages. Context can reach the original offer.")
    if example == "Cancelled venue":
        st.caption("The menu is a distractor. Context may select it. Tone check can remove it, "
                   "but lowers overall pair F1 on the screened test set.")
    if example == "Negation":
        st.caption("Compare the emotion estimates. A low score can suppress every source.")
with right:
    before = perf_counter()
    results = compare(model, turns[start:target+1], shift)
    elapsed = 1000 * (perf_counter() - before)
    names = list(results)
    focus = st.radio("Inspect a model", names, index=0, horizontal=True)
    output = results[focus]
    score = output["confidence"]
    st.subheader(output["emotion"].title() + (f"  ·  score {score:.2f}" if score is not None else ""))
    if output["emotion"] == "neutral":
        st.info("No link survived." if focus == "Joint" else "Neutral prediction suppresses all links.")
    elif focus in ("Context", "Tone check", "Gated rule") and score < minimum:
        st.info(f"Emotion score {score:.3f} is below {minimum:.2f}. All sources are withheld, "
                "even when individual link scores are high.")
    elif not output["spans"]:
        st.info("No source reached its link cutoff. The cause may also be unstated.")
    cards(turns[:target+1], output, start)
    if focus in ("Context", "Tone check") and output["emotion"] != "neutral":
        disputed = results["Context"]["spans"].keys() ^ results["Tone check"]["spans"].keys()
        if disputed:
            ids = ", ".join(str(i + start + 1) for i in sorted(disputed))
            st.warning(f"Context and Tone check disagree on source {ids}. "
                       "Inspect the wording before relying on that link.")
        with st.expander("How were these sources selected?"):
            st.caption("Each link must clear its cutoff and the emotion must clear its own gate. "
                       "The last two messages use the near cutoff. Decisions use unrounded scores.")
            rows = []
            for i, value in enumerate(output["links"]):
                gap = target - start - i
                cutoff = (near if gap < 2 else far) + shift
                reason = "Emotion too weak" if score < minimum else (
                    "Selected" if i in output["spans"] else "Below cutoff")
                rows.append({"Turn": i + start + 1, "Gap": gap, "Link": f"{value:.4f}",
                             "Cutoff": f"{cutoff:.2f}", "Decision": reason})
            st.dataframe(rows, hide_index=True, use_container_width=True)
    size = sum(p.stat().st_size for p in [MODEL, *Path("data").glob("*/model.onnx")])
    st.caption(f"Six methods in {elapsed:.0f} ms · {size/1e6:.1f} MB of weights and fitted models. "
               "Green shows estimated evidence. Greyed turns are inaccessible.")
    st.caption({"Context": "MiniLM and emotion features with a learned link scorer.",
                "Tone check": "Experimental adjustment for similar positive or negative tone. Can fail on irony.",
                "Both turns": "Same emotion as Context. Always select both local turns for an emotional label.",
                "Gated rule": f"Same emotion and {minimum:.2f} cutoff as Context. Select both local turns "
                              "when the reaction clears the gate. No link scores are used.",
                "Pipeline": "Target-only TF-IDF, then a lexical link classifier.",
                "Joint": "Strongest linked emotion wins. No surviving link means neutral."}[focus])

st.divider()
st.subheader("Compare predictions")
columns = [col for _ in range(2) for col in st.columns(3)]
for column, name in zip(columns, ["Both turns", "Gated rule", "Context", "Pipeline", "Joint", "Tone check"]):
    result = results[name]
    with column.container(border=True):
        st.caption(name.upper())
        st.markdown(f"**{result['emotion'].title()}**")
        st.write("Sources · " + sources(result, start))
if case and turns == case.turns:
    reference = annotated()[case.dialogue, target+1]
    st.subheader(f"Human annotation · {reference.emotion.title()}")
    st.caption(f"{case.dialogue} · turn {target+1}. Gold labels are displayed after inference. "
               "All annotated turns remain visible here, including excluded sources.")
    cards(turns[:target+1], {"spans": reference.evidence}, 0, True)
    if reference.latent:
        st.caption("An implicit cause was also annotated.")
with st.expander("Change one message and compare"):
    edit = st.selectbox("Message to change", range(start, target+1),
                        format_func=lambda i: f"{i+1} · {turns[i][1][:50]}")
    suggestion = "They just withdrew that offer." if example == "Scholarship" and edit == 1 else turns[edit][1]
    replacement = st.text_input("Replacement text", suggestion, max_chars=5000, key=f"edit-{example}-{edit}")
    if example == "Scholarship" and edit == 1 and replacement == suggestion:
        st.caption("Contradiction test. The model may give the original offer a higher score after "
                   "the withdrawal. Check whether the predicted emotion changes, too.")
    if replacement.strip() and replacement != turns[edit][1]:
        changed = turns[:target+1]
        changed[edit] = (changed[edit][0], replacement.strip())
        if sum(len(a)+len(b)+3 for a,b in changed) > 5001:
            st.warning("Keep the edited conversation below 5,000 characters.")
        else:
            revised = compare(model, changed[start:], shift)[focus]
            for col, title, dialogue, item in zip(st.columns(2), ["Before", "After"],
                                                  [turns[:target+1], changed], [output, revised]):
                with col:
                    st.markdown(f"**{title} · {item['emotion'].title()}**")
                    cards(dialogue, item, start)
    else:
        st.caption("Try replacing the second Scholarship line with “They just withdrew that offer.”")
st.caption("Research prototype · English only · No conversation is written to disk by the app. "
           "Highlights estimate annotated evidence and cannot establish anyone’s state of mind.")
