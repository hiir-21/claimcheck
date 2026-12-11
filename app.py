"""
ClaimCheck web app (Streamlit).

Run locally:  streamlit run app.py
"""

import html
import math
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from llm import DailyLimitReached  # noqa: E402
from pipeline import ClaimCheckPipeline  # noqa: E402

st.set_page_config(page_title="ClaimCheck: check facts against Wikipedia", page_icon="✳", layout="wide")

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #141414; --dot: #2E2E2E; --ink: #EDEDEA; --grey: #8C8C88; --dim: #5C5C59;
  --frame: #575754; --panel: #0E0E0E; --lime: #DDF4A0; --lime-ink: #1A1F0C;
  --pink: #E79AD9; --green: #B9E77A; --red: #FF7A6B; --amber: #F2C063;
}
html, body, .stApp, .stMarkdown, textarea, button, p, div { font-family: 'Inter Tight', system-ui, sans-serif; }
.stApp { background-color: var(--bg); color: var(--ink);
  background-image: radial-gradient(var(--dot) 1.2px, transparent 1.4px); background-size: 34px 34px; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 4rem; }

/* top bar */
.cc-top { display: flex; justify-content: space-between; align-items: flex-start; padding: 6px 0 26px;
  border-bottom: 1px solid #262626; margin-bottom: 64px; }
.cc-word { font-size: 30px; font-weight: 500; letter-spacing: -0.03em; color: var(--ink); }
.cc-word sup { font-size: 11px; color: var(--grey); margin-left: 2px; }
.cc-meta { font-size: 17px; line-height: 1.45; color: var(--grey); }
.cc-meta b { display: inline-block; width: 7px; height: 7px; background: var(--lime); margin-right: 8px; vertical-align: 3px; }
.cc-meta span { color: var(--ink); }
.cc-cta { display: inline-block; background: var(--lime); color: var(--lime-ink) !important; text-decoration: none !important;
  font-size: 17px; font-weight: 500; padding: 15px 30px; border-radius: 3px; }

/* hero */
.cc-h1 { font-size: clamp(44px, 6.6vw, 92px); line-height: 0.98; font-weight: 500; letter-spacing: -0.045em;
  text-transform: uppercase; margin: 0; color: var(--ink); }
.cc-h1 em { font-style: normal; color: #9E9E99; display: block; }
.cc-lede { font-size: 19px; line-height: 1.55; color: var(--grey); max-width: 58ch; margin: 30px 0 46px; letter-spacing: -0.01em; }

/* panels: a frame with corner handles and a file-name tag */
.cc-panel { position: relative; border: 1px solid var(--frame); background: var(--panel); margin: 46px 0 30px; }
.cc-panel .h { position: absolute; width: 7px; height: 7px; background: #F2F2EE; }
.cc-panel .tl { top: -4px; left: -4px; } .cc-panel .tr { top: -4px; right: -4px; }
.cc-panel .bl { bottom: -4px; left: -4px; } .cc-panel .br { bottom: -4px; right: -4px; }
.cc-tag { position: absolute; top: -22px; left: -1px; font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  letter-spacing: 0.04em; padding: 2px 7px; background: #262626; color: var(--ink); }
.cc-tag.lime { background: var(--lime); color: var(--lime-ink); } .cc-tag.pink { background: var(--pink); color: #2B0F27; }
.cc-tag.red { background: var(--red); color: #2A0B07; } .cc-tag.amber { background: var(--amber); color: #2B1E05; }
.cc-tag.green { background: var(--green); color: #14240A; }
.cc-bar { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: var(--ink); padding: 10px 16px;
  border-bottom: 1px solid var(--frame); }
.cc-code { font-family: 'JetBrains Mono', monospace; font-size: 13px; line-height: 1.75; color: #D9D9D4; padding: 16px 22px 20px;
  white-space: pre; overflow-x: auto; }
.cc-code .k { color: #F2F2EE; } .cc-code .v { color: var(--pink); } .cc-code .c { color: var(--dim); }

/* score sliders */
.cc-sliders { padding: 20px 24px 10px; }
.cc-s { margin-bottom: 18px; }
.cc-s-top { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--ink); margin-bottom: 9px; }
.cc-s-top i { font-style: normal; color: var(--grey); }
.cc-track { position: relative; height: 1px; background: #4A4A47; }
.cc-fill { position: absolute; left: 0; top: 0; height: 1px; background: var(--lime); }
.cc-knob { position: absolute; top: -6px; width: 12px; height: 13px; background: #E8E8E3; margin-left: -6px; }
.cc-knob.best { background: var(--lime); }

/* dotted field */
.cc-field { font-family: 'JetBrains Mono', monospace; font-size: 13px; line-height: 1.32; color: var(--lime);
  padding: 14px 16px; white-space: pre; overflow: hidden; letter-spacing: 0.14em; }
.cc-field .m { color: #8FA466; } .cc-field .d { color: #48523A; }

/* input widget styled as a panel */
[data-testid="stTextArea"] label p { font-family: 'JetBrains Mono', monospace !important; font-size: 11.5px !important;
  letter-spacing: 0.04em; background: var(--lime); color: var(--lime-ink) !important; padding: 2px 7px; display: inline-block; }
[data-testid="stTextArea"] textarea { background: var(--panel) !important; color: var(--ink) !important;
  border: 1px solid var(--frame) !important; border-radius: 0 !important; font-size: 19px !important; line-height: 1.5 !important;
  padding: 18px 20px !important; caret-color: var(--lime); }
[data-testid="stTextArea"] textarea:focus { border-color: var(--lime) !important; box-shadow: none !important; }
[data-testid="stTextArea"] [data-baseweb="textarea"], [data-testid="stTextArea"] [data-baseweb="base-input"] {
  border: none !important; border-radius: 0 !important; background: transparent !important; }
[data-testid="InputInstructions"] { color: var(--dim) !important; }

/* buttons */
.stButton button { border-radius: 3px !important; font-size: 16px !important; font-weight: 500 !important; padding: 0.8rem 1.4rem !important; }
button[kind="primary"], [data-testid="stBaseButton-primary"] { background: var(--lime) !important; color: var(--lime-ink) !important;
  border: 1px solid var(--lime) !important; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background: #EAFBBE !important; }
button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled { background: #3A3F2E !important; color: #8D9473 !important; border-color: #3A3F2E !important; }
button[kind="secondary"], [data-testid="stBaseButton-secondary"] { background: #1C1C1C !important; color: var(--ink) !important;
  border: 1px solid var(--frame) !important; }
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover { border-color: var(--lime) !important; color: var(--lime) !important; }
button:focus-visible { outline: 2px solid var(--lime) !important; outline-offset: 3px; }
.cc-try { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--grey); margin: 18px 0 8px; }

/* status box */
[data-testid="stStatusWidget"], [data-testid="stExpander"] details { background: var(--panel) !important; border: 1px solid var(--frame) !important; border-radius: 0 !important; }

/* results */
.cc-sum { font-size: 30px; line-height: 1.15; letter-spacing: -0.03em; font-weight: 500; text-transform: uppercase; margin: 70px 0 0; }
.cc-sum em { font-style: normal; color: #9E9E99; }
.cc-res { padding: 24px 26px 18px; }
.cc-claim { font-size: 27px; line-height: 1.3; letter-spacing: -0.02em; font-weight: 500; margin: 0 0 6px; max-width: 34ch; }
.cc-claim.refuted span { text-decoration: line-through; text-decoration-color: var(--red); text-decoration-thickness: 3px; }
.cc-claim.supported span { background: linear-gradient(transparent 62%, rgba(185,231,122,.35) 62%); }
.cc-claim.nei span { text-decoration: underline wavy var(--amber); text-decoration-thickness: 2px; text-underline-offset: 7px; }
.cc-verdict { font-size: 17px; font-weight: 500; margin: 0 0 22px; }
.cc-verdict.supported { color: var(--green); } .cc-verdict.refuted { color: var(--red); } .cc-verdict.nei { color: var(--amber); }
.cc-cols { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); gap: 34px; }
.cc-q { font-size: 16.5px; line-height: 1.6; color: #D6D6D1; border-left: 2px solid var(--lime); padding-left: 14px; margin: 0 0 16px; max-width: 62ch; }
.cc-q a { display: block; margin-top: 4px; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--grey); text-decoration: none; }
.cc-q a:hover { color: var(--lime); }
.cc-none { color: var(--grey); font-size: 15.5px; }
.cc-judge-note { font-size: 14px; line-height: 1.55; color: var(--grey); margin: 4px 0 0; }
.cc-fc { font-size: 14.5px; line-height: 1.55; color: #D6D6D1; border-top: 1px dashed #3A3A38; padding-top: 12px; margin-top: 6px; }
.cc-fc a { color: var(--lime); }
.cc-empty { font-size: 18px; color: var(--grey); margin-top: 50px; }
.cc-foot { font-size: 14px; line-height: 1.6; color: var(--dim); margin-top: 70px; padding-top: 22px; border-top: 1px solid #262626; max-width: 80ch; }
.cc-foot a { color: var(--grey); }
@media (max-width: 760px) { .cc-cols { grid-template-columns: 1fr; } .cc-top { flex-direction: column; gap: 14px; margin-bottom: 40px; }
  .cc-claim { font-size: 22px; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""", unsafe_allow_html=True)

HANDLES = '<i class="h tl"></i><i class="h tr"></i><i class="h bl"></i><i class="h br"></i>'
VERDICTS = {
    "SUPPORTS": ("supported", "green", "Supported by the evidence", "SUPPORTED"),
    "REFUTES": ("refuted", "red", "Contradicted by the evidence", "REFUTED"),
    "NOT ENOUGH INFO": ("nei", "amber", "Not enough evidence to decide", "UNDECIDED"),
}
SAID = {"SUPPORTS": "true", "REFUTES": "false", "NOT ENOUGH INFO": "undecided"}
EXAMPLES = {
    "Eiffel Tower in Berlin": "The Eiffel Tower is in Berlin.",
    "Marie Curie paragraph": "Marie Curie won two Nobel Prizes. She was born in Paris.",
    "Everest's height": "Mount Everest is the tallest mountain on Earth.",
}
SCORES = [("V1  LLM ONLY", 0.585, False), ("V2.1  + WIKIPEDIA SEARCH", 0.702, False),
          ("V3  OUR CHECKER", 0.680, False), ("V3.1  COMBINED", 0.731, True)]


def esc(s):
    return html.escape(str(s))


def panel(tag, inner, tag_color="", bar=None):
    head = f'<div class="cc-bar">{esc(bar)}</div>' if bar else ""
    return f'<div class="cc-panel">{HANDLES}<span class="cc-tag {tag_color}">{esc(tag)}</span>{head}{inner}</div>'


def field(rows=13, cols=104):
    """A deterministic pattern of '+', '-' and '·' whose density flows like a wave field."""
    lines = []
    for y in range(rows):
        line = []
        for x in range(cols):
            v = (math.sin(x / 6.5 + y / 2.7) + math.sin(x / 3.1 - y / 4.3) * 0.6
                 + math.cos((x + y * 1.7) / 9.0) * 0.8 + math.sin(x * y / 37.0) * 0.35)
            if v > 0.9:
                line.append("+")
            elif v > 0.35:
                line.append('<span class="m">+</span>')
            elif v > -0.35:
                line.append('<span class="d">-</span>')
            else:
                line.append('<span class="d">·</span>')
        lines.append("".join(line))
    return '<div class="cc-field">' + "\n".join(lines) + "</div>"


PIPELINE_CODE = (
    '<div class="cc-code"><span class="k">claim</span>: {\n'
    '  <span class="k">split</span>:    <span class="v">"one fact per claim"</span>,\n'
    '  <span class="k">search</span>:   <span class="v">"wikipedia, by name + sentence"</span>,\n'
    '  <span class="k">evidence</span>: <span class="v">5</span>,\n'
    '  <span class="k">judges</span>: [\n'
    '    <span class="v">"gpt-oss-120b"</span>,\n'
    '    <span class="v">"deberta-v3, trained on FEVER"</span>\n'
    '  ],\n'
    '  <span class="k">rule</span>: <span class="v">"checker overrides at 95%"</span>\n'
    '}</div>'
)


def sliders():
    rows = []
    for name, score, best in SCORES:
        pct = score * 100
        rows.append(f'<div class="cc-s"><div class="cc-s-top">{esc(name)}<i>{score:.3f}</i></div>'
                    f'<div class="cc-track"><div class="cc-fill" style="width:{pct:.1f}%"></div>'
                    f'<div class="cc-knob{" best" if best else ""}" style="left:{pct:.1f}%"></div></div></div>')
    return '<div class="cc-sliders">' + "".join(rows) + "</div>"


def explain(r):
    conf = f"{r['checker_conf']:.0%}"
    if r["llm"] == r["checker"]:
        return f"Both judges agree. Our checker is {conf} sure."
    if r["verdict"] == r["checker"]:
        return (f"The language model said {SAID[r['llm']]}; our checker was {conf} sure it's "
                f"{SAID[r['checker']]}, which is enough to override it.")
    return (f"Our checker leaned {SAID[r['checker']]} at {conf}, not enough to override the language model, "
            f"which said {SAID[r['llm']]}.")


def judges(r):
    conf = r["checker_conf"] * 100
    return (f'<div class="cc-s"><div class="cc-s-top">LANGUAGE MODEL<i>{SAID[r["llm"]]}</i></div></div>'
            f'<div class="cc-s"><div class="cc-s-top">OUR CHECKER<i>{SAID[r["checker"]]}, {conf:.0f}%</i></div>'
            f'<div class="cc-track"><div class="cc-fill" style="width:{conf:.1f}%"></div>'
            f'<div class="cc-knob{" best" if conf >= 95 else ""}" style="left:{conf:.1f}%"></div></div></div>'
            f'<p class="cc-judge-note">{esc(explain(r))}</p>')


def readable(sentence):
    """Hide sentence fragments (e.g. '25 December 1642] - 31 March 1727 [O.S.') from the display."""
    letters = sum(ch.isalpha() for ch in sentence)
    return (len(sentence.split()) >= 5 and letters / max(len(sentence), 1) > 0.6
            and sentence.count("[") == sentence.count("]") and sentence.count("(") == sentence.count(")"))


def result_panel(i, r):
    cls, color, label, tag = VERDICTS[r["verdict"]]
    shown = [ev for ev in r["evidence"] if readable(ev["sentence"])][:3] or r["evidence"][:3]
    quotes = "".join(f'<p class="cc-q">{esc(ev["sentence"])}<a href="{esc(ev["url"])}" target="_blank" '
                     f'rel="noopener">wikipedia / {esc(ev["title"])}</a></p>' for ev in shown)
    if not quotes:
        quotes = '<p class="cc-none">No relevant Wikipedia article was found for this claim.</p>'
    fcs = "".join(f'<p class="cc-fc"><b>{esc(fc["publisher"])}</b> rated a similar claim as '
                  f'<b>{esc(fc["rating"])}</b>. <a href="{esc(fc["url"])}" target="_blank" rel="noopener">Read it</a></p>'
                  for fc in r["fact_checks"])
    inner = (f'<div class="cc-res"><p class="cc-claim {cls}"><span>{esc(r["claim"])}</span></p>'
             f'<p class="cc-verdict {cls}">{label}</p>'
             f'<div class="cc-cols"><div>{quotes}</div><div>{judges(r)}{fcs}</div></div></div>')
    return panel(f"CLAIM_{i:02d}.{tag}", inner, color)


@st.cache_resource(show_spinner="Loading the models. This takes about a minute the first time.")
def load_pipeline():
    return ClaimCheckPipeline()


def use_example(example):
    st.session_state.text = example  # runs before the page redraws, so the text box shows the example


# ---------------------------------------------------------------- page
st.markdown(
    '<div class="cc-top"><div class="cc-word">ClaimCheck<sup>v3.1</sup></div>'
    '<div class="cc-meta"><b></b>Evaluated on 300 FEVER claims<br><span>Macro-F1 0.731</span></div>'
    '<a class="cc-cta" href="https://github.com/hiir-21/claimcheck" target="_blank" rel="noopener">See how it works</a></div>'
    '<h1 class="cc-h1">Paste a claim.<em>Read the evidence.</em></h1>'
    '<p class="cc-lede">ClaimCheck splits your text into single facts, searches Wikipedia for each one, and lets two judges, '
    'a large language model and a model trained on 28,000 FEVER examples, weigh the evidence. Every verdict shows its sources.</p>',
    unsafe_allow_html=True)

if "text" not in st.session_state:
    st.session_state.text = ""

left, gap, right = st.columns([1.35, 0.08, 1])
with left:
    text = st.text_area("INPUT.TXT", key="text", height=170, max_chars=800,
                        placeholder="The Great Wall of China is visible from space.")
    check = st.button("Check claims", type="primary", disabled=not text.strip())
    st.markdown('<p class="cc-try">or load an example</p>', unsafe_allow_html=True)
    ex_cols = st.columns(len(EXAMPLES))
    for col, (label, example) in zip(ex_cols, EXAMPLES.items()):
        col.button(label, key=f"ex-{label}", on_click=use_example, args=(example,), use_container_width=True)
with right:
    st.markdown(panel("SCORES.LOG", sliders(), "pink"), unsafe_allow_html=True)

if check:
    pipeline = load_pipeline()
    try:
        with st.status("Reading your text", expanded=False) as status:
            claims = pipeline.split(text)
            results = []
            for i, claim in enumerate(claims, 1):
                status.update(label=f"Checking claim {i} of {len(claims)} against Wikipedia")
                results.append(pipeline.check(claim))
            status.update(label="Done", state="complete")
    except DailyLimitReached:
        st.error("The language model's free daily limit has been reached. Checking will work again tomorrow.")
        st.stop()

    if not results:
        st.markdown('<p class="cc-empty">There is nothing to fact-check here. Opinions, questions and predictions '
                    "can't be checked against an encyclopedia, so try a statement of fact.</p>", unsafe_allow_html=True)
    else:
        n = len(results)
        counts = {k: sum(r["verdict"] == k for r in results) for k in VERDICTS}
        words = {"SUPPORTS": "supported", "REFUTES": "contradicted", "NOT ENOUGH INFO": "undecided"}
        detail = ", ".join(f"{c} {words[k]}" for k, c in counts.items() if c)
        st.markdown(f'<p class="cc-sum">{n} claim{"s" if n != 1 else ""} checked.<em> {esc(detail)}.</em></p>'
                    + "".join(result_panel(i, r) for i, r in enumerate(results, 1)), unsafe_allow_html=True)
else:
    st.markdown(panel("EVIDENCE.FIELD", field(), "lime"), unsafe_allow_html=True)

st.markdown('<p class="cc-foot">ClaimCheck is a student research project and can be wrong, so read the sources before '
            'relying on a verdict. It checks facts against Wikipedia, so very recent events may be missing. '
            '<a href="https://github.com/hiir-21/claimcheck" target="_blank" rel="noopener">Code and evaluation on GitHub</a>. '
            '<a href="https://huggingface.co/hiir21/claimcheck-deberta-v3-fever" target="_blank" rel="noopener">The trained checker on Hugging Face</a>.</p>',
            unsafe_allow_html=True)
