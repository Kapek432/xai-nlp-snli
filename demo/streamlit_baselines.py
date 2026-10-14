"""Minimal Streamlit demo for TF-IDF + logistic regression baselines.

Run from the project root:

    uv run streamlit run demo/streamlit_baselines.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.tfidf_lr import TfidfLogRegBaseline  # noqa: E402
from common.interface import Explanation  # noqa: E402

MODELS_DIR = ROOT / "models" / "baselines"
MODEL_FILES = {
    "SST-2 (TF-IDF + LR)": ("sst2", MODELS_DIR / "sst2_tfidf_lr.joblib"),
    "SNLI para (TF-IDF + LR)": ("snli_pair", MODELS_DIR / "snli_tfidf_lr.joblib"),
    "SNLI tylko hipoteza (TF-IDF + LR)": (
        "snli_hypothesis",
        MODELS_DIR / "snli_hypothesis_only_tfidf_lr.joblib",
    ),
}

SST2_EXAMPLES = [
    "This movie was absolutely wonderful and full of heart.",
    "A dull, predictable mess that wastes every minute.",
    "Not a bad film, but it never quite takes off.",
]
SNLI_EXAMPLES = [
    (
        "A man plays guitar on stage.",
        "Someone is performing music.",
    ),
    (
        "A man plays guitar on stage.",
        "A man is sleeping in his bed.",
    ),
]


@st.cache_resource(show_spinner=False)
def load_model(path_str: str) -> TfidfLogRegBaseline:
    """Load a persisted baseline once per Streamlit session."""
    return TfidfLogRegBaseline.load(path_str)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def highlight_text(text: str, explanation: Explanation, *, segment: str | None = None) -> str:
    """Highlight unigram features that appear in ``text`` (order-preserving)."""
    scores = {
        item.word.lower(): float(item.importance)
        for item in explanation.attributions
        if " " not in item.word and (segment is None or item.segment in {None, segment, "text"})
    }
    if not scores:
        return text
    max_abs = max(abs(value) for value in scores.values()) or 1.0
    tokens = _tokenize(text)
    parts: list[str] = []
    for index, token in enumerate(tokens):
        key = token.lower()
        if index > 0 and re.match(r"\w", token):
            parts.append(" ")
        if key in scores:
            score = scores[key]
            intensity = abs(score) / max_abs
            if score >= 0:
                color = f"rgba(0, 128, 0, {0.15 + 0.55 * intensity:.2f})"
            else:
                color = f"rgba(178, 34, 34, {0.15 + 0.55 * intensity:.2f})"
            parts.append(
                f'<span style="background-color:{color}; padding:1px 3px; '
                f'border-radius:3px;">{token}</span>'
            )
        else:
            parts.append(token)
    return "".join(parts)


def top_features_frame(explanation: Explanation, top_k: int = 15) -> pd.DataFrame:
    rows = [
        {
            "feature": item.word,
            "importance": item.importance,
            "segment": item.segment or "",
        }
        for item in explanation.attributions[:top_k]
    ]
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="XAI baselines demo", layout="wide")
    st.title("Demo: TF-IDF + regresja logistyczna")
    st.caption(
        "Minimalne UI. Zielony = wspiera przewidzianą klasę, "
        "czerwony = działa przeciw. Podświetlane są dopasowane unigramy; "
        "pełna lista cech (także n-gramy) jest w tabeli / wykresie."
    )

    missing = [label for label, (_, path) in MODEL_FILES.items() if not path.exists()]
    if missing:
        st.error(
            "Brak zapisanych modeli. Uruchom najpierw:\n\n"
            "`uv run python scripts/train_baselines.py`\n\n"
            f"Missing: {', '.join(missing)}"
        )
        st.stop()

    model_label = st.sidebar.selectbox("Model", list(MODEL_FILES.keys()))
    mode, model_path = MODEL_FILES[model_label]
    top_k = st.sidebar.slider("Top-k cech w wyjaśnieniu", min_value=5, max_value=30, value=12)
    model = load_model(str(model_path))

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Tryb:** `{model.mode}`")
    st.sidebar.markdown(f"**Klasy:** {model.label_names}")

    if mode == "sst2":
        example = st.selectbox("Przykład (opcjonalnie)", ["(własny tekst)"] + SST2_EXAMPLES)
        default = "" if example == "(własny tekst)" else example
        text = st.text_area("Zdanie (SST-2)", value=default, height=100)
        run = st.button("Wyjaśnij", type="primary")
        if run:
            if not text.strip():
                st.warning("Podaj zdanie.")
                st.stop()
            probs = model.predict_proba([text])[0]
            explanation = model.explain_linear(text, top_k=top_k)
            _render_result(
                explanation=explanation,
                probs=probs,
                label_names=model.label_names,
                sst2_text=text,
            )
    else:
        example = st.selectbox(
            "Przykład (opcjonalnie)",
            ["(własny tekst)"] + [f"P: {p} | H: {h}" for p, h in SNLI_EXAMPLES],
        )
        if example == "(własny tekst)":
            premise_default, hypothesis_default = "", ""
        else:
            index = ["(własny tekst)"] + [f"P: {p} | H: {h}" for p, h in SNLI_EXAMPLES]
            pair = SNLI_EXAMPLES[index.index(example) - 1]
            premise_default, hypothesis_default = pair
        col_p, col_h = st.columns(2)
        with col_p:
            premise = st.text_area("Premise", value=premise_default, height=120)
        with col_h:
            hypothesis = st.text_area("Hypothesis", value=hypothesis_default, height=120)
        run = st.button("Wyjaśnij", type="primary")
        if run:
            if not premise.strip() or not hypothesis.strip():
                st.warning("Podaj premise i hypothesis.")
                st.stop()
            pair = (premise, hypothesis)
            probs = model.predict_proba([pair])[0]
            explanation = model.explain_linear(pair, top_k=top_k)
            _render_result(
                explanation=explanation,
                probs=probs,
                label_names=model.label_names,
                premise=premise,
                hypothesis=hypothesis,
                hypothesis_only=(mode == "snli_hypothesis"),
            )


def _render_result(
    *,
    explanation: Explanation,
    probs,
    label_names: dict[int, str],
    sst2_text: str | None = None,
    premise: str | None = None,
    hypothesis: str | None = None,
    hypothesis_only: bool = False,
) -> None:
    pred = explanation.predicted_label
    st.subheader(f"Predykcja: **{pred}**")
    prob_frame = pd.DataFrame(
        {
            "label": [label_names[index] for index in range(len(probs))],
            "probability": probs,
        }
    )
    st.bar_chart(prob_frame.set_index("label"))

    st.markdown("#### Podświetlenie unigramów w tekście")
    if sst2_text is not None:
        st.markdown(highlight_text(sst2_text, explanation, segment="text"), unsafe_allow_html=True)
    else:
        assert premise is not None and hypothesis is not None
        if hypothesis_only:
            st.markdown("**Hypothesis** (model nie widzi premise)")
            st.markdown(
                highlight_text(hypothesis, explanation, segment="hypothesis"),
                unsafe_allow_html=True,
            )
            st.caption(f"Premise (ignorowane przez model): {premise}")
        else:
            st.markdown("**Premise**")
            st.markdown(
                highlight_text(premise, explanation, segment="premise"),
                unsafe_allow_html=True,
            )
            st.markdown("**Hypothesis**")
            st.markdown(
                highlight_text(hypothesis, explanation, segment="hypothesis"),
                unsafe_allow_html=True,
            )

    st.markdown("#### Top cechy (współczynnik × TF-IDF)")
    frame = top_features_frame(explanation)
    if frame.empty:
        st.info("Brak aktywnych cech TF-IDF dla tego wejścia.")
        return
    chart_frame = frame.set_index("feature")[["importance"]]
    st.bar_chart(chart_frame)
    st.dataframe(frame, width="stretch")


if __name__ == "__main__":
    main()
