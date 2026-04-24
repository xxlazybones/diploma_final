"""
================================================================================
STREAMLIT APP — Suicidal Ideation Detection
================================================================================
Run:  streamlit run app.py
================================================================================
"""

import streamlit as st
import json
import time
from pathlib import Path
from inference import SuicidalDetector

# ─────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────

MODEL_DIR = "./model_output"
APP_TITLE = "Детектор суицидальных настроений"
APP_SUBTITLE = "Классификация текстов на наличие суицидальных мыслей"

# ─────────────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #888;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    .result-suicidal {
        background: linear-gradient(135deg, #ff4b4b22, #ff6b6b11);
        border: 2px solid #ff4b4b;
    }
    .result-safe {
        background: linear-gradient(135deg, #00c85322, #00e67611);
        border: 2px solid #00c853;
    }
    .metric-big {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #999;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .disclaimer {
        font-size: 0.8rem;
        color: #999;
        padding: 1rem;
        border: 1px solid #333;
        border-radius: 8px;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# LOAD MODEL (cached)
# ─────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    return SuicidalDetector(MODEL_DIR)


try:
    detector = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)


# ─────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Настройки")

    if model_loaded:
        config = detector.config
        st.success(f"Модель загружена")
        st.markdown(f"**Модель:** `{config['model_name']}`")
        st.markdown(f"**Порог:** `{detector.threshold:.4f}`")

        # Allow threshold adjustment
        custom_threshold = st.slider(
            "Порог классификации",
            min_value=0.1,
            max_value=0.9,
            value=float(detector.threshold),
            step=0.01,
            help="Ниже порог → больше recall (ловим больше суицидальных), выше порог → больше precision (меньше ложных срабатываний)",
        )

        if custom_threshold != detector.threshold:
            detector.threshold = custom_threshold
            st.info(f"Порог изменён на {custom_threshold:.3f}")

        # CV metrics
        if "cv_metrics" in config:
            st.markdown("---")
            st.markdown("### 📊 Метрики CV")
            cv = config["cv_metrics"]
            st.metric("ROC-AUC", f"{cv['roc_auc_mean']:.3f} ± {cv['roc_auc_std']:.3f}")
            st.metric("F1-Score", f"{cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}")
            st.metric("Recall", f"{cv['recall_mean']:.3f} ± {cv['recall_std']:.3f}")
            st.metric("Precision", f"{cv['precision_mean']:.3f} ± {cv['precision_std']:.3f}")
    else:
        st.error(f"Ошибка загрузки модели: {model_error}")

    st.markdown("---")
    st.markdown(
        '<div class="disclaimer">'
        "⚠️ Это исследовательский инструмент. Не заменяет профессиональную помощь. "
        "При подозрении на суицидальный кризис обратитесь к специалисту."
        "</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────

st.markdown(f'<div class="main-header">{APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">{APP_SUBTITLE}</div>', unsafe_allow_html=True)

if not model_loaded:
    st.error("Модель не загружена. Проверьте путь к модели и зависимости.")
    st.stop()

# Input tabs
tab1, tab2 = st.tabs(["📝 Один текст", "📄 Пакетный анализ"])

with tab1:
    text_input = st.text_area(
        "Введите текст для анализа:",
        height=150,
        placeholder="Введите текст на русском, казахском или другом языке...",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_btn = st.button("🔍 Анализ", type="primary", use_container_width=True)

    if analyze_btn and text_input.strip():
        with st.spinner("Анализ текста..."):
            start = time.time()
            result = detector.predict(text_input)
            elapsed = time.time() - start

        is_sui = result["is_suicidal"]
        css_class = "result-suicidal" if is_sui else "result-safe"
        icon = "🔴" if is_sui else "🟢"
        label_ru = "СУИЦИДАЛЬНЫЙ" if is_sui else "НЕ СУИЦИДАЛЬНЫЙ"

        st.markdown(
            f'<div class="result-box {css_class}">'
            f'<span class="metric-big">{icon} {label_ru}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Уверенность", f"{result['confidence']*100:.1f}%")
        with col_b:
            st.metric("P(суицидальный)", f"{result['probability_suicidal']:.4f}")
        with col_c:
            st.metric("Порог", f"{result['threshold_used']:.4f}")
        with col_d:
            st.metric("Время", f"{elapsed*1000:.0f} мс")

    elif analyze_btn:
        st.warning("Введите текст для анализа.")


with tab2:
    st.markdown("Загрузите CSV файл с колонкой `text` для пакетной классификации.")

    uploaded_file = st.file_uploader("Выберите CSV файл", type=["csv"])

    if uploaded_file:
        import pandas as pd
        df_upload = pd.read_csv(uploaded_file)

        if "text" not in df_upload.columns:
            st.error("CSV должен содержать колонку `text`")
        else:
            st.write(f"Загружено {len(df_upload)} текстов")
            st.dataframe(df_upload.head())

            if st.button("🚀 Классифицировать все", type="primary"):
                progress = st.progress(0)
                texts = df_upload["text"].tolist()

                results = []
                batch_size = 32
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    batch_results = detector.predict_batch(batch, batch_size=batch_size)
                    results.extend(batch_results)
                    progress.progress(min(1.0, (i + batch_size) / len(texts)))

                df_upload["prediction"] = [r["label"] for r in results]
                df_upload["confidence"] = [r["confidence"] for r in results]
                df_upload["prob_suicidal"] = [r["probability_suicidal"] for r in results]

                st.success("Классификация завершена!")

                # Summary
                n_sui = sum(1 for r in results if r["is_suicidal"])
                n_non = len(results) - n_sui

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Всего", len(results))
                with col2:
                    st.metric("🔴 Суицидальных", n_sui)
                with col3:
                    st.metric("🟢 Не суицидальных", n_non)

                st.dataframe(df_upload)

                # Download
                csv_out = df_upload.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Скачать результаты (CSV)",
                    csv_out,
                    "classified_results.csv",
                    "text/csv",
                )
