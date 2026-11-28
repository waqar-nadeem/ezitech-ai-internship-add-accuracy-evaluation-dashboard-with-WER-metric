"""
CargoLink Logistics – Voice Note Assistant
Task 4: Accuracy Evaluation Dashboard with WER Metric
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from transcription import process_uploaded_audio, LOG_FILE, TEMP_DIR

st.set_page_config(
    page_title="CargoLink Voice Note Assistant",
    page_icon="🚛",
    layout="wide",
)

st.title("🚛 CargoLink Voice Note Assistant")
st.caption("Task 4 – Accuracy Evaluation Dashboard with WER Metric")

tab1, tab2 = st.tabs(["🎙️ Voice Note Transcription", "📊 Evaluation Dashboard"])

# ─────────────────────────────────────────────────────────────
# Tab 1 – Existing transcription UI
# ─────────────────────────────────────────────────────────────
with tab1:
    st.markdown(
        """
        Upload a short voice note from a driver or coordinator.  
        The app will transcribe it locally with OpenAI Whisper and show the raw text below.
        """
    )

    with st.sidebar:
        st.header("About")
        st.markdown(
            """
            **Architecture:** Local Whisper (`base` model)  
            **Logging:** `logs/transcription.log`  
            **Temp storage:** `temp/` (auto-deleted after processing)
            """
        )
        st.markdown("---")
        st.markdown("Run `python generate_eval_dataset.py` to populate the Evaluation tab.")

    uploaded_file = st.file_uploader(
        "Upload voice note (.wav, .mp3, .m4a, .ogg, .flac, .webm)",
        type=["wav", "mp3", "m4a", "ogg", "flac", "webm"],
        help="Short voice notes work best. The file is stored temporarily and deleted after transcription.",
    )

    if uploaded_file is not None:
        st.audio(uploaded_file, format=f"audio/{Path(uploaded_file.name).suffix[1:]}")

        col1, col2 = st.columns([1, 3])
        with col1:
            language = st.selectbox(
                "Language (optional)",
                options=[None, "en", "es", "fr", "de", "ur", "hi", "ar"],
                format_func=lambda x: "Auto-detect" if x is None else x,
            )
        with col2:
            st.write("")
            transcribe_btn = st.button("Transcribe", type="primary", use_container_width=True)

        if transcribe_btn:
            with st.spinner("Transcribing with Whisper… this may take a few seconds on first run."):
                try:
                    transcript, meta = process_uploaded_audio(uploaded_file, language=language)
                    st.success("Transcription complete")
                    st.subheader("Raw Transcript")
                    st.text_area(
                        "Transcript",
                        value=transcript or "(empty)",
                        height=200,
                        label_visibility="collapsed",
                    )
                    with st.expander("Metadata"):
                        st.json(meta)
                except Exception as e:
                    st.error(f"Transcription failed: {e}")
                    st.info("Check `logs/transcription.log` for details.")

# ─────────────────────────────────────────────────────────────
# Tab 2 – Evaluation Dashboard (WER)
# ─────────────────────────────────────────────────────────────
with tab2:
    st.header("Accuracy Evaluation Dashboard (WER)")
    st.markdown(
        """
        Word Error Rate measured on **synthetic logistics voice notes** generated with gTTS  
        and transcribed by the same local Whisper pipeline used in production.
        """
    )

    results_path = Path("evaluation_results.csv")

    if not results_path.exists():
        st.warning("No evaluation results found yet.")
        st.markdown("### How to generate the evaluation data")
        st.code("python generate_eval_dataset.py", language="bash")
        st.info(
            "This will create 12 synthetic .mp3 files, run Whisper on each, "
            "compute WER with jiwer, and save `evaluation_results.csv`."
        )
    else:
        df = pd.read_csv(results_path)

        # Overall metrics
        avg_wer = df["wer"].mean()
        best_wer = df["wer"].min()
        worst_wer = df["wer"].max()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Samples", len(df))
        col2.metric("Average WER", f"{avg_wer:.2%}")
        col3.metric("Best WER", f"{best_wer:.2%}")
        col4.metric("Worst WER", f"{worst_wer:.2%}")

        st.markdown("---")

        # Bar chart
        fig = px.bar(
            df,
            x="filename",
            y="wer",
            title="Word Error Rate per Sample",
            labels={"wer": "WER", "filename": "Sample"},
            color="wer",
            color_continuous_scale="RdYlGn_r",
            text=df["wer"].apply(lambda x: f"{x:.1%}"),
        )
        fig.update_traces(textposition="outside")
        fig.add_hline(
            y=avg_wer,
            line_dash="dash",
            line_color="blue",
            annotation_text=f"Average: {avg_wer:.2%}",
            annotation_position="top right",
        )
        fig.update_layout(yaxis_tickformat=".0%", height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Detailed table
        st.subheader("Detailed Results")
        display_df = df.copy()
        display_df["wer"] = display_df["wer"].apply(lambda x: f"{x:.2%}")
        st.dataframe(
            display_df[["filename", "reference", "hypothesis", "wer"]],
            use_container_width=True,
            height=420,
        )

        # Download CSV
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download results as CSV",
            data=csv_bytes,
            file_name="cargolink_wer_evaluation.csv",
            mime="text/csv",
            type="primary",
        )

st.markdown("---")
st.caption(
    f"Temp dir: `{TEMP_DIR}` · Log file: `{LOG_FILE}` · "
    "Audio files are deleted immediately after processing."
)
