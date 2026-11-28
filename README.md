# CargoLink Voice Note Assistant – Task 4  
**Accuracy Evaluation Dashboard with WER Metric**

**Intern:** Waqar Nadeem  
**Client:** CargoLink Logistics  
**Technology:** Artificial Intelligence  
**Level:** Advanced  

---

## What this task delivers

A complete evaluation pipeline that:

1. Generates **12 synthetic logistics voice notes** with known transcripts using **gTTS**
2. Runs the existing **local Whisper** transcription pipeline on each file
3. Computes **Word Error Rate (WER)** with the **jiwer** library
4. Displays results in a clean Streamlit **Evaluation** tab:
   - Bar chart of WER per sample + overall average line (Plotly)
   - Table showing filename, reference text, hypothesis, and WER
   - Downloadable CSV of the raw results

This is Task 4 of the CargoLink Voice Note Assistant project.

| Task | Focus |
|------|-------|
| 1 | Whisper transcription pipeline |
| 2 | LLM-driven action extraction (function calling) |
| 3 | Confirmation UI for editing & approving actions |
| **4** | **Accuracy evaluation dashboard with WER (this repo)** |
| 5 | Secure CI/CD + hand-over package |

---

## Project structure

```
cargolink-wer-evaluation/
├── app.py                      # Streamlit app (Transcription + Evaluation tabs)
├── transcription.py            # Whisper pipeline (reused from Task 1)
├── generate_eval_dataset.py    # Creates synthetic audio + computes WER
├── requirements.txt
├── README.md
├── evaluation_results.csv      # Generated after running the script
├── synthetic_audio/            # Generated .mp3 files
├── logs/
└── temp/
```

---

## Quick start

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic dataset + compute WER (first run downloads Whisper model)
python generate_eval_dataset.py

# 4. Launch the app
streamlit run app.py
```

Open the **Evaluation Dashboard** tab to see the chart, table, and download button.

---

## How the evaluation works

1. `generate_eval_dataset.py` uses **gTTS** to synthesise 12 short logistics voice notes from carefully chosen sample sentences.
2. Each audio file is transcribed with the same local Whisper (`base`) model used in production.
3. **jiwer** calculates Word Error Rate between the known reference text and the Whisper hypothesis.
4. Results are written to `evaluation_results.csv`.
5. The Streamlit Evaluation tab visualises the data with Plotly and provides a CSV download.

### Sample sentences (logistics domain)
Examples include pickup scheduling, status updates, temperature checks, overtime requests, etc., so the evaluation reflects real CargoLink use cases.

---

## Mentor checklist mapping

| Criterion | How it is satisfied |
|-----------|---------------------|
| A script creates at least 10 synthetic audio files with known transcripts | `generate_eval_dataset.py` creates 12 `.mp3` files via gTTS |
| WER is calculated for each file and the average is shown on a chart | jiwer + Plotly bar chart with average horizontal line |
| Dashboard includes a table of file name, reference text, hypothesis, and WER | `st.dataframe` in the Evaluation tab |
| Downloadable CSV of the raw results | `st.download_button` |

---

## Tools used

- **Python**
- **gTTS** – text-to-speech for synthetic dataset generation
- **openai-whisper** – local speech-to-text (same pipeline as production)
- **jiwer** – Word Error Rate calculation
- **Streamlit** – interactive dashboard
- **Plotly** – bar chart visualisation
- **pandas** – results handling
- **GitHub** – version control

---

## Short note on what I did and why

I built a self-contained evaluation pipeline that measures the accuracy of the existing Whisper transcription module on realistic logistics voice notes.  

Using gTTS guarantees we have perfect reference transcripts, which is essential for a reliable WER calculation. The results are visualised in a dedicated Streamlit tab so mentors (and future maintainers) can instantly see per-sample performance and the overall average. Everything is reproducible with a single command (`python generate_eval_dataset.py`).

This evaluation step gives CargoLink confidence in the speech-to-text quality before the system is used for real driver and coordinator voice notes.

---

*Ezitech Software House – CargoLink Logistics internship · Task 4*
