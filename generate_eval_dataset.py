"""
Generate synthetic audio-text pairs with gTTS, transcribe with Whisper,
and compute Word Error Rate (WER) using jiwer.

This script creates at least 10 logistics-themed voice notes,
runs the existing transcription pipeline, and saves results to CSV.
"""

from pathlib import Path
import pandas as pd
from gtts import gTTS
from jiwer import wer
from transcription import transcribe_audio

# Logistics-themed sample sentences (12 samples)
SAMPLES = [
    "Please schedule a pickup for shipment CL four five six at warehouse B tomorrow morning.",
    "Update the status of delivery number seven eight nine to delayed due to traffic.",
    "Confirm arrival of the refrigerated container at the Karachi port by five PM.",
    "Driver needs to report fuel stop on motorway M two near Lahore interchange.",
    "Cancel the empty return trip scheduled for Friday and rebook for Monday.",
    "Urgent action required for damaged goods on route from Multan to Islamabad.",
    "Please assign a new vehicle for the high priority pharmaceutical shipment.",
    "Coordinate with the warehouse team for loading of twenty pallets this evening.",
    "Mark the invoice as paid after successful delivery confirmation from the client.",
    "Request overtime approval for the night shift drivers on the northern route.",
    "Check temperature logs for the cold chain shipment every two hours.",
    "Notify the customer that the package will arrive three hours later than planned.",
]

OUTPUT_DIR = Path("synthetic_audio")
RESULTS_CSV = Path("evaluation_results.csv")


def generate_audio():
    """Create synthetic .mp3 files from the sample sentences using gTTS."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    audio_files = []
    for i, text in enumerate(SAMPLES, 1):
        filename = OUTPUT_DIR / f"sample_{i:02d}.mp3"
        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(str(filename))
        audio_files.append((filename, text))
        print(f"Generated: {filename.name}")
    return audio_files


def run_evaluation(audio_files):
    """Transcribe each file and compute WER against the reference text."""
    results = []
    for path, reference in audio_files:
        print(f"Transcribing {path.name}...")
        try:
            hypothesis, _ = transcribe_audio(path, language="en")
            error = wer(reference.lower(), hypothesis.lower())
        except Exception as e:
            hypothesis = f"ERROR: {e}"
            error = 1.0
        results.append({
            "filename": path.name,
            "reference": reference,
            "hypothesis": hypothesis,
            "wer": round(error, 4),
        })
        print(f"  WER = {error:.4f}")
    return results


def main():
    print("=== Generating synthetic audio with gTTS ===")
    audio_files = generate_audio()

    print("\n=== Running Whisper transcription + WER calculation ===")
    results = run_evaluation(audio_files)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nResults saved to {RESULTS_CSV}")
    print(f"Number of samples : {len(df)}")
    print(f"Average WER       : {df['wer'].mean():.4f} ({df['wer'].mean():.2%})")
    print(f"Best WER          : {df['wer'].min():.4f}")
    print(f"Worst WER         : {df['wer'].max():.4f}")


if __name__ == "__main__":
    main()
