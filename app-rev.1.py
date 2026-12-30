import streamlit as st
import librosa
import numpy as np
import pandas as pd
import subprocess
import tempfile
from pathlib import Path

st.set_page_config(page_title="Ανάλυση Συναισθημάτων Απαγγελίας", layout="wide")
st.title("🎙️ Προοδευτική Ανάλυση Συναισθημάτων Φωνής")

uploaded_file = st.file_uploader("Ανέβασε το ηχητικό αρχείο (.wav, .mp3, .m4a)", type=["wav", "mp3", "m4a"])
window_sec = st.slider("Διάρκεια παραθύρου ανάλυσης (δευτερόλεπτα)", 5, 30, 15)

def load_audio_with_ffmpeg(uploaded_file, target_sr=16000):
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = Path(tmp_dir) / uploaded_file.name
        wav_path = Path(tmp_dir) / "converted.wav"
        
        # Αποθήκευση του ανεβασμένου αρχείου προσωρινά
        input_path.write_bytes(uploaded_file.getvalue())
        
        # Μετατροπή σε μονοφωνικό WAV 16kHz μέσω FFmpeg
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(input_path), "-ar", str(target_sr), "-ac", "1", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        y, sr = librosa.load(wav_path, sr=target_sr)
        return y, sr

def analyze_segment(y, sr):
    rms = np.mean(librosa.feature.rms(y=y))
    cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
    rms_std = np.std(librosa.feature.rms(y=y))
    return rms, cent, zcr, rms_std

if uploaded_file is not None:
    st.audio(uploaded_file)
    with st.spinner("Γίνεται μετατροπή και ανάλυση της χροιάς..."):
        y, sr = load_audio_with_ffmpeg(uploaded_file, target_sr=16000)
        total_duration = librosa.get_duration(y=y, sr=sr)
        
        segments = []
        for start in range(0, int(total_duration), window_sec):
            end = min(start + window_sec, int(total_duration))
            if end - start < 2:
                continue
            y_seg = y[int(start * sr):int(end * sr)]
            rms, cent, zcr, rms_std = analyze_segment(y_seg, sr)
            segments.append({
                "Χρόνος (δευτ.)": f"{start//60:02d}:{start%60:02d}",
                "start_sec": start,
                "rms": rms, "cent": cent, "zcr": zcr, "rms_std": rms_std
            })
        
        df = pd.DataFrame(segments)
        
        # Κανονικοποίηση δεικτών (0 έως 1) βάσει της δικής σου φωνής στο αρχείο
        for col in ["rms", "cent", "zcr", "rms_std"]:
            df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-6)
        
        # Υπολογισμός σκορ για τα 5 συναισθήματα
        df["Θυμός"] = 0.6 * df["rms"] + 0.4 * df["cent"]
        df["Νευρικότητα"] = 0.5 * df["zcr"] + 0.5 * df["rms_std"]
        df["Ενδιαφέρον"] = 0.5 * df["rms_std"] + 0.3 * df["cent"] + 0.2 * df["rms"]
        df["Λύπη"] = (1 - df["rms"]) * 0.6 + (1 - df["cent"]) * 0.4
        df["Αδιαφορία"] = (1 - df["rms_std"]) * 0.7 + (1 - df["zcr"]) * 0.3
        
        emotions = ["Λύπη", "Νευρικότητα", "Θυμός", "Αδιαφορία", "Ενδιαφέρον"]
        df["Κυρίαρχο Συναίσθημα"] = df[emotions].idxmax(axis=1)

        st.subheader("📈 Προοδευτική Εξέλιξη ανά Ψαλμό / Χρονικό Τμήμα")
        st.line_chart(df.set_index("Χρόνος (δευτ.)")[emotions])
        
        st.subheader("📋 Αναλυτικός Πίνακας Τμημάτων")
        st.dataframe(df[["Χρόνος (δευτ.)", "Κυρίαρχο Συναίσθημα"] + emotions].style.highlight_max(subset=emotions, axis=1))
