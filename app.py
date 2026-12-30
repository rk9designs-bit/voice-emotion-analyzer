import streamlit as st
import librosa
import numpy as np
import pandas as pd
import subprocess
import tempfile
from pathlib import Path

st.set_page_config(page_title="Ανάλυση Συναισθημάτων Απαγγελίας", layout="wide")
st.title("🎙️ Προοδευτική Ανάλυση & Μίξη Συναισθημάτων Φωνής")

# Πλαϊνή μπάρα ρυθμίσεων
st.sidebar.header("⚙️ Ρυθμίσεις Ανάλυσης")
mode = st.sidebar.radio(
    "Τρόπος τεμαχισμού ήχου:",
    ["Αυτόματος εντοπισμός παύσεων ", "Σταθερά χρονικά παράθυρα"]
)

if mode == "Αυτόματος εντοπισμός παύσεων":
    top_db = st.sidebar.slider("Ευαισθησία σιωπής (dB)", 20, 60, 35, help="Χαμηλότερο = πιάνει παύσεις ακόμα κι αν υπάρχει λίγο φύσημα χώρου")
    min_pause_sec = st.sidebar.slider("Ελάχιστη παύση αλλαγής (δευτ.)", 0.5, 5.0, 1.5, 0.1)
else:
    window_sec = st.sidebar.slider("Διάρκεια παραθύρου (δευτ.)", 5, 30, 15)

uploaded_file = st.file_uploader("Ανέβασε το ηχητικό αρχείο (.wav, .mp3, .m4a)", type=["wav", "mp3", "m4a"])

def load_audio_with_ffmpeg(uploaded_file, target_sr=16000):
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = Path(tmp_dir) / uploaded_file.name
        wav_path = Path(tmp_dir) / "converted.wav"
        input_path.write_bytes(uploaded_file.getvalue())
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(input_path), "-ar", str(target_sr), "-ac", "1", str(wav_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        y, sr = librosa.load(wav_path, sr=target_sr)
        return y, sr

def get_segments_by_pauses(y, sr, top_db=35, min_pause_sec=1.5):
    # Εντοπισμός μη-σιωπηλών διαστημάτων
    non_silent = librosa.effects.split(y, top_db=top_db)
    if len(non_silent) == 0:
        return [(0, len(y))]
    
    merged = []
    curr_start, curr_end = non_silent[0]
    
    for next_start, next_end in non_silent[1:]:
        pause_duration = (next_start - curr_end) / sr
        # Αν η παύση είναι μικρότερη από το όριο, ενώνουμε τις φράσεις στον ίδιο ψαλμό
        if pause_duration < min_pause_sec:
            curr_end = next_end
        else:
            if (curr_end - curr_start) / sr >= 2.0:  # Αγνοούμε τυχαίους θορύβους < 2 δευτ.
                merged.append((curr_start, curr_end))
            curr_start, curr_end = next_start, next_end
            
    if (curr_end - curr_start) / sr >= 2.0:
        merged.append((curr_start, curr_end))
    return merged

def analyze_segment(y, sr):
    rms = np.mean(librosa.feature.rms(y=y))
    cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
    rms_std = np.std(librosa.feature.rms(y=y))
    return rms, cent, zcr, rms_std

def softmax_percentages(scores_df, temperature=3.0):
    # Μετατροπή του DataFrame σε NumPy array για να δουλέψει σωστά το keepdims
    arr = scores_df.to_numpy()
    scaled = arr * temperature
    exp_scores = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return pd.DataFrame((probs * 100).round(1), columns=scores_df.columns, index=scores_df.index)


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"

if uploaded_file is not None:
    st.audio(uploaded_file)
    with st.spinner("Γίνεται ανάλυση παύσεων και συναισθηματικής μίξης..."):
        y, sr = load_audio_with_ffmpeg(uploaded_file, target_sr=16000)
        total_duration = librosa.get_duration(y=y, sr=sr)
        
        if mode == "Αυτόματος εντοπισμός παύσεων":
            intervals = get_segments_by_pauses(y, sr, top_db=top_db, min_pause_sec=min_pause_sec)
        else:
            intervals = [
                (int(s * sr), int(min(s + window_sec, total_duration) * sr))
                for s in range(0, int(total_duration), window_sec)
                if min(s + window_sec, total_duration) - s >= 2
            ]
            
        segments = []
        for idx, (start_sample, end_sample) in enumerate(intervals, 1):
            y_seg = y[start_sample:end_sample]
            start_sec = start_sample / sr
            end_sec = end_sample / sr
            rms, cent, zcr, rms_std = analyze_segment(y_seg, sr)
            segments.append({
                "Ενότητα": f"#{idx} ({format_time(start_sec)} - {format_time(end_sec)})",
                "Διάρκεια (δευτ.)": round(end_sec - start_sec, 1),
                "rms": rms, "cent": cent, "zcr": zcr, "rms_std": rms_std
            })
            
        df = pd.DataFrame(segments)
        st.success(f"Εντοπίστηκαν **{len(df)}** διακριτές ενότητες.")
        
        # Κανονικοποίηση δεικτών (0 έως 1) βάσει της δικής σου φωνής
        for col in ["rms", "cent", "zcr", "rms_std"]:
            df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-6)
            
        # Υπολογισμός ακατέργαστων σκορ
        raw_scores = pd.DataFrame()
        raw_scores["Λύπη"] = (1 - df["rms"]) * 0.6 + (1 - df["cent"]) * 0.4
        raw_scores["Νευρικότητα"] = 0.5 * df["zcr"] + 0.5 * df["rms_std"]
        raw_scores["Θυμός"] = 0.6 * df["rms"] + 0.4 * df["cent"]
        raw_scores["Αδιαφορία"] = (1 - df["rms_std"]) * 0.7 + (1 - df["zcr"]) * 0.3
        raw_scores["Ενδιαφέρον"] = 0.5 * df["rms_std"] + 0.3 * df["cent"] + 0.2 * df["rms"]
        
        emotions = ["Λύπη", "Νευρικότητα", "Θυμός", "Αδιαφορία", "Ενδιαφέρον"]
        pct_df = softmax_percentages(raw_scores[emotions], temperature=3.5)
        
        for emo in emotions:
            df[emo] = pct_df[emo]
            
        # Δημιουργία λεκτικής σύνοψης της μίξης (Top 2 συναισθήματα)
        def get_mix_summary(row):
            sorted_emos = row[emotions].sort_values(ascending=False)
            top1_name, top1_val = sorted_emos.index[0], sorted_emos.iloc[0]
            top2_name, top2_val = sorted_emos.index[1], sorted_emos.iloc[1]
            return f"{top1_name} ({top1_val:.0f}%) + {top2_name} ({top2_val:.0f}%)"
            
        df["Μίξη Συναισθημάτων"] = df.apply(get_mix_summary, axis=1)

        # 1. Stacked Area Chart
        st.subheader("🎨 Συναισθηματική Σύνθεση ανά Ενότητα (Stacked Area Chart)")
        chart_df = df.set_index("Ενότητα")[emotions]
        st.area_chart(
            chart_df,
            stack="normalize",
            color=["#4A90E2", "#F5A623", "#D0021B", "#9B9B9B", "#7ED321"]
        )
        
        # 2. Αναλυτικός Πίνακας Ποσοστών
        st.subheader("📋 Ποσοστιαία Μίξη ανά Ενότητα")
        display_cols = ["Ενότητα", "Διάρκεια (δευτ.)", "Μίξη Συναισθημάτων"] + emotions
        st.dataframe(
            df[display_cols].style.format({emo: "{:.1f}%" for emo in emotions}).background_gradient(subset=emotions, cmap="Blues"),
            use_container_width=True
        )
