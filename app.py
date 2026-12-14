import io
import math
import numpy as np
import streamlit as st
from scipy.io.wavfile import write as write_wav

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="centered")

st.title("🎵 AI Music Generator")
st.caption("Markov-chain note sequence generation with harmonic synthesis and ADSR envelope.")

SCALES = {
    "C Major (Bright / Uplifting)": [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25],
    "A Minor (Emotional / Chill)": [220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00, 440.00],
    "D Dorian (Groovy / Lo-Fi)": [293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25, 587.33],
    "G Mixolydian (Warm / Ambient)": [196.00, 220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00],
}

STYLES = {
    "Warm Pad": {"harmonics": [1.0, 0.5, 0.25], "attack": 0.08, "release": 0.20, "step_factor": 1.0},
    "Pluck Synth": {"harmonics": [1.0, 0.6, 0.3, 0.15], "attack": 0.01, "release": 0.14, "step_factor": 0.5},
    "Soft Piano-like": {"harmonics": [1.0, 0.45, 0.2, 0.08], "attack": 0.015, "release": 0.18, "step_factor": 0.75},
}

col1, col2 = st.columns(2)
with col1:
    scale_name = st.selectbox("Musical Scale", list(SCALES.keys()), index=0)
with col2:
    style_name = st.selectbox("Sound Style", list(STYLES.keys()), index=0)

col3, col4 = st.columns(2)
with col3:
    tempo_bpm = st.slider("Tempo (BPM)", min_value=60, max_value=150, value=100, step=5)
with col4:
    num_notes = st.slider("Number of Notes", min_value=8, max_value=48, value=24, step=4)

seed = st.number_input("Random Seed (same seed = repeatable melody)", min_value=1, max_value=9999, value=42)
generate_clicked = st.button("Generate Music", type="primary", use_container_width=True)


def build_markov_matrix(n_notes: int, rng: np.random.Generator) -> np.ndarray:
    matrix = np.zeros((n_notes, n_notes), dtype=float)
    for i in range(n_notes):
        for j in range(n_notes):
            dist = abs(i - j)
            if dist == 0:
                weight = 0.08
            elif dist == 1:
                weight = 0.45
            elif dist == 2:
                weight = 0.25
            elif dist <= 4:
                weight = 0.12
            else:
                weight = 0.03
            matrix[i, j] = weight * (0.7 + 0.6 * rng.random())
        matrix[i] /= matrix[i].sum()
    return matrix


def generate_sequence(frequencies: list[float], total_steps: int, seed_val: int) -> list[float]:
    rng = np.random.default_rng(int(seed_val))
    n = len(frequencies)
    trans = build_markov_matrix(n, rng)

    idx = 0
    melody = []
    for step in range(total_steps):
        if step % 4 == 0:
            idx = 0 if step == 0 else int(rng.choice([0, 2, 4]))
        else:
            idx = int(rng.choice(np.arange(n), p=trans[idx]))

        octave_shift = 1.0
        if step > 0 and step % 8 == 0 and rng.random() < 0.35:
            octave_shift = 2.0
        melody.append(frequencies[idx] * octave_shift)
    return melody


def apply_adsr(length: int, sample_rate: int, attack: float, release: float) -> np.ndarray:
    env = np.ones(length, dtype=np.float64)
    att_samples = min(length // 2, max(1, int(attack * sample_rate)))
    rel_samples = min(length // 2, max(1, int(release * sample_rate)))

    env[:att_samples] = np.linspace(0.0, 1.0, att_samples, endpoint=False)
    env[-rel_samples:] = np.linspace(env[-rel_samples], 0.0, rel_samples, endpoint=True)
    return env


def synthesize_audio(melody_freqs: list[float], bpm: int, style_cfg: dict, sample_rate: int = 44100) -> bytes:
    beat_duration = 60.0 / bpm
    note_duration = beat_duration * style_cfg["step_factor"]
    samples_per_note = max(100, int(note_duration * sample_rate))

    harmonics = style_cfg["harmonics"]
    norm_factor = sum(harmonics)

    audio_chunks = []
    for freq in melody_freqs:
        t = np.arange(samples_per_note, dtype=np.float64) / sample_rate
        wave = np.zeros_like(t)
        for h_idx, h_amp in enumerate(harmonics, start=1):
            wave += h_amp * np.sin(2.0 * math.pi * freq * h_idx * t)
        wave /= norm_factor
        wave *= apply_adsr(samples_per_note, sample_rate, style_cfg["attack"], style_cfg["release"])
        audio_chunks.append(wave)

    full_audio = np.concatenate(audio_chunks)
    # Soft bass drone in background for richer musical feel
    total_samples = len(full_audio)
    t_full = np.arange(total_samples, dtype=np.float64) / sample_rate
    bass_freq = melody_freqs[0] / 2.0
    bass_line = 0.22 * np.sin(2.0 * math.pi * bass_freq * t_full)
    fade_len = min(total_samples // 4, int(0.4 * sample_rate))
    if fade_len > 0:
        bass_line[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
        bass_line[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    mixed = full_audio + bass_line
    peak = np.max(np.abs(mixed))
    if peak > 0:
        mixed = (mixed / peak) * 0.85

    pcm_audio = (mixed * 32767).astype(np.int16)
    wav_buffer = io.BytesIO()
    write_wav(wav_buffer, sample_rate, pcm_audio)
    wav_buffer.seek(0)
    return wav_buffer.read()


if generate_clicked:
    with st.spinner("Generating musical sequence and audio..."):
        freqs = SCALES[scale_name]
        style_cfg = STYLES[style_name]
        sequence = generate_sequence(freqs, int(num_notes), int(seed))
        wav_bytes = synthesize_audio(sequence, int(tempo_bpm), style_cfg)

    st.success("Music generated successfully!")
    st.audio(wav_bytes, format="audio/wav")
    st.download_button(
        label="Download Generated WAV",
        data=wav_bytes,
        file_name=f"codealpha_music_seed_{int(seed)}.wav",
        mime="audio/wav",
        use_container_width=True,
    )
    with st.expander("View Generated Note Frequencies (Hz)"):
        st.write([round(f, 2) for f in sequence])