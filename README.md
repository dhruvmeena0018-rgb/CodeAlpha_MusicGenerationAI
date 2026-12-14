# CodeAlpha Music Generation with AI

An AI-powered music generator built with **Streamlit**, **NumPy**, and **SciPy** that creates musical note sequences using a Markov transition model and synthesizes playable WAV audio with ADSR envelopes and harmonic overtones.

## Features
- Markov-chain note sequence generation with configurable scale, tempo (BPM), note count, and random seed
- Multiple sound styles (`Warm Pad`, `Pluck Synth`, `Soft Piano-like`) with ADSR amplitude envelopes and harmonic overtones
- Instant browser audio playback and `.wav` file download

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt