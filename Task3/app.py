import hashlib

import streamlit as st

from music_model import generate_notes, train_lstm
from music_utils import (
    build_demo_sequences,
    build_midi_bytes,
    build_wav_bytes,
    parse_midi_bytes,
)


@st.cache_data(show_spinner=False)
def get_demo_sequences():
    return build_demo_sequences()


@st.cache_data(show_spinner=False)
def parse_uploaded_midi(data: bytes):
    return parse_midi_bytes(data)


def sequence_signature(sequences: list[list[tuple[int, float]]]) -> str:
    return hashlib.sha256(repr(sequences).encode("utf-8")).hexdigest()


st.set_page_config(
    page_title="Melody Lab — AI Music Generation",
    page_icon="🎼",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(ellipse at 50% 12%, #efeafa 0, #f7f7fa 46%);
        color: #28273a;
      }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stMainBlockContainer"] { max-width: 1080px; padding-top: 1.8rem; }
      .brand { color: #6654a3; font-size: 1rem; font-weight: 700; }
      .eyebrow {
        margin-top: 2.8rem;
        color: #796da2;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-align: center;
      }
      .hero-title {
        margin: .65rem 0 .5rem;
        color: #28273a;
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1.12;
        text-align: center;
      }
      .hero-title span { color: #7664b3; }
      .hero-copy {
        max-width: 42rem;
        margin: 0 auto 1.8rem;
        color: #77768a;
        font-size: .93rem;
        line-height: 1.65;
        text-align: center;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e8e5f0;
        border-radius: 16px;
        background: rgba(255, 255, 255, .86);
      }
      div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 9px;
        background: #705bb0;
        font-weight: 700;
      }
      div.stButton > button[kind="primary"]:hover { background: #5e4b9a; }
      .privacy-note, .footer-note { color: #8b899b; font-size: .76rem; }
      .footer-note { padding-top: 1.2rem; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">🎼 Melody Lab</div>', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">A SMALL LSTM, A NEW MELODY</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Teach a model to <span>make music.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-copy">Train an LSTM on note sequences, generate a fresh melody, '
    "then listen to a synthesized preview or download MIDI and WAV files.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("How it works")
    st.write(
        "MIDI files are parsed with music21 into monophonic pitch and duration "
        "events. A small PyTorch LSTM learns the next event and samples a new melody."
    )
    st.caption("Training runs locally. Only upload MIDI files you have permission to use.")
    st.markdown("---")
    st.caption("The included starter melodies are generated for this demo.")

with st.container(border=True):
    st.subheader("1. Choose your MIDI training data")
    data_source = st.radio(
        "Dataset",
        ["Original demo melodies", "Upload MIDI files"],
        horizontal=True,
        label_visibility="collapsed",
    )

    sequences: list[list[tuple[int, float]]] = []
    if data_source == "Original demo melodies":
        sequences = get_demo_sequences()
        st.info(
            f"Using {len(sequences)} original, procedurally generated melody sequences. "
            "You can train immediately without downloading a dataset."
        )
    else:
        uploaded_files = st.file_uploader(
            "Add one or more MIDI files",
            type=["mid", "midi"],
            accept_multiple_files=True,
            help="Melodies are extracted from MIDI locally; files are not sent to a service.",
        )
        for midi_file in uploaded_files or []:
            try:
                events = parse_uploaded_midi(midi_file.getvalue())
            except ValueError as error:
                st.warning(f"{midi_file.name}: {error}")
            else:
                sequences.append(events)
                st.caption(f"{midi_file.name}: {len(events)} note events")
        if not sequences:
            st.caption("Upload at least one MIDI file to enable training.")

    total_notes = sum(len(sequence) for sequence in sequences)
    if sequences:
        metrics = st.columns(3)
        metrics[0].metric("Melodies", len(sequences))
        metrics[1].metric("Note events", f"{total_notes:,}")
        metrics[2].metric(
            "Unique pitches",
            len({pitch for sequence in sequences for pitch, _ in sequence}),
        )

    data_signature = sequence_signature(sequences)
    max_sequence_length = min(64, max((len(sequence) - 1 for sequence in sequences), default=0))
    if max_sequence_length < 4:
        st.warning("Provide a melody with at least five note events to train the model.")
        train_disabled = True
        sequence_length = 4
    else:
        train_disabled = False
        controls = st.columns(3)
        with controls[0]:
            sequence_length = st.slider(
                "Context length (notes)",
                min_value=4,
                max_value=max_sequence_length,
                value=min(16, max_sequence_length),
            )
        with controls[1]:
            epochs = st.slider("Training epochs", min_value=1, max_value=60, value=12)
        with controls[2]:
            hidden_size = st.select_slider(
                "LSTM size",
                options=[32, 64, 96, 128],
                value=64,
            )

    train_clicked = st.button(
        "Train the LSTM",
        type="primary",
        use_container_width=True,
        disabled=train_disabled,
    )

    if train_clicked:
        try:
            with st.spinner("Training on note sequences..."):
                model, vocabulary, losses = train_lstm(
                    sequences,
                    sequence_length,
                    epochs,
                    hidden_size=hidden_size,
                )
        except (ValueError, RuntimeError) as error:
            st.error(f"Training could not start: {error}")
            st.session_state.pop("trained_model", None)
        else:
            st.session_state.pop("generated_audio", None)
            st.session_state.trained_model = {
                "model": model,
                "vocabulary": vocabulary,
                "losses": losses,
                "sequence_length": sequence_length,
                "data_signature": data_signature,
                "sequences": sequences,
            }
            st.success(f"Training complete. Final loss: {losses[-1]:.3f}")

    trained_model = st.session_state.get("trained_model")
    model_is_current = (
        trained_model is not None
        and trained_model["data_signature"] == data_signature
    )
    if model_is_current:
        st.line_chart({"Training loss": trained_model["losses"]}, height=180)

with st.container(border=True):
    st.subheader("2. Generate and listen")
    trained_model = st.session_state.get("trained_model")
    model_is_current = (
        bool(sequences)
        and trained_model is not None
        and trained_model["data_signature"] == data_signature
    )
    if not model_is_current:
        st.caption("Train a model on the selected dataset to enable generation.")
    else:
        options = st.columns(3)
        with options[0]:
            note_count = st.slider("New notes", min_value=8, max_value=96, value=32, step=8)
        with options[1]:
            beats_per_minute = st.slider("Tempo (BPM)", min_value=60, max_value=160, value=108)
        with options[2]:
            temperature = st.slider(
                "Variation",
                min_value=0.3,
                max_value=1.5,
                value=0.9,
                step=0.1,
                help="Higher values make the next-note choices less predictable.",
            )

        if st.button("Generate melody", type="primary", use_container_width=True):
            try:
                generated_events = generate_notes(
                    trained_model["model"],
                    trained_model["vocabulary"],
                    trained_model["sequences"],
                    trained_model["sequence_length"],
                    note_count,
                    temperature,
                )
                st.session_state.generated_audio = {
                    "midi": build_midi_bytes(generated_events, beats_per_minute),
                    "wav": build_wav_bytes(generated_events, beats_per_minute),
                    "count": len(generated_events),
                }
            except (ValueError, RuntimeError) as error:
                st.error(f"Could not generate a melody: {error}")

        generated_audio = st.session_state.get("generated_audio")
        if generated_audio:
            st.audio(generated_audio["wav"], format="audio/wav")
            downloads = st.columns(2)
            downloads[0].download_button(
                "Download MIDI",
                data=generated_audio["midi"],
                file_name="melody_lab.mid",
                mime="audio/midi",
                use_container_width=True,
            )
            downloads[1].download_button(
                "Download WAV",
                data=generated_audio["wav"],
                file_name="melody_lab.wav",
                mime="audio/wav",
                use_container_width=True,
            )
            st.caption(
                f"Generated {generated_audio['count']} notes. The WAV preview uses a "
                "simple synthesized tone; the MIDI can be opened in a music app."
            )

st.markdown(
    '<div class="footer-note">Use original or properly licensed MIDI data. '
    "This demo trains a note-level melody model, not a full arrangement.</div>",
    unsafe_allow_html=True,
)
