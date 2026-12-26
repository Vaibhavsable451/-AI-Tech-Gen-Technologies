import io
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
from music21 import chord, converter, meter, note, stream, tempo
from music21.exceptions21 import Music21Exception


DURATION_BINS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

_DEMO_MOTIFS = (
    (60, 64, 67, 69, 72, 69, 67, 64, 62, 65, 69, 71, 74, 71, 69, 65),
    (60, 62, 64, 67, 69, 67, 64, 62, 55, 59, 62, 67, 65, 62, 59, 55),
    (72, 71, 69, 67, 65, 64, 62, 60, 64, 65, 67, 69, 67, 64, 62, 60),
    (60, 67, 64, 72, 69, 65, 67, 64, 62, 69, 65, 71, 67, 64, 60, 60),
)
_DEMO_DURATION_PATTERN = (0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0)
_DEMO_TRANSPOSES = (-2, 0, 2, 5)


def quantize_duration(quarter_length: float) -> float:
    duration = max(float(quarter_length), DURATION_BINS[0])
    return min(DURATION_BINS, key=lambda value: abs(value - duration))


def extract_note_sequence(score: stream.Stream) -> list[tuple[int, float]]:
    events_by_offset: dict[float, tuple[int, float]] = {}

    for element in score.flatten().notes:
        if isinstance(element, note.Note):
            pitches = [element.pitch.midi]
        elif isinstance(element, chord.Chord):
            pitches = [pitch.midi for pitch in element.pitches]
        else:
            continue

        if not pitches:
            continue

        offset = round(float(element.offset), 4)
        pitch = max(pitches)
        duration = quantize_duration(element.duration.quarterLength)
        previous = events_by_offset.get(offset)
        if previous is None or pitch > previous[0]:
            events_by_offset[offset] = (pitch, duration)

    return [events_by_offset[offset] for offset in sorted(events_by_offset)]


def parse_midi_bytes(data: bytes) -> list[tuple[int, float]]:
    if not data:
        raise ValueError("The selected MIDI file is empty.")

    temporary_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as temporary_file:
            temporary_file.write(data)
            temporary_path = temporary_file.name

        score = converter.parse(temporary_path, format="midi")
        events = extract_note_sequence(score)
    except (Music21Exception, OSError, ValueError, TypeError, EOFError) as error:
        raise ValueError(f"Could not read this MIDI file: {error}") from error
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)

    if len(events) < 2:
        raise ValueError("This file does not contain enough pitched notes to train on.")
    return events[:4000]


def build_demo_sequences() -> list[list[tuple[int, float]]]:
    sequences = []
    for motif_index, motif in enumerate(_DEMO_MOTIFS):
        for transpose in _DEMO_TRANSPOSES:
            melody = stream.Stream()
            melody.insert(0, tempo.MetronomeMark(number=108))
            melody.insert(0, meter.TimeSignature("4/4"))

            for index in range(32):
                pitch = motif[index % len(motif)] + transpose
                duration = _DEMO_DURATION_PATTERN[(index + motif_index) % len(_DEMO_DURATION_PATTERN)]
                generated_note = note.Note(midi=pitch)
                generated_note.duration.quarterLength = duration
                melody.append(generated_note)

            sequences.append(extract_note_sequence(melody))
    return sequences


def build_midi_bytes(
    events: list[tuple[int, float]],
    beats_per_minute: int = 108,
) -> bytes:
    if not events:
        raise ValueError("There are no notes to export.")

    melody = stream.Stream()
    melody.insert(0, tempo.MetronomeMark(number=beats_per_minute))
    melody.insert(0, meter.TimeSignature("4/4"))
    for pitch, duration in events:
        generated_note = note.Note(midi=int(pitch))
        generated_note.duration.quarterLength = float(duration)
        melody.append(generated_note)

    temporary_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as temporary_file:
            temporary_path = temporary_file.name
        melody.write("midi", fp=temporary_path)
        return Path(temporary_path).read_bytes()
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def build_wav_bytes(
    events: list[tuple[int, float]],
    beats_per_minute: int = 108,
    sample_rate: int = 22050,
) -> bytes:
    if not events:
        raise ValueError("There are no notes to play.")
    if beats_per_minute <= 0:
        raise ValueError("Tempo must be greater than zero.")

    audio_parts = []
    for pitch, duration in events:
        note_seconds = max(0.06, float(duration) * 60.0 / beats_per_minute)
        sample_count = max(1, int(sample_rate * note_seconds))
        time_axis = np.arange(sample_count, dtype=np.float32) / sample_rate
        frequency = 440.0 * (2.0 ** ((int(pitch) - 69) / 12.0))
        tone = (
            np.sin(2.0 * np.pi * frequency * time_axis)
            + 0.18 * np.sin(4.0 * np.pi * frequency * time_axis)
        )

        attack_samples = min(int(sample_rate * 0.012), sample_count // 2)
        release_samples = min(int(sample_rate * 0.04), sample_count // 2)
        envelope = np.ones(sample_count, dtype=np.float32)
        if attack_samples:
            envelope[:attack_samples] = np.linspace(0.0, 1.0, attack_samples, endpoint=False)
        if release_samples:
            envelope[-release_samples:] = np.linspace(1.0, 0.0, release_samples, endpoint=False)
        audio_parts.append((0.22 * tone * envelope).astype(np.float32))
        audio_parts.append(np.zeros(int(sample_rate * 0.015), dtype=np.float32))

    audio = np.concatenate(audio_parts)
    peak = float(np.max(np.abs(audio)))
    if peak:
        audio = audio * (0.9 / peak)
    pcm = np.int16(np.clip(audio, -1.0, 1.0) * 32767)

    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return output.getvalue()
