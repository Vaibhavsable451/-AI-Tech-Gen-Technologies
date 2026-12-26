import unittest
import wave
from io import BytesIO

from music21 import chord, note, stream

from music_model import generate_notes, make_training_examples, train_lstm
from music_utils import (
    build_demo_sequences,
    build_midi_bytes,
    build_wav_bytes,
    extract_note_sequence,
    parse_midi_bytes,
)


class MusicWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sequences = build_demo_sequences()

    def test_music21_preprocessing_keeps_highest_note_at_each_onset(self) -> None:
        score = stream.Stream()
        score.insert(0, note.Note(midi=60, quarterLength=1))
        score.insert(0, chord.Chord([60, 64, 67], quarterLength=1))
        score.insert(1, note.Note(midi=62, quarterLength=0.5))

        self.assertEqual(extract_note_sequence(score), [(67, 1.0), (62, 0.5)])

    def test_demo_data_produces_sliding_next_note_examples(self) -> None:
        inputs, targets, vocabulary = make_training_examples(self.sequences, 8)

        self.assertEqual(inputs.shape[1], 8)
        self.assertEqual(inputs.shape[0], targets.shape[0])
        self.assertGreater(len(vocabulary), 2)

    def test_trained_model_generates_notes_and_exportable_audio(self) -> None:
        model, vocabulary, losses = train_lstm(
            self.sequences,
            sequence_length=8,
            epochs=1,
            hidden_size=32,
        )
        generated = generate_notes(model, vocabulary, self.sequences, 8, 8)
        midi_data = build_midi_bytes(generated)
        wav_data = build_wav_bytes(generated)
        parsed_midi = parse_midi_bytes(midi_data)

        self.assertEqual(len(losses), 1)
        self.assertEqual(len(generated), 8)
        self.assertTrue(midi_data.startswith(b"MThd"))
        self.assertEqual(len(parsed_midi), len(generated))
        with wave.open(BytesIO(wav_data), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertGreater(wav_file.getnframes(), 0)


if __name__ == "__main__":
    unittest.main()
