import random

import torch
from torch import nn


NoteEvent = tuple[int, float]


class NoteLSTM(nn.Module):
    def __init__(self, vocabulary_size: int, hidden_size: int = 96) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 48)
        self.lstm = nn.LSTM(48, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocabulary_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens)
        sequence_output, _ = self.lstm(embedded)
        return self.output(sequence_output[:, -1, :])


def make_training_examples(
    sequences: list[list[NoteEvent]],
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor, list[NoteEvent]]:
    if sequence_length < 1:
        raise ValueError("Sequence length must be positive.")

    vocabulary = sorted({event for sequence in sequences for event in sequence})
    if len(vocabulary) < 2:
        raise ValueError("Training data must contain at least two distinct note events.")

    token_ids = {event: index for index, event in enumerate(vocabulary)}
    inputs = []
    targets = []
    for sequence in sequences:
        encoded = [token_ids[event] for event in sequence]
        for start in range(len(encoded) - sequence_length):
            inputs.append(encoded[start : start + sequence_length])
            targets.append(encoded[start + sequence_length])

    if not inputs:
        raise ValueError("Add a melody longer than the selected sequence length.")

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        vocabulary,
    )


def train_lstm(
    sequences: list[list[NoteEvent]],
    sequence_length: int,
    epochs: int,
    hidden_size: int = 96,
    learning_rate: float = 0.003,
) -> tuple[NoteLSTM, list[NoteEvent], list[float]]:
    inputs, targets, vocabulary = make_training_examples(sequences, sequence_length)
    torch.manual_seed(17)
    model = NoteLSTM(len(vocabulary), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    batch_size = 64
    losses = []

    model.train()
    for _ in range(epochs):
        order = torch.randperm(inputs.size(0))
        total_loss = 0.0
        for start in range(0, inputs.size(0), batch_size):
            batch_indices = order[start : start + batch_size]
            optimizer.zero_grad()
            predictions = model(inputs[batch_indices])
            loss = loss_function(predictions, targets[batch_indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_indices)
        losses.append(total_loss / inputs.size(0))

    model.eval()
    return model, vocabulary, losses


def generate_notes(
    model: NoteLSTM,
    vocabulary: list[NoteEvent],
    seed_sequences: list[list[NoteEvent]],
    sequence_length: int,
    note_count: int,
    temperature: float = 0.9,
) -> list[NoteEvent]:
    if note_count < 1:
        raise ValueError("Choose at least one note to generate.")
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    eligible_sequences = [sequence for sequence in seed_sequences if len(sequence) >= sequence_length]
    if not eligible_sequences:
        raise ValueError("No training melody is long enough for the selected sequence length.")

    token_ids = {event: index for index, event in enumerate(vocabulary)}
    seed = random.choice(eligible_sequences)[-sequence_length:]
    context = [token_ids[event] for event in seed]
    generated = []

    with torch.inference_mode():
        for _ in range(note_count):
            model_input = torch.tensor([context[-sequence_length:]], dtype=torch.long)
            logits = model(model_input)[0] / temperature
            probabilities = torch.softmax(logits, dim=0)
            next_token = int(torch.multinomial(probabilities, num_samples=1).item())
            generated.append(vocabulary[next_token])
            context.append(next_token)

    return generated
