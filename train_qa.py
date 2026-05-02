import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import QADataset

# -------------------------
# Hyperparameters
# -------------------------
EMBED_DIM = 64      # smaller for small dataset
HIDDEN_DIM = 128
BATCH_SIZE = 2
EPOCHS = 50
LR = 0.001

# -------------------------
# Load dataset
# -------------------------
dataset = QADataset("qa_data.txt")

# -------------------------
# Collate function for padding
# -------------------------
def pad_collate(batch):
    sequences, start_idxs, end_idxs = zip(*batch)
    max_len = max(len(seq) for seq in sequences)
    
    padded_seqs = []
    for seq in sequences:
        padded = torch.cat([seq, torch.zeros(max_len - len(seq), dtype=torch.long)])
        padded_seqs.append(padded)
    
    padded_seqs = torch.stack(padded_seqs)
    start_idxs = torch.stack(start_idxs)
    end_idxs = torch.stack(end_idxs)
    return padded_seqs, start_idxs, end_idxs

# -------------------------
# DataLoader
# -------------------------
dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=pad_collate
)

# -------------------------
# Define Model
# -------------------------
class QAModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.start_fc = nn.Linear(hidden_dim*2, 1)
        self.end_fc = nn.Linear(hidden_dim*2, 1)

    def forward(self, x):
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x)
        start_logits = self.start_fc(lstm_out).squeeze(-1)
        end_logits = self.end_fc(lstm_out).squeeze(-1)
        return start_logits, end_logits

# -------------------------
# Initialize model, optimizer, loss
# -------------------------
model = QAModel(dataset.vocab_size, EMBED_DIM, HIDDEN_DIM)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# -------------------------
# Training loop
# -------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for context_indices, start_idx, end_idx in dataloader:
        optimizer.zero_grad()
        start_logits, end_logits = model(context_indices)
        loss = criterion(start_logits, start_idx) + criterion(end_logits, end_idx)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(dataloader):.4f}")

# -------------------------
# Interactive QA
# -------------------------
def answer_question(model, dataset, context_text, question_text):
    """Predict answer span with LSTM model."""
    model.eval()
    text = context_text + " " + question_text
    indices = torch.tensor([dataset.text_to_indices(text)], dtype=torch.long)
    with torch.no_grad():
        start_logits, end_logits = model(indices)
        start = torch.argmax(start_logits[0])
        end = torch.argmax(end_logits[0])
        words = text.split()
        if end < start:
            end = start
        return " ".join(words[start:end+1])

def find_best_context(dataset, question):
    """Retrieve context most relevant to question."""
    question_words = set(question.lower().split())
    best_match = ""
    best_score = 0
    for item in dataset.data:
        context_words = set(item["context"].lower().split())
        score = len(question_words & context_words)
        if score > best_score:
            best_score = score
            best_match = item["context"]
    return best_match if best_match != "" else dataset.data[0]["context"]

def exact_match_fallback(dataset, question):
    """Return exact answer if question exists in dataset."""
    for item in dataset.data:
        if item["question"].lower() == question.lower():
            return item["answer"]
    return None

# -------------------------
# Interactive loop
# -------------------------
print("\n=== Interactive QA Mode ===")
while True:
    user_question = input("\nEnter your question (or 'exit' to quit): ")
    if user_question.lower() in ["exit", "quit"]:
        break

    # Try exact match first
    answer = exact_match_fallback(dataset, user_question)
    if answer is None:
        # fallback to LSTM prediction
        selected_context = find_best_context(dataset, user_question)
        answer = answer_question(model, dataset, selected_context, user_question)

    print("Answer:", answer)