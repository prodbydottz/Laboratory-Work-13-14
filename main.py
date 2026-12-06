import os

# Ограничение нагрузки на процессор
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import math
import time
import random
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from pathlib import Path
from datasets import load_dataset

from torch.utils.data import DataLoader, TensorDataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tqdm import tqdm


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

MODEL_NAME = "bert-base-uncased"

TRAIN_SIZE = 1000
VAL_SIZE = 200
TEST_SIZE = 200

MAX_LEN = 128
BATCH_SIZE = 16

BERT_EPOCHS = 2
CUSTOM_EPOCHS = 10
EXPERIMENT_EPOCHS = 10

D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "lab13_14_results"
RESULTS_DIR.mkdir(exist_ok=True)

start_time = time.time()

print("===== ПРАКТИЧЕСКАЯ РАБОТА №13-14 =====")
print("Using Pre-Trained Transformers")
print("Build-a-Transformer")
print("Устройство:", DEVICE)
print("Потоков CPU:", torch.get_num_threads())


# ==========================================
# 2. ЗАГРУЗКА ДАТАСЕТА SST-2
# ==========================================

print("\n===== ЗАГРУЗКА ДАТАСЕТА =====")

dataset = load_dataset(
    "nyu-mll/glue",
    "sst2"
)

data = dataset["train"].shuffle(seed=SEED)

train_data = data.select(
    range(TRAIN_SIZE)
)

val_data = data.select(
    range(
        TRAIN_SIZE,
        TRAIN_SIZE + VAL_SIZE
    )
)

test_data = data.select(
    range(
        TRAIN_SIZE + VAL_SIZE,
        TRAIN_SIZE + VAL_SIZE + TEST_SIZE
    )
)

print("Датасет: SST-2")
print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Test:", len(test_data))

print("\nПримеры текстов:")

for example in train_data.select(range(5)):

    label = (
        "Positive"
        if example["label"] == 1
        else "Negative"
    )

    print(example["sentence"], "->", label)


# ==========================================
# 3. ТОКЕНИЗАЦИЯ
# ==========================================

print("\n===== ТОКЕНИЗАЦИЯ =====")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

def prepare_dataset(data):

    # Преобразуем данные в обычные списки Python
    texts = [str(text) for text in data["sentence"]]
    labels_list = [int(label) for label in data["label"]]

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    labels = torch.tensor(
        labels_list,
        dtype=torch.long
    )

    return TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        labels
    )

    labels = torch.tensor(
        data["label"],
        dtype=torch.long
    )

    return TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        labels
    )


train_dataset = prepare_dataset(train_data)
val_dataset = prepare_dataset(val_data)
test_dataset = prepare_dataset(test_data)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

VOCAB_SIZE = len(tokenizer)

print("Размер словаря:", VOCAB_SIZE)
print("Максимальная длина:", MAX_LEN)


# ==========================================
# 4. РАСЧЕТ МЕТРИК
# ==========================================

def calculate_metrics(labels, predictions):

    return {
        "accuracy": accuracy_score(
            labels,
            predictions
        ),

        "precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            labels,
            predictions,
            zero_division=0
        )
    }


def get_logits(model, ids, mask):

    output = model(
        input_ids=ids,
        attention_mask=mask
    )

    if hasattr(output, "logits"):

        return output.logits

    return output


# ==========================================
# 5. ОЦЕНКА МОДЕЛИ
# ==========================================

def evaluate(model, loader):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_labels = []
    all_predictions = []

    total_loss = 0
    total_samples = 0

    inference_start = time.time()

    with torch.no_grad():

        for ids, mask, labels in loader:

            ids = ids.to(DEVICE)
            mask = mask.to(DEVICE)
            labels = labels.to(DEVICE)

            # Удаляем лишний padding
            length = int(
                mask.sum(dim=1).max().item()
            )

            ids = ids[:, :length]
            mask = mask[:, :length]

            logits = get_logits(
                model,
                ids,
                mask
            )

            loss = criterion(
                logits,
                labels
            )

            predictions = logits.argmax(dim=1)

            total_loss += (
                loss.item() * labels.size(0)
            )

            total_samples += labels.size(0)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    metrics["inference_time"] = (
        time.time() - inference_start
    )

    return metrics


# ==========================================
# 6. УНИВЕРСАЛЬНОЕ ОБУЧЕНИЕ
# ==========================================

def train_model(
    model,
    name,
    epochs,
    learning_rate,
    weight_decay=0.01
):

    print(f"\n===== ОБУЧЕНИЕ: {name} =====")

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": []
    }

    training_start = time.time()

    best_f1 = -1
    best_state = None

    for epoch in range(epochs):

        epoch_start = time.time()

        model.train()

        total_loss = 0
        total_correct = 0
        total_samples = 0

        progress = tqdm(
            train_loader,
            desc=f"{name} {epoch + 1}/{epochs}"
        )

        for ids, mask, labels in progress:

            ids = ids.to(DEVICE)
            mask = mask.to(DEVICE)
            labels = labels.to(DEVICE)

            length = int(
                mask.sum(dim=1).max().item()
            )

            ids = ids[:, :length]
            mask = mask[:, :length]

            optimizer.zero_grad()

            logits = get_logits(
                model,
                ids,
                mask
            )

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            predictions = logits.argmax(dim=1)

            total_loss += (
                loss.item() * labels.size(0)
            )

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = (
            total_loss / total_samples
        )

        train_accuracy = (
            total_correct / total_samples
        )

        val_metrics = evaluate(
            model,
            val_loader
        )

        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_metrics["loss"]
        )

        history["val_accuracy"].append(
            val_metrics["accuracy"]
        )

        history["val_f1"].append(
            val_metrics["f1"]
        )

        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | "
            f"Time: {time.time() - epoch_start:.1f}s"
        )

    training_time = (
        time.time() - training_start
    )

    if best_state is not None:

        model.load_state_dict(best_state)

    metrics = evaluate(
        model,
        val_loader
    )

    metrics["model"] = name

    metrics["training_time"] = training_time

    metrics["parameters"] = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nЛучшие результаты на Validation:")

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    return history, metrics


# ==========================================
# ЧАСТЬ A
# ПРЕДОБУЧЕННЫЙ BERT
# ==========================================

print("\n===== ЧАСТЬ A: BERT =====")

torch.manual_seed(SEED)

bert_model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        MODEL_NAME,
        num_labels=2
    )
    .to(DEVICE)
)

bert_history, bert_metrics = train_model(
    bert_model,
    name="BERT",
    epochs=BERT_EPOCHS,
    learning_rate=2e-5
)

bert_test_metrics = evaluate(
    bert_model,
    test_loader
)

bert_test_metrics["model"] = "BERT"

bert_test_metrics["training_time"] = (
    bert_metrics["training_time"]
)

bert_test_metrics["parameters"] = (
    bert_metrics["parameters"]
)

del bert_model


# ==========================================
# ЧАСТЬ B
# СОБСТВЕННЫЙ TRANSFORMER
# ==========================================

print("\n===== ЧАСТЬ B: BUILD-A-TRANSFORMER =====")


# ==========================================
# 7. POSITIONAL ENCODING
# ==========================================

class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len,
        encoding_type="sinusoidal"
    ):

        super().__init__()

        self.encoding_type = encoding_type

        if encoding_type == "learnable":

            self.positions = nn.Embedding(
                max_len,
                d_model
            )

        else:

            pe = torch.zeros(
                max_len,
                d_model
            )

            position = torch.arange(
                max_len,
                dtype=torch.float32
            ).unsqueeze(1)

            div_term = torch.exp(
                torch.arange(
                    0,
                    d_model,
                    2,
                    dtype=torch.float32
                )
                * (-math.log(10000.0) / d_model)
            )

            pe[:, 0::2] = torch.sin(
                position * div_term
            )

            pe[:, 1::2] = torch.cos(
                position * div_term
            )

            self.register_buffer(
                "pe",
                pe.unsqueeze(0)
            )

    def forward(self, x):

        length = x.size(1)

        if self.encoding_type == "learnable":

            positions = torch.arange(
                length,
                device=x.device
            )

            return x + self.positions(
                positions
            ).unsqueeze(0)

        return x + self.pe[:, :length]


# ==========================================
# 8. SCALED DOT-PRODUCT ATTENTION
# ==========================================

class ScaledDotProductAttention(nn.Module):

    def __init__(self, dropout=0.1):

        super().__init__()

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):

        d_k = q.size(-1)

        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) / math.sqrt(d_k)

        if mask is not None:

            scores = scores.masked_fill(
                mask == 0,
                float("-inf")
            )

        weights = torch.softmax(
            scores,
            dim=-1
        )

        weights = self.dropout(weights)

        output = torch.matmul(
            weights,
            v
        )

        return output


# ==========================================
# 9. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        d_model,
        n_heads,
        dropout=0.1
    ):

        super().__init__()

        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(
            d_model,
            d_model
        )

        self.W_k = nn.Linear(
            d_model,
            d_model
        )

        self.W_v = nn.Linear(
            d_model,
            d_model
        )

        self.W_o = nn.Linear(
            d_model,
            d_model
        )

        self.attention = (
            ScaledDotProductAttention(
                dropout
            )
        )

    def split_heads(self, x):

        batch_size, seq_len, _ = x.shape

        return x.reshape(
            batch_size,
            seq_len,
            self.n_heads,
            self.d_k
        ).transpose(1, 2)

    def forward(self, x, mask=None):

        q = self.split_heads(
            self.W_q(x)
        )

        k = self.split_heads(
            self.W_k(x)
        )

        v = self.split_heads(
            self.W_v(x)
        )

        if mask is not None:

            mask = mask[:, None, None, :]

        output = self.attention(
            q,
            k,
            v,
            mask
        )

        output = output.transpose(
            1,
            2
        ).contiguous()

        batch_size, seq_len, _, _ = (
            output.shape
        )

        output = output.reshape(
            batch_size,
            seq_len,
            self.n_heads * self.d_k
        )

        return self.W_o(output)


# ==========================================
# 10. FEED FORWARD NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(
        self,
        d_model,
        d_ff,
        dropout=0.1
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                d_model,
                d_ff
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                d_ff,
                d_model
            )
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 11. TRANSFORMER BLOCK
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout=0.1
    ):

        super().__init__()

        self.attention = MultiHeadAttention(
            d_model,
            n_heads,
            dropout
        )

        self.ffn = FeedForward(
            d_model,
            d_ff,
            dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        attention_output = self.attention(
            x,
            mask
        )

        # Residual Connection + LayerNorm
        x = self.norm1(
            x + self.dropout(
                attention_output
            )
        )

        ffn_output = self.ffn(x)

        x = self.norm2(
            x + self.dropout(
                ffn_output
            )
        )

        return x


# ==========================================
# 12. SIMPLE TRANSFORMER CLASSIFIER
# ==========================================

class SimpleTransformerClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_len=128,
        dropout=0.1,
        encoding_type="sinusoidal"
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=tokenizer.pad_token_id
        )

        self.position = PositionalEncoding(
            d_model,
            max_len,
            encoding_type
        )

        self.blocks = nn.ModuleList([

            TransformerBlock(
                d_model,
                n_heads,
                d_ff,
                dropout
            )

            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            d_model,
            2
        )

    def forward(
        self,
        input_ids,
        attention_mask=None
    ):

        x = self.embedding(input_ids)

        x = self.position(x)

        x = self.dropout(x)

        for block in self.blocks:

            x = block(
                x,
                attention_mask
            )

        # Masked Mean Pooling
        if attention_mask is not None:

            mask = attention_mask.unsqueeze(
                -1
            ).float()

            pooled = (
                (x * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )

        else:

            pooled = x.mean(dim=1)

        return self.classifier(
            self.dropout(pooled)
        )


# ==========================================
# 13. СОЗДАНИЕ СОБСТВЕННОЙ МОДЕЛИ
# ==========================================

def create_custom_model(
    heads=4,
    dropout=0.1,
    encoding_type="sinusoidal"
):

    torch.manual_seed(SEED)

    return SimpleTransformerClassifier(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=heads,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=dropout,
        encoding_type=encoding_type
    ).to(DEVICE)


custom_model = create_custom_model()

print(custom_model)

custom_history, custom_metrics = train_model(
    custom_model,
    name="Custom Transformer",
    epochs=CUSTOM_EPOCHS,
    learning_rate=0.001
)

custom_test_metrics = evaluate(
    custom_model,
    test_loader
)

custom_test_metrics["model"] = (
    "Custom Transformer"
)

custom_test_metrics["training_time"] = (
    custom_metrics["training_time"]
)

custom_test_metrics["parameters"] = (
    custom_metrics["parameters"]
)


# ==========================================
# ЧАСТЬ C
# ЭКСПЕРИМЕНТЫ
# ==========================================

print("\n===== ЧАСТЬ C: ЭКСПЕРИМЕНТЫ =====")

experiment_results = []

all_histories = {
    "BERT": bert_history,
    "Custom Transformer": custom_history
}


# ==========================================
# 14. КОЛИЧЕСТВО ATTENTION HEADS
# ==========================================

print("\n===== ЭКСПЕРИМЕНТ 1: HEADS =====")

heads_results = []

for heads in [1, 2, 4, 8]:

    name = f"Heads={heads}"

    # 4 головы уже обучены
    if heads == 4:

        metrics = custom_metrics.copy()

        history = custom_history

    else:

        model = create_custom_model(
            heads=heads
        )

        history, metrics = train_model(
            model,
            name=name,
            epochs=EXPERIMENT_EPOCHS,
            learning_rate=0.001
        )

        del model

    metrics = metrics.copy()

    metrics["model"] = name
    metrics["experiment"] = "Attention Heads"
    metrics["heads"] = heads

    heads_results.append(metrics)

    experiment_results.append(metrics)

    all_histories[name] = history


# ==========================================
# 15. POSITIONAL ENCODING
# ==========================================

print("\n===== ЭКСПЕРИМЕНТ 2: POSITIONAL ENCODING =====")

position_results = []

sin_metrics = custom_metrics.copy()

sin_metrics["model"] = "Sinusoidal"
sin_metrics["experiment"] = "Positional Encoding"

position_results.append(sin_metrics)

experiment_results.append(sin_metrics)

learnable_model = create_custom_model(
    encoding_type="learnable"
)

learnable_history, learnable_metrics = train_model(
    learnable_model,
    name="Learnable Position",
    epochs=EXPERIMENT_EPOCHS,
    learning_rate=0.001
)

learnable_metrics["experiment"] = (
    "Positional Encoding"
)

position_results.append(
    learnable_metrics
)

experiment_results.append(
    learnable_metrics
)

all_histories["Learnable Position"] = (
    learnable_history
)

del learnable_model


# ==========================================
# 16. DROPOUT
# ==========================================

print("\n===== ЭКСПЕРИМЕНТ 3: DROPOUT =====")

dropout_results = []

for dropout in [0.0, 0.1, 0.3]:

    name = f"Dropout={dropout}"

    if dropout == 0.1:

        metrics = custom_metrics.copy()

        history = custom_history

    else:

        model = create_custom_model(
            dropout=dropout
        )

        history, metrics = train_model(
            model,
            name=name,
            epochs=EXPERIMENT_EPOCHS,
            learning_rate=0.001
        )

        del model

    metrics = metrics.copy()

    metrics["model"] = name

    metrics["experiment"] = "Dropout"

    metrics["dropout"] = dropout

    dropout_results.append(metrics)

    experiment_results.append(metrics)

    all_histories[name] = history


# ==========================================
# 17. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================

comparison = pd.DataFrame([
    bert_test_metrics,
    custom_test_metrics
])

experiments = pd.DataFrame(
    experiment_results
)

comparison.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

experiments.to_csv(
    RESULTS_DIR / "experiments.csv",
    index=False,
    encoding="utf-8-sig"
)

history_rows = []

for name, history in all_histories.items():

    for i in range(
        len(history["train_loss"])
    ):

        history_rows.append({

            "model": name,

            "epoch": i + 1,

            "train_loss": history["train_loss"][i],

            "train_accuracy": history["train_accuracy"][i],

            "val_loss": history["val_loss"][i],

            "val_accuracy": history["val_accuracy"][i],

            "val_f1": history["val_f1"][i]
        })

pd.DataFrame(history_rows).to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 18. ГРАФИК LOSS
# ==========================================

plt.figure(figsize=(10, 6))

for name, history in [
    ("BERT", bert_history),
    ("Custom Transformer", custom_history)
]:

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label=f"{name} Train"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "transformer_loss.png",
    dpi=300
)


# ==========================================
# 19. ГРАФИК ACCURACY
# ==========================================

plt.figure(figsize=(10, 6))

for name, history in [
    ("BERT", bert_history),
    ("Custom Transformer", custom_history)
]:

    epochs = range(
        1,
        len(history["train_accuracy"]) + 1
    )

    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label=f"{name} Train"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        linestyle="--",
        label=f"{name} Validation"
    )

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "transformer_accuracy.png",
    dpi=300
)


# ==========================================
# 20. СРАВНЕНИЕ МЕТРИК
# ==========================================

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

x = np.arange(len(metric_names))

width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    [
        bert_test_metrics[m]
        for m in metric_names
    ],
    width,
    label="BERT",
    color="royalblue"
)

plt.bar(
    x + width / 2,
    [
        custom_test_metrics[m]
        for m in metric_names
    ],
    width,
    label="Custom Transformer",
    color="darkorange"
)

plt.xticks(
    x,
    ["Accuracy", "Precision", "Recall", "F1"]
)

plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Test Metrics Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "metrics_comparison.png",
    dpi=300
)


# ==========================================
# 21. СРАВНЕНИЕ ВРЕМЕНИ ОБУЧЕНИЯ
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["BERT", "Custom Transformer"],
    [
        bert_metrics["training_time"],
        custom_metrics["training_time"]
    ],
    color=["royalblue", "darkorange"]
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}s",
        ha="center",
        va="bottom"
    )

plt.title("Training Time Comparison")
plt.ylabel("Time (seconds)")
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_time.png",
    dpi=300
)


# ==========================================
# 22. ВЛИЯНИЕ КОЛИЧЕСТВА ГОЛОВ
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    [r["heads"] for r in heads_results],
    [r["accuracy"] for r in heads_results],
    marker="o",
    linewidth=2,
    label="Accuracy"
)

plt.plot(
    [r["heads"] for r in heads_results],
    [r["f1"] for r in heads_results],
    marker="s",
    linewidth=2,
    label="F1"
)

plt.xticks([1, 2, 4, 8])
plt.ylim(0, 1.05)
plt.title("Effect of Attention Heads")
plt.xlabel("Number of Heads")
plt.ylabel("Validation Score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "attention_heads.png",
    dpi=300
)


# ==========================================
# 23. POSITIONAL ENCODING COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    ["Sinusoidal", "Learnable"],
    [r["accuracy"] for r in position_results],
    color=["royalblue", "darkorange"]
)

plt.ylim(0, 1.05)
plt.title("Positional Encoding Comparison")
plt.ylabel("Validation Accuracy")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "positional_encoding.png",
    dpi=300
)


# ==========================================
# 24. DROPOUT COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    [r["dropout"] for r in dropout_results],
    [r["accuracy"] for r in dropout_results],
    marker="o",
    linewidth=2,
    label="Accuracy"
)

plt.plot(
    [r["dropout"] for r in dropout_results],
    [r["f1"] for r in dropout_results],
    marker="s",
    linewidth=2,
    label="F1"
)

plt.xticks([0.0, 0.1, 0.3])
plt.ylim(0, 1.05)
plt.title("Dropout Regularization Comparison")
plt.xlabel("Dropout")
plt.ylabel("Validation Score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "dropout_comparison.png",
    dpi=300
)


# ==========================================
# 25. ГРАФИКИ ОБУЧЕНИЯ ЭКСПЕРИМЕНТОВ
# ==========================================

for metric, title in [
    ("val_loss", "Experiment Validation Loss"),
    ("val_accuracy", "Experiment Validation Accuracy")
]:

    plt.figure(figsize=(12, 7))

    for name, history in all_histories.items():

        if name == "BERT":

            continue

        plt.plot(
            range(1, len(history[metric]) + 1),
            history[metric],
            label=name
        )

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"experiments_{metric}.png",
        dpi=300
    )


# ==========================================
# 26. ИТОГОВЫЕ РЕЗУЛЬТАТЫ
# ==========================================

print("\n===== СРАВНЕНИЕ МОДЕЛЕЙ НА TEST =====")

print(
    comparison[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "training_time",
            "inference_time",
            "parameters"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== ATTENTION HEADS =====")

print(
    pd.DataFrame(heads_results)[
        ["heads", "accuracy", "f1"]
    ].round(4).to_string(index=False)
)

print("\n===== POSITIONAL ENCODING =====")

print(
    pd.DataFrame(position_results)[
        ["model", "accuracy", "f1"]
    ].round(4).to_string(index=False)
)

print("\n===== DROPOUT =====")

print(
    pd.DataFrame(dropout_results)[
        ["dropout", "accuracy", "f1"]
    ].round(4).to_string(index=False)
)

best_experiment = max(
    experiment_results,
    key=lambda result: result["f1"]
)

print("\nЛучший эксперимент по Validation F1:")

print(best_experiment["model"])

print(
    "F1:",
    round(best_experiment["f1"], 4)
)

print(
    "\nОбщее время выполнения:",
    round(
        (time.time() - start_time) / 60,
        2
    ),
    "мин."
)

print("\nПапка с результатами:")

print(RESULTS_DIR)

print("\n===== РАБОТА ЗАВЕРШЕНА =====")

plt.show()