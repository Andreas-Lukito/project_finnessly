from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from crewai.tools import tool
import os

# Config
from pathlib import Path

PROJECT_PATH = Path(__file__).resolve().parents[2]

# Load Model Weights
## FINBERT Model
finbert_model_path = PROJECT_PATH / "model" / "finbert"
finbert_tokenizer = AutoTokenizer.from_pretrained(
    "ProsusAI/finbert"
)

finbert_model = AutoModelForSequenceClassification.from_pretrained(
    finbert_model_path
)

## FINBERT Model
bert_model_path = PROJECT_PATH / "model" / "bert"
bert_tokenizer = AutoTokenizer.from_pretrained(
    "google-bert/bert-base-uncased"
)

bert_model = AutoModelForSequenceClassification.from_pretrained(
    bert_model_path
)

## FINBERT2 Model (fine-tuned valuesimplex FinBERT2-base)
finbert2_model_path = PROJECT_PATH / "model" / "finbert2"
finbert2_tokenizer = AutoTokenizer.from_pretrained(
    "valuesimplex-ai-lab/FinBERT2-base"
)

finbert2_model = AutoModelForSequenceClassification.from_pretrained(
    finbert2_model_path
)

# Create Sentiment Analysis Pipelines
# truncation=True is explicit: articles regularly exceed the 512-token window,
# and we want the tokenizer to cut them cleanly instead of relying on
# the model's implicit input clamping (which triggers the
# "Token indices sequence length is longer than..." warning).
finbert_pipeline = pipeline(
    "text-classification",
    model=finbert_model,
    tokenizer=finbert_tokenizer,
    truncation=True,
    max_length=512
)

bert_pipeline = pipeline(
    "text-classification",
    model=bert_model,
    tokenizer=bert_tokenizer,
    truncation=True,
    max_length=512
)

finbert2_pipeline = pipeline(
    "text-classification",
    model=finbert2_model,
    tokenizer=finbert2_tokenizer,
    truncation=True,
    max_length=512
)

# Define Label Mapping
BERT_LABEL_MAP = {
    0: "positive",
    1: "negative",
    2: "neutral",
}

FINBERT_LABEL_MAP = {
    0: "positive",
    1: "negative",
    2: "neutral",
}

LABEL_MAPS = {
    "finbert": FINBERT_LABEL_MAP,
    "finbert2": FINBERT_LABEL_MAP,
    "bert": BERT_LABEL_MAP,
}

# Define the Sentiment Analysis Tool
def analyze_sentiment(text: str, model_type: str = "finbert") -> dict:

    model_type = model_type.lower().strip()

    if model_type == "finbert":
        result = finbert_pipeline(text)[0]

        return {
            "label": result["label"].lower(),
            "score": result["score"]
        }

    if model_type == "finbert2":
        result = finbert2_pipeline(text)[0]

        return {
            "label": result["label"].lower(),
            "score": result["score"]
        }

    elif model_type == "bert":
        result = bert_pipeline(text)[0]

        label_id = int(result["label"].split("_")[-1])

        return {
            "label": BERT_LABEL_MAP[label_id],
            "score": result["score"]
        }

    else:
        raise ValueError(
            "Invalid model_type. Choose 'finbert', 'finbert2' or 'bert'."
        )

# Initial Test
if __name__ == "__main__":
    print("BERT:", bert_model.config.id2label)
    print("FinBERT:", finbert_model.config.id2label)
    print("FinBERT2:", finbert2_model.config.id2label)
    # print(finbert_pipeline("NVIDIA reported record revenue."))
    # print(bert_pipeline("NVIDIA reported record revenue."))
    print(analyze_sentiment("NVIDIA reported record revenue.", model_type="finbert"))
    print(analyze_sentiment("NVIDIA reported record revenue.", model_type="bert"))
    print(analyze_sentiment("NVIDIA reported record revenue.", model_type="finbert2"))