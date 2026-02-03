from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "model/distilbert-ticket-classifier"

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    return tokenizer, model
