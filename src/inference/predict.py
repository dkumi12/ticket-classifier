from .load_model import load_model

tokenizer, model = load_model()

def predict_ticket(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)
    predicted = outputs.logits.argmax(dim=1).item()
    return predicted
