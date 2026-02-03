from fastapi import FastAPI
from pydantic import BaseModel
from src.inference.predict import predict_ticket

app = FastAPI()

class Ticket(BaseModel):
    text: str

@app.post("/predict")
def generate(text: Ticket):
    return {"prediction": predict_ticket(text.text)}
