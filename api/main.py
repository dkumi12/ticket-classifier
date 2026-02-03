from fastapi import FastAPI
from pydantic import BaseModel
from src.inference.predict import predict_ticket

app = FastAPI()

class TicketRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: TicketRequest):
    return {"prediction": predict_ticket(request.text)}
