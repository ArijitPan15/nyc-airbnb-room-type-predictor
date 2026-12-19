from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated


COLUMNS = [
    "latitude", "longitude", "price", "minimum_nights", "number_of_reviews",
    "reviews_per_month", "calculated_host_listings_count", "availability_365",
    "neighbourhood_group", "neighbourhood",
]
MODEL_PATH = Path(__file__).resolve().parent / "Model_Pipeline.pkl"
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def load_model():
    # Only load the repository's trusted, pre-trained artifact.
    return joblib.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    try:
        yield
    finally:
        del app.state.model


app = FastAPI(title="NYC Airbnb Room Type Predictor", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Features(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    price: float = Field(gt=0)
    minimum_nights: int = Field(ge=1, le=365)
    number_of_reviews: int = Field(ge=0)
    reviews_per_month: float = Field(ge=0)
    calculated_host_listings_count: int = Field(ge=0)
    availability_365: int = Field(ge=0, le=365)
    neighbourhood_group: NonEmptyText
    neighbourhood: NonEmptyText


class Prediction(BaseModel):
    Predicted_room_type: str
    Probability: list[float]
    Classes: list[str]


@app.get("/")
def greet():
    return "Hello Guyss"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(features: Features, request: Request):
    model = request.app.state.model
    row = pd.DataFrame([features.model_dump()], columns=COLUMNS)
    prediction = model.predict(row)
    probabilities = model.predict_proba(row)
    return Prediction(
        Predicted_room_type=str(prediction[0]),
        Probability=[float(value) for value in probabilities[0]],
        Classes=[str(label) for label in model.classes_],
    )
