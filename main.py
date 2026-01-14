import pandas as pd
import numpy as np
import requests
import joblib
from fastapi import FastAPI
import os
from dotenv import load_dotenv

app = FastAPI()

load_dotenv()

accept_model = joblib.load("food_acceptance_model.pkl")
urgency_model = joblib.load("food_urgency_model.pkl")

ACCEPT_FEATURES = accept_model.get_booster().feature_names

GEOAPIFY_KEY = os.getenv("GEOAPIFY_KEY")

def get_travel_time_km_min(food_lat, food_lon, user_lat, user_lon):
    url = "https://api.geoapify.com/v1/routematrix"
    params = {"apiKey": GEOAPIFY_KEY}

    body = {
        "mode": "drive",
        "sources": [{"location": [food_lon, food_lat]}],
        "targets": [{"location": [user_lon, user_lat]}]
    }

    r = requests.post(url, params=params, json=body)
    data = r.json()

    result = data["sources_to_targets"][0][0]
    distance_km = result["distance"] / 1000
    travel_mins = result["time"] / 60

    return distance_km, travel_mins


@app.post("/rank_food")
def rank_food(payload: dict):

    # Travel time
    distance_km, travel_time = get_travel_time_km_min(
        payload["food_lat"],
        payload["food_lon"],
        payload["user_lat"],
        payload["user_lon"]
    )

    # Acceptance Model
    acc_data = payload["acceptance_features"]
    acc_data["distance_km"] = distance_km
    acc_data["travel_time_mins"] = travel_time

    df_acc = pd.DataFrame([acc_data])
    df_acc = pd.get_dummies(df_acc)
    df_acc = df_acc.reindex(columns=ACCEPT_FEATURES, fill_value=0)

    P_accept = accept_model.predict_proba(df_acc)[0][1]

    # Food Urgency Model
    df_food = pd.DataFrame([payload["urgency_features"]])
    minutes_left = urgency_model.predict(df_food)[0]

    # Final Score
    if travel_time > minutes_left:
        delivery_factor = 0
    else:
        delivery_factor = 1 - (travel_time / minutes_left)

    urgency = np.exp(- minutes_left / 120)

    final_score = P_accept * urgency * delivery_factor

    return {
        "distance_km": float(distance_km),
        "travel_time_mins": float(travel_time),
        "minutes_left": int(minutes_left),
        "P_accept": float(P_accept),
        "urgency": float(urgency),
        "delivery_factor": float(delivery_factor),
        "final_score": float(final_score)
    }