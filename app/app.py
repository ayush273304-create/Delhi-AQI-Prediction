
import os
import requests
import joblib
import pandas as pd

from datetime import datetime
from flask import Flask, render_template

app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_model.pkl"
)

# Load trained Machine Learning model
model = joblib.load(MODEL_PATH)

# Delhi coordinates
LATITUDE = 28.6139
LONGITUDE = 77.2090

# Open-Meteo API
API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def get_air_quality_data():

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": [
            "pm2_5",
            "pm10",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "carbon_monoxide",
            "ozone"
        ],
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    current = data["current"]

    return {
        "PM2.5": current.get("pm2_5"),
        "PM10": current.get("pm10"),
        "NO2": current.get("nitrogen_dioxide"),
        "SO2": current.get("sulphur_dioxide"),
        "CO": current.get("carbon_monoxide"),
        "Ozone": current.get("ozone"),
        "updated": current.get("time", "Not available")
    }


def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good", "good"

    elif aqi <= 100:
        return "Satisfactory", "satisfactory"

    elif aqi <= 200:
        return "Moderate", "moderate"

    elif aqi <= 300:
        return "Poor", "poor"

    elif aqi <= 400:
        return "Very Poor", "very-poor"

    else:
        return "Severe", "severe"


@app.route("/")
def home():

    try:
        # Get latest pollutant data
        pollutants = get_air_quality_data()

        # Prepare model input
        now = datetime.now()

        features = {
            "Date": now.day,
            "Month": now.month,
            "Year": now.year,
            "Holidays_Count": 0,
            "Days": now.weekday(),
            "PM2.5": pollutants["PM2.5"],
            "PM10": pollutants["PM10"],
            "NO2": pollutants["NO2"],
            "SO2": pollutants["SO2"],
            "CO": (
                pollutants["CO"] / 1000
                if pollutants["CO"] is not None
                else None
            ),
            "Ozone": pollutants["Ozone"]
        }

        # Check missing pollutant values
        if any(
            features[column] is None
            for column in model.feature_names_in_
        ):
            raise ValueError("Some pollutant readings are unavailable.")

        # Arrange features in the exact training order
        input_data = pd.DataFrame(
            [[features[column] for column in model.feature_names_in_]],
            columns=model.feature_names_in_
        )

        # Machine Learning prediction
        prediction = float(model.predict(input_data)[0])

        # AQI should not be negative
        prediction = max(0, prediction)

        predicted_aqi = round(prediction, 2)

        category, category_class = get_aqi_category(predicted_aqi)

        return render_template(
            "index.html",
            predicted_aqi=predicted_aqi,
            category=category,
            category_class=category_class,
            pollutants=pollutants,
            updated=pollutants["updated"],
            error=None
        )

    except Exception as e:

        return render_template(
            "index.html",
            predicted_aqi=None,
            category=None,
            category_class=None,
            pollutants=None,
            updated=None,
            error=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
