
from flask import Flask, render_template
import requests
import joblib
import pandas as pd

from datetime import datetime
from pathlib import Path

app = Flask(__name__)

# Load Random Forest model
model_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "random_forest_model.pkl"
)

model = joblib.load(model_path)


@app.route("/")
def home():

    try:
        # Open-Meteo API
        url = "https://air-quality-api.open-meteo.com/v1/air-quality"

        params = {
            "latitude": 28.6139,
            "longitude": 77.2090,
            "current": (
                "us_aqi,pm2_5,pm10,carbon_monoxide,"
                "nitrogen_dioxide,sulphur_dioxide,ozone"
            ),
            "timezone": "Asia/Kolkata"
        }

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()
        current = data["current"]

        # Current AQI
        aqi = current["us_aqi"]

        # AQI category
        if aqi <= 50:
            aqi_status = "Good"
            aqi_class = "aqi-good"

        elif aqi <= 100:
            aqi_status = "Moderate"
            aqi_class = "aqi-moderate"

        elif aqi <= 150:
            aqi_status = "Unhealthy for Sensitive Groups"
            aqi_class = "aqi-sensitive"

        elif aqi <= 200:
            aqi_status = "Unhealthy"
            aqi_class = "aqi-unhealthy"

        elif aqi <= 300:
            aqi_status = "Very Unhealthy"
            aqi_class = "aqi-very-unhealthy"

        else:
            aqi_status = "Hazardous"
            aqi_class = "aqi-hazardous"

        # Current date information
        today = datetime.now()

        # Prepare input for Random Forest
        input_data = pd.DataFrame([{
            "Date": today.day,
            "Month": today.month,
            "Year": today.year,
            "Holidays_Count": 0,
            "Days": today.isoweekday(),
            "PM2.5": current["pm2_5"],
            "PM10": current["pm10"],
            "NO2": current["nitrogen_dioxide"],
            "SO2": current["sulphur_dioxide"],
            "CO": current["carbon_monoxide"] / 1000,
            "Ozone": current["ozone"]
        }], columns=model.feature_names_in_)

        # Random Forest prediction
        prediction = model.predict(input_data)[0]

        # Send information to HTML
        return render_template(
            "index.html",

            aqi=aqi,
            aqi_status=aqi_status,
            aqi_class=aqi_class,

            predicted_aqi=round(prediction, 2),

            pm25=current["pm2_5"],
            pm10=current["pm10"],
            no2=current["nitrogen_dioxide"],
            co=current["carbon_monoxide"],
            so2=current["sulphur_dioxide"],
            ozone=current["ozone"],

            updated_time=current["time"]
        )

    except requests.exceptions.RequestException as error:
        return f"Unable to fetch live AQI data: {error}", 503

    except Exception as error:
        return f"Something went wrong: {error}", 500


if __name__ == "__main__":
    app.run(debug=True)
