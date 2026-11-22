# Delhi AQI Prediction using Machine Learning

## Project Overview
This project focuses on predicting the Air Quality Index (AQI) of Delhi using Machine Learning regression models.

The objective is to understand the relationship between air pollutants and AQI and build a model that estimates AQI from available environmental features.

## Dataset
- Location: Delhi, India
- Time Period: 2021–2024
- Total Records: 1,461
- Target Variable: AQI

### Features
- PM2.5
- PM10
- NO2
- SO2
- CO
- Ozone
- Date-related features

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Machine Learning Models
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Model Evaluation

The Random Forest model with `max_depth=10` achieved the following results:

| Evaluation | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Random Split | 18.57 | 28.69 | 0.9366 |
| Chronological Split | 20.77 | 31.26 | 0.9065 |

The chronological split evaluates the model on later observations, providing a more realistic test of performance on unseen dates.

## Project Structure

```text
Delhi-AQI-Prediction/
│
├── dataset/
│   └── raw/
│       └── delhi_air.csv
│
├── notebooks/
│   └── Delhi_AQI_Prediction.ipynb
│
├── models/
│   └── random_forest_model.pkl
│
├── visualizations/
│
├── README.md
└── requirements.txt
```

## How to Run

1. Clone this repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Open the Jupyter Notebook:

```bash
jupyter notebook
```

4. Open `notebooks/Delhi_AQI_Prediction.ipynb` and run the cells.

## Future Improvements
- Hyperparameter tuning
- More advanced regression models
- Real-time AQI prediction
- Deployment using Streamlit

## Note
This project is an educational Machine Learning project. Dataset provenance and AQI calculation methodology should be verified before treating predictions as official air-quality measurements.