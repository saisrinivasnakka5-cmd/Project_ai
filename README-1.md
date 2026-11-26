# AutoValue AI – Used Car Resale Price Calculator & Market Explorer

AutoValue AI is a Streamlit-based machine-learning web application that predicts
the resale price of used cars using the Kaggle CarDekho vehicle dataset.

## Features

- Home dashboard with dataset statistics
- Used-car resale price prediction
- Interactive market explorer
- Car depreciation analysis
- Comparison of two or three cars
- Model comparison and Random Forest feature importance
- Interactive Plotly visualisations
- Downloadable prediction summary

## Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

The best model is selected using test-set MAE, RMSE, and R² score.

## Dataset

Download the Kaggle dataset:

https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Place one of the following files in the `dataset/` folder and rename it to
`car_details.csv`:

- `CAR DETAILS FROM CAR DEKHO.csv`
- `Car details v3.csv`
- `car details v4.csv`

The application automatically detects available columns and uses optional
columns such as mileage, engine, max_power, and seats when available.

## Installation on Ubuntu

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv -y

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Train the Model

```bash
python train_model.py
```

This creates:

```text
models/car_price_model.pkl
models/model_results.json
```

## Run the Web Application

```bash
streamlit run app.py
```

Open the URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Important Note

The predicted price is an estimated market value based on historical data.
It is not a guaranteed selling price.

## Team Details

- Team Roll Numbers: 4, 5, 6
- Course: Introduction to Artificial Intelligence
- Project: Used Car Resale Price Calculator
