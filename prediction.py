import pickle
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'xgboost_model.pkl'


def load_model(path=MODEL_PATH):
    with open(path, 'rb') as file:
        return pickle.load(file)


def prepare_inference_data(df, feature_columns=None):
    data = df.copy()
    bool_cols = [
        'calorie_consumption_monitoring',
        'excercise_habbit',
        'history_of_obesity',
        'high_calorie_food_consumption',
        'smoking_habbit',
    ]
    for col in bool_cols:
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = data[col].map({'Ya': 1, 'Tidak': 0})

    mapping_frequency = {
        'Tidak pernah': 0,
        'Kadang-kadang': 1,
        'Sering': 2,
        'Selalu': 3,
    }
    for col in ['snack_consumption_frequency', 'alcohol_consumption']:
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = data[col].map(mapping_frequency).astype(int)

    mapping_days = {
        'Tidak pernah': 0,
        '1 hari': 1,
        '2 - 3 hari': 2.5,
        '4 - 5 hari': 4.5,
        '6 - 7 hari': 6.5,
    }
    if not pd.api.types.is_numeric_dtype(data['excercise_frequently']):
        data['excercise_frequently'] = data['excercise_frequently'].map(mapping_days)

    mapping_hour = {
        '1 jam': 1,
        '2 jam': 2,
        '3 jam': 3,
        '4 jam': 4,
        '>5 jam': 5,
    }
    if not pd.api.types.is_numeric_dtype(data['technology_usage_frequency']):
        data['technology_usage_frequency'] = (
            data['technology_usage_frequency'].map(mapping_hour).astype(int)
        )

    if feature_columns is not None:
        data = data.reindex(columns=feature_columns)

    return data


def predict(df, model_bundle):
    pipeline = model_bundle['pipeline']
    feature_columns = model_bundle['feature_columns']
    target_mapping = model_bundle['target_mapping']
    inverse_target_mapping = {value: key for key, value in target_mapping.items()}

    X = prepare_inference_data(df, feature_columns)
    prediction_encoded = pipeline.predict(X)
    prediction_probability = pipeline.predict_proba(X)

    result = df.copy()
    result['Prediction'] = [
        inverse_target_mapping[prediction] for prediction in prediction_encoded
    ]
    for class_index, class_value in sorted(inverse_target_mapping.items()):
        result[f'Probability_{class_value}'] = prediction_probability[:, class_index]

    return result
