import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

import eda
import prediction

st.set_page_config(page_title='Obesity Prediction', layout='wide')


def get_model():
    return prediction.load_model()


def run_prediction():
    st.title('Obesity Prediction')
    st.write('Masukkan data harian untuk memprediksi kategori obesitas.')

    with st.form('prediction_form'):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox('Gender', ['Laki - laki', 'Perempuan'])
            age = st.number_input('Age', min_value=10, max_value=18, value=15, step=1)
            height = st.number_input(
                'Height (m)', min_value=1.1, max_value=1.9, value=1.6, step=0.01
            )
            weight = st.number_input(
                'Weight (kg)', min_value=26.0, max_value=113.0, value=55.0, step=0.1
            )
            bmi = weight / (height ** 2)
            st.text_input('BMI (otomatis)', value=f'{bmi:.2f}', disabled=True)

            history_of_obesity = st.selectbox('History of Obesity', ['Tidak', 'Ya'])
            high_calorie_food_consumption = st.selectbox(
                'High Calorie Food Consumption', ['Tidak', 'Ya']
            )
            daily_vegetable_consumption = st.selectbox(
                'Daily Vegetable Consumption', [1, 2, 3, 4, 5], index=2
            )
            main_meal_frequency = st.selectbox(
                'Main Meal Frequency', [1, 2, 3, 4, 5], index=2
            )
            snack_consumption_frequency = st.selectbox(
                'Snack Consumption Frequency',
                ['Tidak pernah', 'Kadang-kadang', 'Sering', 'Selalu'],
                index=1,
            )

        with col2:
            smoking_habbit = st.selectbox('Smoking Habit', ['Tidak', 'Ya'])
            drinking_water_frequency = st.selectbox(
                'Drinking Water Frequency', [1, 2, 3, 4, 5], index=2
            )
            calorie_consumption_monitoring = st.selectbox(
                'Calorie Consumption Monitoring', ['Tidak', 'Ya']
            )
            alcohol_consumption = st.selectbox(
                'Alcohol Consumption', ['Tidak pernah', 'Kadang-kadang', 'Sering']
            )
            excercise_habbit = st.selectbox('Exercise Habit', ['Tidak', 'Ya'])
            excercise_frequently = st.selectbox(
                'Exercise Frequently',
                ['Tidak pernah', '1 hari', '2 - 3 hari', '4 - 5 hari', '6 - 7 hari'],
                index=2,
            )
            technology_usage_frequency = st.selectbox(
                'Technology Usage Frequency',
                ['1 jam', '2 jam', '3 jam', '4 jam', '>5 jam'],
                index=1,
            )
            transportaion_used = st.selectbox(
                'Transportation Used',
                ['Jalan kaki', 'Mobil', 'Motor', 'Sepeda', 'Transportasi publik'],
            )

        submitted = st.form_submit_button('Predict')

    if submitted:
        new_data = pd.DataFrame([
            {
                'gender': gender,
                'age': age,
                'height': height,
                'weight': weight,
                'history_of_obesity': history_of_obesity,
                'high_calorie_food_consumption': high_calorie_food_consumption,
                'daily_vegetable_consumption': daily_vegetable_consumption,
                'main_meal_frequency': main_meal_frequency,
                'snack_consumption_frequency': snack_consumption_frequency,
                'smoking_habbit': smoking_habbit,
                'drinking_water_frequency': drinking_water_frequency,
                'calorie_consumption_monitoring': calorie_consumption_monitoring,
                'alcohol_consumption': alcohol_consumption,
                'excercise_habbit': excercise_habbit,
                'excercise_frequently': excercise_frequently,
                'technology_usage_frequency': technology_usage_frequency,
                'transportaion_used': transportaion_used,
                'BMI': bmi,
            }
        ])

        model_bundle = get_model()
        result = prediction.predict(new_data, model_bundle)

        st.subheader('Hasil Prediksi')
        st.success(f'Prediction: **{result.loc[0, "Prediction"]}**')
        st.write('Probabilitas tiap kelas:')
        probabilities = result[
            ['Probability_Normal', 'Probability_Obese', 'Probability_Overweight']
        ].T
        probabilities.columns = ['Probability']
        st.bar_chart(probabilities)
        st.dataframe(result)


def main():
    page = st.sidebar.radio('Menu', ['EDA', 'Prediction'])

    if page == 'EDA':
        eda.run()
    else:
        run_prediction()


if __name__ == '__main__':
    main()
