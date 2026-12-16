from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def run():
    st.title('Obesity Predict Based On Daily Habbit')
    data = pd.read_csv(
        Path(__file__).resolve().parent
        / 'Obesity-Supervised-Machine-Prediction-Modelling-Dataset.csv',
        sep=';',
    )
    st.dataframe(data)

    st.write('## Age of Respondents')
    age_label = pd.crosstab(data['age'], data['Label'])
    fig, ax = plt.subplots(figsize=(12, 5))
    age_label.plot(kind='bar', stacked=True, ax=ax)
    ax.set_xlabel('Age')
    ax.set_ylabel('Count')
    st.pyplot(fig)


if __name__ == '__main__':
    run()


def __call__():
    st.title("EDA")
    run()