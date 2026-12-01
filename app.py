import pickle
from datetime import date
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


@st.cache_data
def load_training_data():
    url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    with urlopen(url, timeout=15) as file:
        data = pd.read_csv(file)
    data = data.drop_duplicates(subset=data.columns.drop("selling_price"))
    return data[["selling_price", "transmission"]]


st.set_page_config(page_title="Цена автомобиля")
st.title("Цена подержанного автомобиля")
section = st.radio("Раздел", ["Прогноз", "Графики данных", "Коэффициенты"], horizontal=True)

model_path = Path(__file__).with_name("model.pickle")
if not model_path.is_file():
    st.error("Положите файл model.pickle рядом с app.py и откройте приложение ещё раз.")
    st.stop()
with model_path.open("rb") as file:
    saved = pickle.load(file)
model = saved["model"]

if section == "Прогноз":
    fuels = {"Дизель": "Diesel", "Бензин": "Petrol", "Метан": "CNG", "Пропан-бутан": "LPG"}
    sellers = {"Частное лицо": "Individual", "Дилер": "Dealer", "Проверенный дилер": "Trustmark Dealer"}
    gears = {"Механика": "Manual", "Автомат": "Automatic"}
    owners = {
        "Первый": "First Owner", "Второй": "Second Owner", "Третий": "Third Owner",
        "Четвёртый или следующий": "Fourth & Above Owner", "Тест-драйв": "Test Drive Car",
    }

    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", min_value=1900, max_value=date.today().year, value=2010)
            km = st.number_input("Пробег, км", min_value=0, value=168000, step=1000)
            mileage = st.number_input("Пробег на 1 л или 1 кг топлива, км", min_value=0.0, value=14.0)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=2498)
            power = st.number_input("Мощность двигателя, bhp", min_value=0.0, value=112.0)
        with right:
            fuel = st.selectbox("Топливо", list(fuels))
            seller = st.selectbox("Тип продавца", list(sellers))
            gear = st.selectbox("Коробка передач", list(gears))
            owner = st.selectbox("Какой по счёту владелец", list(owners))
            seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=4)
        submitted = st.form_submit_button("Рассчитать цену")

    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": km, "fuel": fuels[fuel], "seller_type": sellers[seller],
            "transmission": gears[gear], "owner": owners[owner], "mileage": mileage,
            "engine": engine, "max_power": power, "seats": seats,
        }])
        price = model.predict(car)[0]
        st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
        if price < 0:
            st.warning("Для этих характеристик модель дала отрицательную оценку цены.")

elif section == "Графики данных":
    try:
        data = load_training_data()
    except OSError:
        st.error("Не удалось загрузить обучающие данные. Попробуйте открыть раздел ещё раз.")
        st.stop()

    st.subheader("Распределение цен в обучающей выборке")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(data["selling_price"] / 1_000_000, bins=40)
    ax.set_xlabel("Цена, млн")
    ax.set_ylabel("Число машин")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Медианная цена по коробке передач")
    prices = data.groupby("transmission")["selling_price"].median()
    prices = prices.rename(index={"Automatic": "Автомат", "Manual": "Механика"})
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(prices.index, prices / 1000)
    ax.bar_label(bars, fmt="%g", padding=3)
    ax.set_ylabel("Медианная цена, тыс.")
    ax.margins(y=0.15)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

else:
    st.subheader("Коэффициенты Ridge")
    names = model.named_steps["prep"].get_feature_names_out()
    names = [name.split("__")[-1] for name in names]
    weights = pd.Series(model.named_steps["model"].coef_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 8))
    (weights / 1000).plot.barh(ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент, тыс. единиц цены")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("У числового признака вес показывает изменение прогноза при росте на одно стандартное отклонение. "
               "У категории — разницу с базовой категорией при остальных равных условиях.")
