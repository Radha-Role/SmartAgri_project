import streamlit as st
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# --- Page Setup & Centered Title ---
st.markdown("<h1 style='text-align: center;'>🌱 Smart Crop Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>Machine Learning in Agriculture - Precision Farming</h4>", unsafe_allow_html=True)
st.write("")

# --- Load Dataset & Train Model ---
@st.cache_data
def load_data():
    data = pd.read_csv('Dataset/crop_Data.csv')
    return data

df = load_data()

X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

# --- Free Weather Function (No API Key Needed) ---
def get_free_weather(city_name):
    try:
        # 1. Get latitude & longitude of the city
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1"
        geo_res = requests.get(geo_url).json()
        
        if "results" in geo_res:
            lat = geo_res["results"][0]["latitude"]
            lon = geo_res["results"][0]["longitude"]
            
            # 2. Get real-time weather data
            weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,rain"
            w_res = requests.get(weather_url).json()
            
            temp = float(w_res["current"]["temperature_2m"])
            humidity = float(w_res["current"]["relative_humidity_2m"])
            rain = float(w_res["current"]["rain"]) * 100 # Estimated scale
            return temp, humidity, max(rain, 50.0), True
    except Exception:
        pass
    return None, None, None, False

# --- Session State Defaults ---
if "temp" not in st.session_state:
    st.session_state.temp = 25.0
if "humidity" not in st.session_state:
    st.session_state.humidity = 70.0
if "rainfall" not in st.session_state:
    st.session_state.rainfall = 100.0

# --- Center Layout Grid ---
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.subheader("🌦️ Live Weather Integration ")
    
    city = st.text_input("Enter City Name ", value="Sambhajinagar")

    if st.button("Fetch Live Weather Data", use_container_width=True):
        live_temp, live_humidity, live_rain, success = get_free_weather(city)
        if success:
            st.session_state.temp = live_temp
            st.session_state.humidity = live_humidity
            st.session_state.rainfall = live_rain
            st.success(f"✅ Fetched Weather for **{city.capitalize()}**: Temp = {live_temp}°C, Humidity = {live_humidity}%")
        else:
            st.error("⚠️ City not found or internet connection issue.")

    st.markdown("---")
    st.subheader("🧪 Enter Values:")
    
    # Soil Nutrients (Numeric Inputs)
    N = st.number_input("Nitrogen (N) [0 to 140]", min_value=0, max_value=140, value=50, step=1)
    P = st.number_input("Phosphorus (P) [5 to 145]", min_value=5, max_value=145, value=50, step=1)
    K = st.number_input("Potassium (K) [5 to 205]", min_value=5, max_value=205, value=50, step=1)
    ph = st.number_input("Soil pH Level [3.5 to 9.0]", min_value=3.5, max_value=9.0, value=6.5, step=0.1)

    # Weather Parameters (Numeric Inputs)
    temp = st.number_input("Temperature (°C) [10.0 to 50.0]", min_value=10.0, max_value=50.0, value=float(st.session_state.temp), step=0.5)
    humidity = st.number_input("Humidity (%) [14.0 to 100.0]", min_value=14.0, max_value=100.0, value=float(st.session_state.humidity), step=0.5)
    rainfall = st.number_input("Rainfall (mm) [20.0 to 300.0]", min_value=20.0, max_value=300.0, value=float(st.session_state.rainfall), step=1.0)

    st.write("")
    
    # Prediction Button
    if st.button("Recommend Crop", use_container_width=True):
        user_data = [[N, P, K, temp, humidity, ph, rainfall]] 
        prediction = model.predict(user_data)
        
        st.success(f"🌾 Recommended Crop : **{prediction[0].upper()}**")
    
  