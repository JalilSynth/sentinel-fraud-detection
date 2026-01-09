import streamlit as st
import joblib
import numpy as np

# Configuración de la página
st.set_page_config(page_title="Sentinel-X Fraud Detector", page_icon="🛡️")

st.title("🛡️ Sentinel-X: Detección de Fraude")
st.markdown("""
Esta aplicación utiliza un modelo de **Random Forest** entrenado para detectar transacciones fraudulentas 
basadas en el comportamiento estadístico de los datos.
""")

# 1. Cargar el modelo y el escalador
@st.cache_resource # Esto evita cargar el modelo cada vez que mueves un botón
def load_assets():
    model = joblib.load('models/sentinel_rf_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# 2. Interfaz de Usuario (Barra Lateral)
st.sidebar.header("Parámetros de la Transacción")

# Simularemos algunas variables V (las más importantes que detectamos antes)
v17 = st.sidebar.slider("Variable V17 (Alta importancia)", -30.0, 10.0, 0.0)
v14 = st.sidebar.slider("Variable V14", -20.0, 10.0, 0.0)
v12 = st.sidebar.slider("Variable V12", -20.0, 10.0, 0.0)
monto = st.sidebar.number_input("Monto de la Transacción ($)", min_value=0.0, value=100.0)
tiempo = st.sidebar.number_input("Segundos desde inicio", min_value=0, value=1000)

# 3. Lógica de Predicción
if st.button("Analizar Transacción"):
    # Preparamos los datos (usamos 0 para las variables V que no pedimos en el slider)
    inputs = [0] * 28
    inputs[16] = v17 # Índice 16 es V17
    inputs[13] = v14 # Índice 13 es V14
    inputs[11] = v12 # Índice 11 es V12
    
    # Aplicamos las mismas transformaciones que en el entrenamiento
    log_monto = np.log1p(monto)
    tiempo_esc = scaler.transform([[tiempo]])[0][0]
    
    features = np.array(inputs + [log_monto, tiempo_esc]).reshape(1, -1)
    
    # Predicción
    prediction = model.predict(features)
    prob = model.predict_proba(features)[0][1]
    
    # 4. Mostrar Resultados
    if prediction[0] == 1:
        st.error(f"⚠️ ¡ALERTA DE FRAUDE! Probabilidad: {prob:.2%}")
    else:
        st.success(f"✅ Transacción Normal. Probabilidad de fraude: {prob:.2%}")

    st.info("Nota: Este análisis se basa en el modelo Random Forest entrenado previamente.")
