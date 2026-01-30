import streamlit as st
import joblib
import re

st.set_page_config(page_title="Predictor FIFA 2026", page_icon="⚽")

# Cargar modelos
model = joblib.load('modelo_fifa_2026.pkl')
tfidf = joblib.load('vectorizador_tfidf.pkl')

def clean_text(text):
    # Limpieza profunda: minúsculas y sin espacios extra
    text = re.sub(r'[^\w\s]', '', text.lower()).strip()
    return text

st.title("⚽ FIFA World Cup 2026 Predictor")

local = st.text_input("Equipo Local", placeholder="")
visitante = st.text_input("Equipo Visitante", placeholder="")

if st.button("Calcular Predicción"):
    if local and visitante:
        # 1. Preparar el texto (idéntico al entrenamiento)
        match_text = f"{local} v {visitante}"
        clean_match = clean_text(match_text)
        vector = tfidf.transform([clean_match])
        
        # 2. Predicción y Probabilidades
        pred = model.predict(vector)[0]
        probs = model.predict_proba(vector)[0]
        classes = model.classes_.tolist()
        prob_dict = dict(zip(classes, probs))

        st.subheader("Resultado del Análisis:")

        # 3. Lógica de visualización (Mapeo de etiquetas)
        # Aquí usamos 'in' para capturar si es con espacio o guion bajo
        if 'home' in pred:
            st.success(f"🏆 Ganador probable: **{local}**")
        elif 'away' in pred:
            st.success(f"🏆 Ganador probable: **{visitante}**")
        else:
            st.info("🤝 Resultado probable: **Empate**")

        # 4. Diagnóstico Visual (Para que veas por qué predice lo que predice)
        st.write("---")
        st.write("### Probabilidades calculadas por el modelo:")
        
        # Creamos columnas para mostrar los porcentajes
        c1, c2, c3 = st.columns(3)
        
        # Buscamos las llaves correctas sin importar si tienen espacios o guiones
        p_home = next((v for k, v in prob_dict.items() if 'home' in k), 0)
        p_away = next((v for k, v in prob_dict.items() if 'away' in k), 0)
        p_draw = next((v for k, v in prob_dict.items() if 'draw' in k), 0)

        c1.metric(f"Ganador {local}", f"{p_home*100:.1f}%")
        c2.metric("Empate", f"{p_draw*100:.1f}%")
        c3.metric(f"Ganador {visitante}", f"{p_away*100:.1f}%")

        # Gráfico de barras para ver la diferencia real
        st.bar_chart({local: p_home, "Empate": p_draw, visitante: p_away})
        
    else:
        st.error("Por favor, escribe el nombre de ambos equipos.")