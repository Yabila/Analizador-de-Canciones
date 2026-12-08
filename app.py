import streamlit as st
import pandas as pd
import joblib

# Configuración de la interfaz
st.set_page_config(page_title="Localizador y Analizador de Mood Musical", page_icon="🎵", layout="centered")

st.title("🎵 Analizador de Mood Musical")
st.write("Ingresa el nombre de la canción y el artista para analizar su estado de ánimo.")

# Carga de datos y modelo de manera eficiente
@st.cache_data
def cargar_datos():
    return pd.read_csv("https://raw.githubusercontent.com/MonserrathDC14/Prediccion/refs/heads/main/spotify_tracks_dataset.csv")

@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_random_forest.joblib')

try:
    df = cargar_datos()
    modelo = cargar_modelo()
    listo = True
except Exception as e:
    st.error(f"Error al cargar recursos: {e}")
    listo = False

if listo:
    # Campos de entrada
    cancion_input = st.text_input("Nombre de la Canción:", placeholder="Ej. Kill this love")
    artista_input = st.text_input("Nombre del Artista:", placeholder="Ej. BLACKPINK")

    if st.button("Analizar Canción 🚀"):
        if not cancion_input or not artista_input:
            st.warning("Por favor introduce el nombre de la canción y el artista.")
        else:
            # Buscar la canción en el dataframe
            coincidencia = df[
                (df['track_name'].str.lower() == cancion_input.strip().lower()) &
                (df['track_artist'].str.lower() == artista_input.strip().lower())
            ]

            if coincidencia.empty:
                st.error("No se encontró la canción especificada en la base de datos de Spotify. Por favor verifica los nombres.")
            else:
                cancion_info = coincidencia.iloc[0]

                # Mostrar información visual de la canción
                st.subheader("📊 Información de la Canción")
                st.markdown(f"**Título:** {cancion_info['track_name']}")
                st.markdown(f"**Artista:** {cancion_info['track_artist']}")
                st.markdown(f"**Género principal:** {cancion_info['playlist_genre'].upper()}")
                st.markdown(f"**Popularidad:** {cancion_info['track_popularity']}/100")

                # Extraer características para el modelo
                features_df = pd.DataFrame([{
                    'valence': cancion_info['valence'],
                    'energy': cancion_info['energy'],
                    'danceability': cancion_info['danceability'],
                    'tempo': cancion_info['tempo'],
                    'loudness': cancion_info['loudness'],
                    'acousticness': cancion_info['acousticness']
                }])

                # Predicción del estado de ánimo
                prediccion = modelo.predict(features_df)[0]
                st.info(f"🧠 **Estado de Ánimo:** {prediccion}")
