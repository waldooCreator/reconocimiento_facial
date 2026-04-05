import cv2
import face_recognition
import numpy as np
import os
import math

# Función matemática pura (más rápida que scipy)
def calcular_ear(ojo):
    v1 = math.sqrt((ojo[1][0] - ojo[5][0])**2 + (ojo[1][1] - ojo[5][1])**2)
    v2 = math.sqrt((ojo[2][0] - ojo[4][0])**2 + (ojo[2][1] - ojo[4][1])**2)
    h = math.sqrt((ojo[0][0] - ojo[3][0])**2 + (ojo[0][1] - ojo[3][1])**2)
    return (v1 + v2) / (2.0 * h)

def login_optimizado():
    # --- CONFIGURACIÓN ---
    UMBRAL_PARPADEO = 0.21
    PARPADEOS_REQUERIDOS = 3
    
    total_parpadeos = 0
    contador_frames_cerrados = 0
    procesar_este_frame = True # <--- LLAVE DE RENDIMIENTO

    # Cargar rostros (Igual que antes)
    rostros_conocidos = []
    nombres_conocidos = []
    for archivo in os.listdir("rostros"):
        if archivo.endswith(".npy"):
            rostros_conocidos.append(np.load(f"rostros/{archivo}"))
            nombres_conocidos.append(archivo.replace(".npy", "").upper())

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret: break

        # REDUCCIÓN AGRESIVA: 1/4 del tamaño original para la IA
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # SOLO PROCESAR 1 DE CADA 2 FRAMES (Doblamos la velocidad)
        if procesar_este_frame:
            face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            face_landmarks_list = face_recognition.face_landmarks(rgb_small_frame, face_locations)

        procesar_este_frame = not procesar_este_frame

        for (top, right, bottom, left), face_encoding, landmarks in zip(face_locations, face_encodings, face_landmarks_list):
            
            # Reconocimiento
            distancias = face_recognition.face_distance(rostros_conocidos, face_encoding)
            nombre = nombres_conocidos[np.argmin(distancias)] if len(distancias) > 0 and min(distancias) < 0.6 else "DESCONOCIDO"

            # Parpadeo
            ear = (calcular_ear(landmarks['left_eye']) + calcular_ear(landmarks['right_eye'])) / 2.0
            
            if ear < UMBRAL_PARPADEO:
                contador_frames_cerrados += 1
            else:
                if contador_frames_cerrados >= 1:
                    total_parpadeos += 1
                contador_frames_cerrados = 0

            # Dibujar (Multiplicamos por 4 para volver al tamaño original)
            top *= 4; right *= 4; bottom *= 4; left *= 4
            color = (0, 255, 0) if total_parpadeos >= PARPADEOS_REQUERIDOS else (0, 165, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, f"{nombre} | P: {total_parpadeos}", (left, top-10), 1, 1.5, color, 2)

        cv2.imshow("Login Optimizado", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

login_optimizado()