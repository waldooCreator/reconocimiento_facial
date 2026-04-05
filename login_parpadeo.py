import cv2
import face_recognition
import numpy as np
import os
from scipy.spatial import distance as dist

def calcular_ear(ojo):
    # Calcular distancias verticales
    A = dist.euclidean(ojo[1], ojo[5])
    B = dist.euclidean(ojo[2], ojo[4])
    # Calcular distancia horizontal
    C = dist.euclidean(ojo[0], ojo[3])
    # Ratio de aspecto del ojo
    ear = (A + B) / (2.0 * C)
    return ear

def login_con_vida():
    # Configuración de umbrales
    UMBRAL_PARPADEO = 0.22  # Si el EAR baja de esto, el ojo está cerrado
    CONSECUTIVOS = 2        # Cuántos frames debe estar cerrado
    PARPADEOS_REQUERIDOS = 3 # Cuántas veces debes parpadear para entrar
    
    contador_frames = 0
    total_parpadeos = 0
    acceso_concedido = False

    # Cargar rostros conocidos
    rostros_conocidos = []
    nombres_conocidos = []
    for archivo in os.listdir("rostros"):
        if archivo.endswith(".npy"):
            rostros_conocidos.append(np.load(f"rostros/{archivo}"))
            nombres_conocidos.append(archivo.replace(".npy", "").upper())

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Obtener ubicaciones y "Landmarks" (puntos clave de la cara)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame, face_locations)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_landmarks, face_encoding in zip(face_locations, face_landmarks_list, face_encodings):
            
            # 1. Identificación del usuario
            distancias = face_recognition.face_distance(rostros_conocidos, face_encoding)
            indice = np.argmin(distancias)
            nombre = nombres_conocidos[indice] if distancias[indice] < 0.6 else "DESCONOCIDO"

            # 2. Detección de Parpadeo (Liveness)
            ojo_izq = face_landmarks['left_eye']
            ojo_der = face_landmarks['right_eye']
            ear_izq = calcular_ear(ojo_izq)
            ear_der = calcular_ear(ojo_der)
            promedio_ear = (ear_izq + ear_der) / 2.0

            if promedio_ear < UMBRAL_PARPADEO:
                contador_frames += 1
            else:
                if contador_frames >= CONSECUTIVOS:
                    total_parpadeos += 1
                contador_frames = 0

            # Lógica de Acceso
            color = (0, 165, 255) # Naranja (Esperando parpadeo)
            mensaje = f"{nombre} | Parpadeos: {total_parpadeos}/{PARPADEOS_REQUERIDOS}"

            if total_parpadeos >= PARPADEOS_REQUERIDOS and nombre != "DESCONOCIDO":
                acceso_concedido = True
                color = (0, 255, 0) # Verde
                mensaje = f"ACCESO CONCEDIDO A {nombre}"

            # Dibujar en pantalla
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, mensaje, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Liveness Detection Login", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q') or acceso_concedido:
            if acceso_concedido:
                cv2.waitKey(2000) # Pausa para ver el mensaje verde
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    login_con_vida()