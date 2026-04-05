import cv2
import face_recognition
import numpy as np
import os

def login_multi():
    # 1. Cargar todos los rostros conocidos
    rostros_conocidos = []
    nombres_conocidos = []
    
    if not os.path.exists("rostros"):
        print("No hay usuarios registrados.")
        return

    for archivo in os.listdir("rostros"):
        if archivo.endswith(".npy"):
            encoding = np.load(f"rostros/{archivo}")
            rostros_conocidos.append(encoding)
            nombres_conocidos.append(archivo.replace(".npy", "").upper())

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        # Procesar en pequeño para mayor fluidez
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Comparar contra toda la lista
            distancias = face_recognition.face_distance(rostros_conocidos, face_encoding)
            indice_mejor_match = np.argmin(distancias)
            
            # Umbral de seguridad (0.6 es el estándar)
            if distancias[indice_mejor_match] < 0.6:
                nombre = nombres_conocidos[indice_mejor_match]
                color = (0, 255, 0) # Verde
            else:
                nombre = "DESCONOCIDO"
                color = (0, 0, 255) # Rojo

            # Dibujar resultados
            top *= 4; right *= 4; bottom *= 4; left *= 4
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, nombre, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Multilogin Facial", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

login_multi()