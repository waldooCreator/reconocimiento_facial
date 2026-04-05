import cv2
import face_recognition
import numpy as np
import os

def registrar_nuevo_usuario():
    # Crear carpeta si no existe
    if not os.path.exists("rostros"):
        os.makedirs("rostros")

    nombre = input("Introduce el nombre del usuario a registrar: ").lower()
    ruta_archivo = f"rostros/{nombre}.npy"

    cap = cv2.VideoCapture(0)
    print(f"Registrando a {nombre}. Presiona 's' para capturar.")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Registro", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('s'):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb)
            
            if len(locs) == 1:
                encoding = face_recognition.face_encodings(rgb, locs)[0]
                np.save(ruta_archivo, encoding)
                print(f"¡Usuario '{nombre}' registrado con éxito!")
                break
            else:
                print("Error: Asegúrate de que solo haya UN rostro visible.")

    cap.release()
    cv2.destroyAllWindows()

registrar_nuevo_usuario()