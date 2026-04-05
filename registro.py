import cv2
import face_recognition
import numpy as np
import os

def registrar_rostro():
    # 1. Inicializar la cámara
    cap = cv2.VideoCapture(0)
    print("Enfoca tu rostro y presiona 's' para guardar o 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mostrar el video en vivo
        cv2.imshow("Registro de Rostro", frame)

        # Esperar tecla
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            # Convertir de BGR (OpenCV) a RGB (face_recognition)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Localizar rostros
            face_locations = face_recognition.face_locations(rgb_frame)
            
            if len(face_locations) == 1:
                # Extraer los 128 encodings (características matemáticas)
                encoding = face_recognition.face_encodings(rgb_frame, face_locations)[0]
                
                # Guardar el encoding en un archivo binario
                np.save("rostro_autorizado.npy", encoding)
                print("¡Rostro registrado y guardado exitosamente como 'rostro_autorizado.npy'!")
                break
            elif len(face_locations) == 0:
                print("Error: No se detecta ningún rostro. Intenta de nuevo.")
            else:
                print("Error: Hay más de un rostro en la imagen. Solo debe haber uno.")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    registrar_rostro()