import cv2
import face_recognition
import numpy as np

def iniciar_login():
    # 1. Cargar el rostro autorizado (los 128 puntos matemáticos)
    try:
        rostro_referencia = np.load("rostro_autorizado.npy")
        print("Perfil facial cargado exitosamente.")
    except FileNotFoundError:
        print("Error: No se encontró 'rostro_autorizado.npy'. Registra tu rostro primero.")
        return

    cap = cv2.VideoCapture(0)
    print("Iniciando reconocimiento facial... Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Reducir el tamaño de la imagen para que el procesamiento sea más rápido
        frame_pequeno = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = cv2.cvtColor(frame_pequeno, cv2.COLOR_BGR2RGB)

        # Buscar rostros en la cámara
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Comparar el rostro de la cámara con el guardado
            # tolerance=0.6 es el estándar. Menos de 0.6 es más estricto.
            match = face_recognition.compare_faces([rostro_referencia], face_encoding, tolerance=0.5)
            
            nombre = "DESCONOCIDO - ACCESO DENEGADO"
            color = (0, 0, 255) # Rojo

            if match[0]:
                nombre = "WALTER VELASCO - ACCESO CONCEDIDO"
                color = (0, 255, 0) # Verde

            # Dibujar el cuadro y el nombre (escalando de nuevo a tamaño original)
            top *= 4; right *= 4; bottom *= 4; left *= 4
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, nombre, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Login Facial", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    iniciar_login()