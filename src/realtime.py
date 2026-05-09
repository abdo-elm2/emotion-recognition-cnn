import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from src.config import MODELS_DIR, IMG_SIZE, EMOTIONS

def run_realtime(model_path=None):
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, 'emotion_detector_final.h5')
    
    # Charger le modèle
    model = load_model(model_path)
    
    # Initialiser la caméra
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la caméra.")
        return
    
    # Charger le classifieur de visage Haar Cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    print("Appuyez sur 'q' pour quitter.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erreur de capture.")
            break
        
        # Conversion en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Détection des visages
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        for (x, y, w, h) in faces:
            # Extraire la région du visage
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi = roi.astype('float32') / 255.0
            roi = np.expand_dims(roi, axis=0)   # (1, 48, 48)
            roi = np.expand_dims(roi, axis=-1)  # (1, 48, 48, 1)
            
            # Prédiction
            pred = model.predict(roi, verbose=0)[0]
            label = EMOTIONS[np.argmax(pred)]
            confidence = np.max(pred)
            
            # Dessiner le rectangle et le texte
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow('Reconnaissance d\'émotions en temps réel', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime()