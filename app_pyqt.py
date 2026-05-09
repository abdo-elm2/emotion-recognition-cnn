import sys#gestion système et chemins.
import os
import cv2#OpenCV pour capture vidéo et traitement d’images.
import numpy as np#manipulation des matrices.
import pandas as pd#export CSV et statistiques.
from collections import deque#structure de file rapide (non utilisée ici mais utile pour historique).
from datetime import datetime#horodatage des prédictions.
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QHBoxLayout, QWidget, QFrame, QTabWidget)#mportation des composants PyQt5 pour interface graphique (fenêtres, labels, boutons, timers, threads).
from PyQt5.QtGui import QImage, QPixmap, QFont#mportation des composants PyQt5 pour interface graphique (fenêtres, labels, boutons, timers, threads).
from PyQt5.QtCore import QTimer, Qt, pyqtSignal, QThread#mportation des composants PyQt5 pour interface graphique (fenêtres, labels, boutons, timers, threads).
from tensorflow.keras.models import load_model# charger le cnn
import matplotlib.pyplot as plt#ntégration de graphiques dans PyQt.
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas#ntégration de graphiques dans PyQt.
from src.config import MODELS_DIR, IMG_SIZE, EMOTIONS#Paramètres globaux : dossier modèles, taille des images, liste des émotions.

# --- Thread d'acquisition vidéo (ne fait que capturer) ---
class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)#Thread séparé pour capturer la vidéo sans bloquer l’UI.Signal émet chaque frame capturée

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.cap = cv2.VideoCapture(0)#Ouvre la caméra par défaut.

    def run(self):
        while self._run_flag:#lit une frame et l’envoie via le signal.
            ret, frame = self.cap.read()
            if ret:
                self.change_pixmap_signal.emit(frame)
            else:
                self.msleep(10)  # éviter de surcharger CPU si pas de frame
        self.cap.release()

    def stop(self):#Arrête proprement le thread.
        self._run_flag = False
        self.wait()

# --- Widget graphique matplotlib (optimisé) ---
class EmotionHistoryPlot(FigureCanvas):#Hérite de FigureCanvas pour afficher un graphique matplotlib dans PyQt. Initialise un graphique avec une courbe par émotion.
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig, self.ax = plt.subplots(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax.set_title("Évolution des émotions (dernières 100 frames)")
        self.ax.set_xlabel("Temps (frames)")
        self.ax.set_ylabel("Confiance")
        self.ax.set_ylim(0, 1)
        self.lines = {}
        for emotion in EMOTIONS:
            self.lines[emotion], = self.ax.plot([], [], label=emotion)
        self.ax.legend(loc='upper right', fontsize=8)
        self.fig.tight_layout()

    def update_plot(self, history):#met à jour les courbes avec les 100 dernières frames.
        if not history:
            return
        # On prend les 100 dernières frames
        hist = history[-100:]
        indices = list(range(len(hist)))
        data = {emotion: [] for emotion in EMOTIONS}
        for entry in hist:
            for emo in EMOTIONS:
                data[emo].append(entry['confidence'] if entry['emotion'] == emo else 0)
        for emotion, values in data.items():
            self.lines[emotion].set_data(indices, values)
        self.ax.relim()
        self.ax.autoscale_view(scalex=True, scaley=False)
        self.draw()

# --- Fenêtre principale ---
class EmotionApp(QMainWindow):#Fenêtre principale PyQt.
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Reconnaissance d'émotions - Version Pro")
        self.setGeometry(100, 100, 1200, 700)

        # Charger le modèle
        model_path = os.path.join(MODELS_DIR, 'best_model.h5')
        if not os.path.exists(model_path):
            # Fallback sur un autre nom si nécessaire
            model_path = os.path.join(MODELS_DIR, 'best_model_final.h5')
            if not os.path.exists(model_path):
                print(f"ERREUR: Modèle non trouvé dans {MODELS_DIR}")
                sys.exit(1)
        try:
            self.model = load_model(model_path)
            print(" Modèle chargé avec succès")
        except Exception as e:
            print(f"Erreur chargement modèle: {e}")
            sys.exit(1)

        self.emotions = EMOTIONS
        self.history = []          # historique des émotions détectées
        self.last_prediction_time = 0
        self.frame_count = 0
        #Stocke liste des émotions, historique des prédictions, temps de dernière prédiction.

        # Thread vidéo
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.on_new_frame)
        #Lance le thread vidéo et connecte le signal à on_new_frame.

        # Interface
        self.init_ui()
        #Construit l’interface graphique (onglets vidéo + graphique).

        # Timer pour rafraîchir l'affichage vidéo (25 fps)
        self.display_timer = QTimer()
        self.display_timer.timeout.connect(self.update_display)
        self.display_timer.start(40)  # 25 fps
        #Timer pour rafraîchir l’affichage vidéo.

        # Timer pour les statistiques (1 fois par seconde)
        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats)
        self.stats_timer.start(1000)
        #Timer pour mettre à jour les statistiques chaque seconde.

        # Dernière frame reçue
        self.current_frame = None

        # Démarrer l'acquisition
        self.thread.start()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        tabs = QTabWidget()
        # Onglet vidéo
        tab_video = QWidget()
        video_layout = QHBoxLayout(tab_video)

        left_layout = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setFrameShape(QFrame.Box)
        self.video_label.setText("En attente de la caméra...")
        self.video_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.video_label)

        btn_layout = QHBoxLayout()
        self.btn_export = QPushButton("📊 Exporter CSV")
        self.btn_export.clicked.connect(self.export_csv)
        btn_layout.addWidget(self.btn_export)

        self.btn_quit = QPushButton("❌ Quitter")
        self.btn_quit.clicked.connect(self.close)
        btn_layout.addWidget(self.btn_quit)

        left_layout.addLayout(btn_layout)

        self.emotion_label = QLabel("Émotion : ")
        self.emotion_label.setFont(QFont('Arial', 14))
        left_layout.addWidget(self.emotion_label)

        self.fps_label = QLabel("FPS affichage : 0")
        self.fps_label.setFont(QFont('Arial', 10))
        left_layout.addWidget(self.fps_label)

        self.stats_label = QLabel("Stats session :\n")
        self.stats_label.setFont(QFont('Arial', 10))
        left_layout.addWidget(self.stats_label)

        video_layout.addLayout(left_layout)

        # Onglet graphique
        tab_graph = QWidget()
        graph_layout = QVBoxLayout(tab_graph)
        self.history_plot = EmotionHistoryPlot(tab_graph, width=6, height=4)
        graph_layout.addWidget(self.history_plot)

        tabs.addTab(tab_video, "Caméra")
        tabs.addTab(tab_graph, "Historique des émotions")

        main_layout = QVBoxLayout(central_widget)
        main_layout.addWidget(tabs)

    def on_new_frame(self, frame):
        """Appelé par le thread vidéo à chaque nouvelle frame."""
        self.current_frame = frame
        #Stocke la dernière frame reçue du thread.

    def update_display(self):
        """Rafraîchit l'affichage et lance la prédiction périodiquement."""
        if self.current_frame is None:
            return

        frame = self.current_frame.copy()
        # Limiter la prédiction à une fois toutes les 0.2 secondes
        now = datetime.now().timestamp()
        if now - self.last_prediction_time > 0.2:
            self.last_prediction_time = now
            frame, emotion, confidence = self.process_frame(frame)
            # Mettre à jour l'étiquette
            self.emotion_label.setText(f"Émotion : {emotion} ({confidence:.2f})")
            # Ajouter à l'historique
            self.history.append({
                'timestamp': now,
                'emotion': emotion,
                'confidence': confidence
            })
            if len(self.history) > 500:
                self.history.pop(0)
            # Mettre à jour le graphique (pas trop souvent)
            if len(self.history) % 5 == 0:
                self.history_plot.update_plot(self.history)
        else:
            # On affiche simplement la frame sans refaire la prédiction
            # Mais on doit quand même dessiner le rectangle et le texte
            # Pour simplifier, on reprend la dernière prédiction connue
            # On va réutiliser la même frame traitée précédemment ? 
            # Pour éviter de recalculer, on garde en mémoire la dernière frame annotée.
            # On va plutôt stocker la dernière frame annotée.
            if hasattr(self, 'last_annotated_frame'):
                frame = self.last_annotated_frame
            else:
                # Si aucune frame annotée, on fait une prédiction quand même
                frame, emotion, confidence = self.process_frame(frame)
                self.emotion_label.setText(f"Émotion : {emotion} ({confidence:.2f})")
                self.last_annotated_frame = frame

        # Convertir pour affichage
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image))
        #Rafraîchit l’affichage vidéo.Limite les prédictions à une toutes les 0.2s.Met à jour le label d’émotion et l’historique.Convertit la frame OpenCV → QImage → QPixmap pour affichage.

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        emotion_default = "neutre"
        confidence_default = 0.0

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            if face.size == 0:
                continue
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            face = face.astype('float32') / 255.0
            face = np.expand_dims(face, axis=0)
            face = np.expand_dims(face, axis=-1)

            try:
                preds = self.model.predict(face, verbose=0)[0]
                idx = np.argmax(preds)
                emotion = self.emotions[idx]
                confidence = preds[idx]
            except Exception as e:
                print(f"Erreur prédiction: {e}")
                emotion = emotion_default
                confidence = confidence_default

            # Dessiner sur la frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{emotion} ({confidence:.2f})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            # Ne traite que le premier visage
            self.last_annotated_frame = frame
            return frame, emotion, confidence

        # Aucun visage détecté
        self.last_annotated_frame = frame
        return frame, emotion_default, confidence_default
    #Convertit en niveaux de gris.Détecte les visages avec Haar Cascade.Prépare l’image (resize, normalisation, reshape).Prédit l’émotion avec le modèle CNN.Dessine rectangle + texte sur la frame.Retourne frame annotée + émotion + confiance.

    def update_stats(self):
        if not self.history:
            return
        df = pd.DataFrame(self.history)
        counts = df['emotion'].value_counts()
        if len(counts) == 0:
            return
        top_emotion = counts.idxmax()
        top_percent = (counts.max() / len(df)) * 100
        text = f"Session : {len(df)} frames\n Émotion dominante : {top_emotion} ({top_percent:.1f}%)"
        self.stats_label.setText(text)
        #Analyse l’historique avec pandas.Affiche l’émotion dominante et son pourcentage

    def export_csv(self):
        if not self.history:
            print("Aucune donnée à exporter.")
            return
        df = pd.DataFrame(self.history)
        filename = f"emotion_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f" Historique exporté vers {filename}")
        #Exporte l’historique des émotions en fichier CSV avec timestamp.

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()
        #Arrête le thread vidéo quand la fenêtre est fermée.

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EmotionApp()
    window.show()
    sys.exit(app.exec_())
    #Lance l’application PyQt5.