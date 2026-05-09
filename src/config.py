import os

# Chemins des données
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Paramètres des images
IMG_SIZE = 48
BATCH_SIZE = 64
NUM_CLASSES = 7
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Paramètres d'entraînement
LEARNING_RATE = 0.001
EPOCHS = 50
PATIENCE = 10

# Créer les dossiers nécessaires
os.makedirs(MODELS_DIR, exist_ok=True)