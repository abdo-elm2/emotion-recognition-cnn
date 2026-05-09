from tensorflow.keras import layers, models#importer les blocs de construction Keras (couches et conteneur Sequential
from src.config import NUM_CLASSES, IMG_SIZE#utiliser des constantes de configuration (nombre de classes et taille d’image) pour rendre le modèle réutilisable.

def create_cnn_model():
    """
    Définit et retourne le modèle CNN.
    """
    model = models.Sequential([#empiler des couches dans l’ordre; simple et lisible pour des architectures feed‑forward.

        # Bloc 1
        layers.Conv2D(64, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),#filtre 3×3, 64 cartes de caractéristiques; ReLU pour non‑linéarité. Pourquoi 64 : bon compromis capacité/complexité pour extraire motifs basiques (bords, textures).
        layers.BatchNormalization(),# : normalise activations par mini‑batch pour stabiliser et accélérer l’apprentissage. Raison : réduit l’« internal covariate shift 
        layers.Conv2D(64, (3,3), activation='relu'),#deuxième convolution pour apprendre combinaisons plus complexes.
        layers.BatchNormalization(),#stabiliser après la convolution.
        layers.MaxPooling2D(2,2),#réduit la résolution spatiale par 2, diminue paramètres et rend invariants aux petites translations.
        layers.Dropout(0.25),#régularisation pour éviter surapprentissage en désactivant aléatoirement 25% des neurones.

        # Bloc 2
        layers.Conv2D(128, (3,3), activation='relu'),#couches plus profondes apprennent caractéristiques plus abstraites; augmenter les filtres compense la perte d’information spatiale. Dropout légèrement plus fort pour contrer surapprentissage accru.
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.3),

        # Bloc 3
        layers.Conv2D(256, (3,3), activation='relu'),#encore plus de capacité pour capturer traits complexes d’expressions faciales; Dropout plus élevé car modèle plus expressif.
        layers.BatchNormalization(),
        layers.Conv2D(256, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.4),

        # Classificateur
        layers.Flatten(),#transforme cartes 2D en vecteur 1D pour couches denses.
        layers.Dense(512, activation='relu'),#couche fully connected pour combiner caractéristiques globales; 512 est un choix courant équilibré.
        layers.BatchNormalization(),#stabiliser activations avant la couche de sortie.
        layers.Dropout(0.5),# forte régularisation avant la décision finale.
        layers.Dense(NUM_CLASSES, activation='softmax')#sortie de probabilités pour chaque classe d’émotion; softmax pour classification multi‑classe.
    ])
    return model