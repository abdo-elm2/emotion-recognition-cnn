import os
import numpy as np#manipuler les vecteurs/matrices (utile pour prédictions).
import matplotlib.pyplot as plt#isualisation (matrice de confusion).
import seaborn as sns
from tensorflow.keras.models import load_model#charger un modèle Keras sauvegardé.
from sklearn.metrics import classification_report, confusion_matrix#métriques de performance détaillées.
from src.data_preprocessing import create_generators#écupère les générateurs train/val/test.
from src.config import MODELS_DIR, EMOTIONS#dossier où sont stockés les modèle et liste de classes

def evaluate_model(model_path=None):#Définition de la fonction d’évaluation. Paramètre optionnel model_path.
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, 'best_model.h5')#Si aucun chemin n’est donné, on utilise par défaut le meilleur modèle sauvegardé.
    
    # Charger le modèle
    model = load_model(model_path)#Charge le modèle Keras (architecture + poids).
    
    # Récupérer le générateur de test
    _, _, test_gen = create_generators()#Récupère uniquement le générateur de test (les deux premiers sont ignorés).
    
    # Évaluation
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"Perte sur le test : {test_loss:.4f}")
    print(f"Précision sur le test : {test_acc*100:.2f}%")
    #model.evaluate calcule la loss et la accuracy sur le jeu de test. Affiche les résultats formatés.
    
    # Prédictions pour la matrice de confusion
    test_gen.reset()#remet le générateur au début.
    Y_pred = model.predict(test_gen)#produit les probabilités pour chaque classe.
    y_pred = np.argmax(Y_pred, axis=1)#convertit en labels prédits (classe la plus probable
    y_true = test_gen.classes#labels réels du jeu de test.
    
    # Rapport de classification
    print("\nRapport de classification :")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))#Affiche précision, rappel, f1-score pour chaque classe associe les indices aux noms des émotions
    
    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=EMOTIONS, yticklabels=EMOTIONS)#visualisation colorée avec annotations.
    plt.title('Matrice de confusion')
    plt.ylabel('Vraie étiquette')
    plt.xlabel('Étiquette prédite')
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'confusion_matrix.png'))
    plt.show()

if __name__ == "__main__":
    evaluate_model()