import os
import tensorflow as tf#accès système et TF.
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.config import MODELS_DIR, LEARNING_RATE, EPOCHS, PATIENCE
from src.data_preprocessing import create_generators# récupère train/val/test generators (généralement ImageDataGenerator.flow_from_directory).
from src.model import create_cnn_model

def train_model():
    # Récupérer les générateurs
    train_gen, val_gen, _ = create_generators()#on récupère itérateurs qui fournissent batches d’images et labels encodés (one‑hot si categorical_crossentropy).

    # Créer le modèle
    model = create_cnn_model()#instancie l’architecture définie dans model.py
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),#adaptatif, stable pour classification multi‑classe
        loss='categorical_crossentropy',#adaptée à classification multi‑classe avec softmax.
        metrics=['accuracy']#métrique simple pour suivre la performance.
    )
    model.summary()#Affiche l’architecture et nombre de paramètres (utile pour debug).

    # Callbacks
    checkpoint = ModelCheckpoint(#Sauvegarde le meilleur modèle selon val_accuracy.
        filepath=os.path.join(MODELS_DIR, 'best_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max'
    )
    early_stop = EarlyStopping(#Stoppe l’entraînement si val_accuracy ne s’améliore pas après PATIENCE epochs. Restaure les meilleurs poids observés.
        monitor='val_accuracy',
        patience=PATIENCE,
        restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(#Réduit le LR si val_loss stagne, pour affiner convergence.
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-7
    )

    # Entraînement
    history = model.fit(
        train_gen,
        steps_per_epoch=train_gen.samples // train_gen.batch_size,# nombre de batches par epoch.
        epochs=EPOCHS,#nombre total d’epochs.
        validation_data=val_gen,#données de validation.
        validation_steps=val_gen.samples // val_gen.batch_size,
        callbacks=[checkpoint, early_stop, reduce_lr]#interventions automatiques pendant l’entraînement.
    )

    # Sauvegarde du modèle final
    model.save(os.path.join(MODELS_DIR, 'emotion_detector_final.h5'))
    print("Modèle sauvegardé dans", MODELS_DIR)

    return history

if __name__ == "__main__":#Permet d’exécuter l’entraînement directement en lançant le script.
    train_model()
