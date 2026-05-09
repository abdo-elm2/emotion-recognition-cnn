import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE

def create_generators():
    """
    Crée les générateurs de données pour l'entraînement, la validation et le test.
    """
    # Data augmentation pour l'entraînement
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,#decalage horizontal
        height_shift_range=0.1,#decalage vertical
        shear_range=0.1,#inclinaison de l'image
        zoom_range=0.1,#zoom avant/arriere
        horizontal_flip=True,#miroir horizontal tres util pour visage
        fill_mode='nearest',# remplis les pixel vides apres transformation
        validation_split=0.2  # 20% des données d'entraînement pour la validation
    )

    # Pour le test : seulement remise à l'échelle et seulemetent pour la normalisation car le test doit representer des donnes reelles donc on ne modifie pas les images
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Générateur d'entraînement
    train_generator = train_datagen.flow_from_directory(#dossier des images
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),#redimensionne a 48*48
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        class_mode='categorical',#sortie one hot just une classe
        subset='training',#utilise 80# de donnees
        shuffle=True#melange les images
    )

    # Générateur de validation
    validation_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',# 20% de donnees
        shuffle=True
    )

    # Générateur de test
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False# parceque si on laisse true prediction va etre different de labels pour conserver lordre des labels lors de levaluation
    )

    return train_generator, validation_generator, test_generator