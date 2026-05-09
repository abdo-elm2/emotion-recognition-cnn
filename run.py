#!/usr/bin/env python3
"""
Point d'entrée principal pour le projet de reconnaissance d'émotions.
Permet de lancer l'entraînement, l'évaluation ou l'application temps réel.
"""

import sys
from src.train import train_model
from src.evaluate import evaluate_model
from src.realtime import run_realtime

def print_usage():
    print("Usage:")
    print("  python run.py train      # Lancer l'entraînement")
    print("  python run.py evaluate   # Évaluer le modèle sur le jeu de test")
    print("  python run.py realtime   # Lancer la reconnaissance en temps réel")
    print("  python run.py help       # Afficher cette aide")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)
    
    command = sys.argv[1].lower()
    if command == "train":
        train_model()
    elif command == "evaluate":
        evaluate_model()
    elif command == "realtime":
        run_realtime()
    elif command == "help":
        print_usage()
    else:
        print(f"Commande inconnue : {command}")
        print_usage()
        sys.exit(1)