# Fichier: app.py
import tkinter as tk
from PIL import Image, ImageDraw
import os

# Importation des modules créés aux étapes 3 et 4
from src.predictor import Predictor
from src.pretraitement import preprocess_image

class MNISTApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MNIST Studio")
        self.geometry("650x400")
        self.configure(bg="#f4f4f4")
        
        # Étape 5 : Chargement du modèle
        model_path = "models/mnist_cnn.h5"
        if os.path.exists(model_path):
            self.predictor = Predictor(model_path)
        else:
            self.predictor = None
            print(f"Attention : Le modèle est introuvable au chemin {model_path}.")

        # Image virtuelle (PIL) pour enregistrer le dessin en mémoire
        self.image = Image.new("RGB", (200, 200), "white")
        self.draw = ImageDraw.Draw(self.image)

        self.setup_ui()

    def setup_ui(self):
        # --- PANNEAU GAUCHE : Zone de dessin ---
        left_frame = tk.Frame(self, width=300, bg="#f4f4f4")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=20, pady=20)

        tk.Label(left_frame, text="MNIST Studio", font=("Arial", 16, "bold"), bg="#f4f4f4").pack()
        tk.Label(left_frame, text="Dessinez un chiffre (0-9)", font=("Arial", 10), bg="#f4f4f4").pack(pady=5)

        # Le Canvas pour dessiner à la souris
        self.canvas = tk.Canvas(left_frame, width=200, height=200, bg="white", cursor="cross", relief="solid", bd=1)
        self.canvas.pack(pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)

        # Boutons
        btn_frame = tk.Frame(left_frame, bg="#f4f4f4")
        btn_frame.pack()
        tk.Button(btn_frame, text="Effacer", width=10, command=self.clear_canvas).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Prédire", width=10, bg="#0078D7", fg="white", command=self.predict).pack(side=tk.LEFT, padx=5)

        # --- PANNEAU DROIT : Résultats ---
        right_frame = tk.Frame(self, width=300, bg="#e0e0e0", relief="sunken", bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=20, pady=20)

        tk.Label(right_frame, text="Résultat principal", font=("Arial", 12, "bold"), bg="#e0e0e0").pack(pady=10)
        
        # Affichage du chiffre prédit
        self.lbl_result = tk.Label(right_frame, text="?", font=("Arial", 72, "bold"), bg="#e0e0e0")
        self.lbl_result.pack(pady=10)

        # Affichage de la confiance et de l'état
        self.lbl_conf = tk.Label(right_frame, text="Score : --%", font=("Arial", 12, "bold"), fg="#0078D7", bg="#e0e0e0")
        self.lbl_conf.pack(pady=5)
        
        self.lbl_state = tk.Label(right_frame, text="En attente d'un dessin...", font=("Arial", 12), bg="#e0e0e0")
        self.lbl_state.pack(pady=5)

    def paint(self, event):
        # Dessiner sur le canvas visible (avec une épaisseur de trait pour bien simuler un stylo)
        x1, y1 = (event.x - 8), (event.y - 8)
        x2, y2 = (event.x + 8), (event.y + 8)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        
        # Dessiner la même chose sur l'image PIL en mémoire
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def clear_canvas(self):
        # Réinitialiser le canvas visuel
        self.canvas.delete("all")
        # Réinitialiser l'image en mémoire
        self.image = Image.new("RGB", (200, 200), "white")
        self.draw = ImageDraw.Draw(self.image)
        # Réinitialiser les textes
        self.lbl_result.config(text="?")
        self.lbl_conf.config(text="Score : --%")
        self.lbl_state.config(text="En attente d'un dessin...", fg="black")

    def predict(self):
        if self.predictor is None:
            self.lbl_state.config(text="Erreur: Modèle non chargé.", fg="red")
            return

        # 1. Prétraitement de l'image
        img_array = preprocess_image(self.image)
        
        # 2. Prédiction via le modèle
        pred, conf = self.predictor.predict(img_array)
        
        # 3. Mise à jour de l'affichage
        self.lbl_result.config(text=str(pred))
        conf_pct = conf * 100
        self.lbl_conf.config(text=f"Score : {conf_pct:.1f}%")

        # 4. Logique des couleurs pour l'état de confiance
        if conf_pct >= 90:
            self.lbl_state.config(text="Prédiction fiable", fg="green")
        elif conf_pct >= 70:
            self.lbl_state.config(text="Prédiction incertaine", fg="orange")
        else:
            self.lbl_state.config(text="Score trop faible", fg="red")