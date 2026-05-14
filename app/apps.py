from django.apps import AppConfig
import os
from django.apps import AppConfig
from transformers import ViTForImageClassification, ViTImageProcessor


"""
class AppConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'app'

    # Déterminer le chemin de base du projet dynamiquement
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, 'app', 'model', 'pneumonia_classification')

    # Chargement unique au démarrage
    print(f"--- Chargement du modèle depuis : {MODEL_PATH} ---")
    model = ViTForImageClassification.from_pretrained(MODEL_PATH)
    processor = ViTImageProcessor.from_pretrained(MODEL_PATH)
    model.eval()"""

# apps.py — Chargement singleton du modèle ViT au démarrage Django
# Le modèle est instancié UNE SEULE FOIS dans AppConfig.ready()
# pour éviter de recharger 400 Mo à chaque requête.


class IaConfig(AppConfig):
    name = "app"
    verbose_name = "Microservice IA Pneumonie"
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def ready(self):
        """
        Appelé une seule fois par Django au démarrage du processus.
        Charge PneumoniaPredictor et le stocke comme attribut de classe.
        Accessible partout via : IaConfig.predictor
        """
        # Évite le double chargement en mode --reload (développement)
        if os.environ.get("RUN_MAIN") == "true" or not _is_dev_server():
            from .predictor import PneumoniaPredictor
            model_dir = os.path.join(self.BASE_DIR, 'app', 'model', 'pneumonia_classification')
            IaConfig.predictor = PneumoniaPredictor.load(
                model_dir=model_dir,
                device="auto",
            )
            print(f"[IaConfig] Modèle chargé depuis : {model_dir}")


def _is_dev_server() -> bool:
    import sys
    return "runserver" in sys.argv






