# views.py — Endpoint DRF du microservice IA
# Route : POST /api/ia/predict/
# Body  : multipart/form-data, champ "xray" = fichier image

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser
from PIL import Image

from .apps import IaConfig


class PredictView(APIView):
    """
    Reçoit une image radiologique, retourne la prédiction complète.

    Request  : POST multipart/form-data {"xray": <fichier>}
    Response : JSON {prediction, confidence, professional_message, heatmap_base64}
    """
    parser_classes = [MultiPartParser]

    def post(self, request):
        print("HEADERS Django :", request.headers)
        print("FILES Django :", request.FILES.keys())
        print("POST Django :", request.POST.keys())

        file = request.FILES.get("xray")
        if not file:
            return Response(
                {"error": "Champ 'xray' manquant dans la requête."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Validation MIME légère
        if not file.content_type.startswith("image/"):
            return Response(
                {"error": f"Type MIME invalide : {file.content_type}"},
                status=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            )

        try:
            image  = Image.open(file)
            result = IaConfig.predictor.predict(image)
            return Response(result, status=status.HTTP_200_OK)

        except Exception as exc:
            # Log serveur + réponse générique (ne pas exposer la stacktrace)
            import logging
            logging.getLogger("ia").exception("Erreur inférence")
            return Response(
                {"error": "Erreur interne du service IA.", "detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
