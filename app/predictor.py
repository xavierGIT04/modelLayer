# predictor.py — IA Explicable pour professionnels de santé
import io, os, base64
import numpy as np
import torch, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

IMAGE_SIZE = 224
N_PATCHES  = IMAGE_SIZE // 16   # 14
LABELS     = ["NORMAL", "PNEUMONIA"]

# Colormap médicale : bleu (sain) → blanc → rouge (alerte)
MEDICAL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "medical",
    [(0.10, 0.40, 0.70), (0.95, 0.95, 0.95), (0.85, 0.12, 0.12)], N=256,
)

# Zones anatomiques pulmonaires mappées sur la grille 14×14
ANATOMICAL_ZONES = {
    "apex droit"                  : (slice(0, 4),   slice(7, 14)),
    "apex gauche"                 : (slice(0, 4),   slice(0, 7)),
    "hile droit"                  : (slice(4, 8),   slice(7, 14)),
    "hile gauche"                 : (slice(4, 8),   slice(0, 7)),
    "base droite"                 : (slice(8, 12),  slice(7, 14)),
    "base gauche"                 : (slice(8, 12),  slice(0, 7)),
    "zone diaphragmatique droite" : (slice(11, 14), slice(7, 14)),
    "zone diaphragmatique gauche" : (slice(11, 14), slice(0, 7)),
    "zone péri-hilaire centrale"  : (slice(4, 10),  slice(4, 10)),
}


def _analyze_zones(grid14: np.ndarray, label: str) -> dict:
    """Identifie les zones activées et génère une narrative clinique."""
    p70 = float(np.percentile(grid14, 70))
    p45 = float(np.percentile(grid14, 45))

    activated = []
    for name, (rs, cs) in ANATOMICAL_ZONES.items():
        score = float(grid14[rs, cs].mean())
        if score >= p70:
            activated.append({"name": name, "intensity": "élevée",  "score": round(score, 3)})
        elif score >= p45:
            activated.append({"name": name, "intensity": "modérée", "score": round(score, 3)})
    activated.sort(key=lambda z: z["score"], reverse=True)

    dominant = activated[0]["name"] if activated else "zone centrale"

    if label == "PNEUMONIA":
        zones_str = ", ".join(
            f"{z['name']} (activation {z['intensity']})" for z in activated[:3]
        ) if activated else "zone centrale (distribution diffuse)"
        narrative = (
            f"Foyers d'opacité détectés dans : {zones_str}. "
            f"Zone de plus forte activation : {dominant}. "
            f"Aspect compatible avec un infiltrat alvéolaire infectieux. "
            f"Corrélation clinico-biologique recommandée."
        )
    else:
        zones_str = ", ".join(z["name"] for z in activated[:2]) if activated \
                    else "les zones hilaires"
        narrative = (
            f"Champs pulmonaires libres. Activité modérée en {zones_str} "
            f"correspondant aux structures vasculaires normales. "
            f"Aucun infiltrat évocateur identifié."
        )

    return {"activated_zones": activated, "dominant_zone": dominant, "narrative": narrative}


def _rollout(attentions, edge_margin=1, sigma=1.0, clahe_clip=2.0,
             clahe_grid=(4, 4), residual=0.3) -> tuple:
    """Retourne (rollout_224 [0,1], rollout_14 [0,1])."""
    result = None
    for layer in attentions:
        avg = layer[0].mean(dim=0)
        I   = torch.eye(avg.shape[0], device=avg.device)
        avg = residual * I + (1 - residual) * avg
        avg = avg / avg.sum(dim=-1, keepdim=True).clamp(1e-8)
        result = avg if result is None else torch.matmul(result, avg)

    g14 = result[0, 1:].cpu().float().numpy().reshape(N_PATCHES, N_PATCHES)
    if edge_margin > 0:
        mask = np.zeros_like(g14)
        mask[edge_margin:-edge_margin, edge_margin:-edge_margin] = 1.0
        g14 *= mask

    g14n = (g14 - g14.min()) / (g14.max() - g14.min() + 1e-8)
    g14s = gaussian_filter(g14n, sigma=sigma)
    u8   = (g14s / (g14s.max() + 1e-8) * 255).astype(np.uint8)
    up   = cv2.resize(u8, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    r224 = clahe.apply(up).astype(np.float32) / 255.0
    return r224, g14n


def _clinical_heatmap_b64(rollout_224: np.ndarray, orig: Image.Image, alpha=0.52) -> str:
    """
    PNG côte-à-côte : [radio originale | superposition médicale | colorbar annotée].
    Colorbar libellée pour un lecteur non-radiologue.
    Tout via BytesIO — aucun fichier sur disque.
    """
    S    = (IMAGE_SIZE, IMAGE_SIZE)
    o    = np.array(orig.convert("RGB").resize(S), dtype=np.float32) / 255.0
    h    = MEDICAL_CMAP(rollout_224)[:, :, :3]
    mix  = np.clip((1 - alpha) * o + alpha * h, 0, 1)

    fig  = plt.figure(figsize=(9, 4.2), facecolor="#0d1117")
    gs   = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.08],
                             wspace=0.04, left=0.02, right=0.96, top=0.82, bottom=0.12)
    ax0, ax1, ax2 = (fig.add_subplot(gs[0, i]) for i in range(3))

    for ax, img, t in [(ax0, o, "Radiographie originale"), (ax1, mix, "Carte d'attention IA")]:
        ax.imshow(img); ax.set_title(t, color="#c9d1d9", fontsize=9, pad=5); ax.axis("off")

    cb = ColorbarBase(ax2, cmap=MEDICAL_CMAP,
                      norm=mcolors.Normalize(0, 1), orientation="vertical")
    cb.set_ticks([0.05, 0.50, 0.95])
    cb.set_ticklabels(["Zone\nsaine", "Neutre", "Zone\nd'alerte"], fontsize=7, color="#c9d1d9")
    cb.outline.set_edgecolor("#444c56")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig); buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


class PneumoniaPredictor:
    """Singleton ViT explicable — instancié une fois dans AppConfig.ready()."""

    def __init__(self, model, processor, device):
        self.model  = model.to(device).eval()
        self.device = device
        self.tf     = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
        ])

    @classmethod
    def load(cls, model_dir: str, device="auto") -> "PneumoniaPredictor":
        d = os.path.abspath(model_dir)
        assert os.path.isdir(d), f"Modèle introuvable : {d}"
        dev  = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                            (device if device != "auto" else "cpu"))
        proc = AutoImageProcessor.from_pretrained(d, local_files_only=True)
        mdl  = AutoModelForImageClassification.from_pretrained(
            d, local_files_only=True, attn_implementation="eager")
        print(f"[PneumoniaPredictor] ✓ {dev}")
        return cls(mdl, proc, dev)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        """
        Retourne le JSON structuré complet.

        {
          "prediction"    : "NORMAL" | "PNEUMONIA",
          "confidence"    : float (0–100),
          "raw"           : { "normal": float, "pneumonia": float },
          "clinical"      : {
              "alert_level"        : "ALERTE" | "NORMAL",
              "summary"            : str,   ← vue primaire (message court)
              "professional_message": str,  ← compte-rendu formel
              "attention_analysis" : {
                  "activated_zones": [...],
                  "dominant_zone"  : str,
                  "narrative"      : str,   ← explication anatomique textuelle
              }
          },
          "heatmap_base64": str  ← PNG côte-à-côte avec légende couleur
        }
        """
        image   = image.convert("RGB")
        pv      = self.tf(image).unsqueeze(0).to(self.device)
        out     = self.model(pixel_values=pv, output_attentions=True)
        probs   = torch.softmax(out.logits, dim=-1)[0].cpu().numpy()
        lid     = int(probs.argmax())
        label   = LABELS[lid]
        conf    = float(probs[lid]) * 100

        r224, r14 = _rollout(out.attentions)
        zones     = _analyze_zones(r14, label)
        heatmap   = _clinical_heatmap_b64(r224, image)

        pneumo = label == "PNEUMONIA"
        return {
            "prediction": label,
            "confidence": round(conf, 2),
            "raw": {
                "normal"   : round(float(probs[0]) * 100, 2),
                "pneumonia": round(float(probs[1]) * 100, 2),
            },
            "clinical": {
                "alert_level"         : "ALERTE" if pneumo else "NORMAL",
                "summary"             : ("⚠ Alerte : Suspicion de Pneumonie détectée"
                                         if pneumo else
                                         "✓ Aucun signe radiologique de pneumonie"),
                "professional_message": (
                    "Signes radiologiques compatibles avec une pneumonie. "
                    "Opacités alvéolaires détectées. Corrélation clinique requise."
                    if pneumo else
                    "Champs pulmonaires libres. Aucun infiltrat évocateur identifié."
                ),
                "attention_analysis": zones,
            },
            "heatmap_base64": heatmap,
        }