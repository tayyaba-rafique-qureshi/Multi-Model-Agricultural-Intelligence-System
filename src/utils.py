# =============================================================================
# utils.py  —  Shared helper functions
# Multi-Model Agricultural Intelligence System | Bahria University BSE-6A
# =============================================================================
# PURPOSE:
#   Small reusable functions used by both models.py and gui.py.
#   Centralising them here means if something changes (e.g. the models folder
#   path), you fix it in ONE place instead of every file.
# =============================================================================

import os
import joblib

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_model(filename):
    """
    Loads a serialized model or object from the models/ folder.

    WHY joblib?
      joblib is faster than pickle for numpy arrays (which sklearn models
      contain internally). It is the official recommended way to save/load
      sklearn models.

    Usage:
      dt_model = load_model("decision_tree.pkl")
      scaler   = load_model("scaler.pkl")
    """
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            f"Run models.py first to train and save the models."
        )
    return joblib.load(path)


def get_agronomic_guidance(cluster_id):
    """
    Returns a plain-English recommendation for each soil cluster.

    WHY hardcoded here?
      The KMeans model only gives a cluster NUMBER (0, 1, 2...).
      It cannot generate text. So we map numbers to human-readable
      guidance here, which the GUI then displays to the farm manager.

    This is called "expert system" integration — combining ML output
    with domain knowledge.
    """
    guidance = {
        0: "Low-nutrient soil zone. Recommend NPK fertilization before planting.",
        1: "Balanced nutrient profile. Suitable for most cereal crops.",
        2: "High nitrogen zone. Ideal for leafy crops; monitor for over-fertilization.",
        3: "High potassium zone. Well-suited for root vegetables and tubers.",
        4: "Acidic soil zone. Apply lime treatment to raise pH before sowing.",
    }
    return guidance.get(cluster_id, f"Soil cluster {cluster_id}. Consult local agronomist.")


def format_metrics(metrics_dict):
    """
    Formats a dictionary of metric names and values into a
    clean printable string for console output.

    Example:
      format_metrics({'Accuracy': 0.9864, 'Precision': 0.9871})
      ->  "  Accuracy  : 0.9864
            Precision  : 0.9871"
    """
    lines = []
    for key, val in metrics_dict.items():
        if isinstance(val, float):
            lines.append(f"  {key:<20}: {val:.4f}")
        else:
            lines.append(f"  {key:<20}: {val}")
    return "\n".join(lines)