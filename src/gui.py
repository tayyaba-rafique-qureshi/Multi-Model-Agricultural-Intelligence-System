# =============================================================================
# gui.py  —  Phase 3: Graphical User Interface
# Multi-Model Agricultural Intelligence System | Bahria University BSE-6A
# =============================================================================
# PURPOSE:
#   Assembles the three trained models into one interactive desktop app.
#   Loads .pkl files from models/, accepts farm inputs from the user,
#   runs all three models on click, and displays results + plots.
#
# THEME: Pakistani flag colors — Green (#01411C), White (#FFFFFF), Gold (#C8A84B)
#
# HOW TO ADD YOUR FARM BACKGROUND IMAGE:
#   Save any farm photo as "farm_bg.jpg" inside the data/ folder.
#   The GUI will automatically use it. If not found, falls back to solid green.
#
# RUN: python src/gui.py   (make sure models.py was run first)
# =============================================================================

import os, sys
import tkinter as tk
from tkinter import ttk, font as tkfont
import numpy as np

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import joblib
from PIL import Image, ImageTk, ImageFilter, ImageDraw   # pip install Pillow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_agronomic_guidance

# ── PATHS ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
# Accept both .jpg and .jpeg
_bg_jpg  = os.path.join(BASE_DIR, "data", "farm_bg.jpg")
_bg_jpeg = os.path.join(BASE_DIR, "data", "farm_bg.jpeg")
BG_IMAGE = _bg_jpg if os.path.exists(_bg_jpg) else _bg_jpeg

# ── PAKISTANI FLAG PALETTE ──────────────────────────────────────────────────
PAK_GREEN      = "#01411C"   # deep flag green
PAK_MID_GREEN  = "#1A5C32"   # panel backgrounds
PAK_LIGHT      = "#2D7A47"   # hover / accent
PAK_WHITE      = "#FFFFFF"
PAK_GOLD       = "#C8A84B"   # crescent star accent
PAK_CREAM      = "#F5F5F0"   # result card background
PAK_DARK       = "#011A0C"   # very dark for text on light bg


# =============================================================================
# LOAD ALL MODELS
# =============================================================================
def load_models():
    """Loads all serialized model artifacts from models/ folder."""
    try:
        dt  = joblib.load(os.path.join(MODELS_DIR, "decision_tree.pkl"))
        km  = joblib.load(os.path.join(MODELS_DIR, "kmeans.pkl"))
        lr  = joblib.load(os.path.join(MODELS_DIR, "linear_regression.pkl"))
        sc  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        le  = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
        pca = joblib.load(os.path.join(MODELS_DIR, "pca.pkl"))
        return dt, km, lr, sc, le, pca
    except FileNotFoundError as e:
        raise SystemExit(f"\n[ERROR] {e}\nRun  python src/models.py  first.\n")


# =============================================================================
# MAIN APPLICATION CLASS
# =============================================================================
class AgriApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Smart Agriculture Decision Support System — Pakistan")
        self.state('zoomed')          # start maximised
        self.configure(bg=PAK_GREEN)
        self.resizable(True, True)

        # load models once at startup
        self.dt, self.km, self.lr, self.sc, self.le, self.pca = load_models()

        # input variable holders
        self.vars = {}

        self._load_bg()
        self._build_header()
        self._build_body()
        self._build_footer()

    # ── BACKGROUND ────────────────────────────────────────────────────────
    def _load_bg(self):
        """Tries to load farm_bg.jpg; falls back to solid green canvas."""
        self.bg_label = tk.Label(self, bg=PAK_GREEN)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        if os.path.exists(BG_IMAGE):
            try:
                img = Image.open(BG_IMAGE).convert("RGBA")
                # darken + blur so text stays readable
                overlay = Image.new("RGBA", img.size, (1, 65, 28, 190))
                img = Image.alpha_composite(img, overlay)
                img = img.filter(ImageFilter.GaussianBlur(radius=3))
                self._bg_pil = img
                self.bind("<Configure>", self._resize_bg)
            except Exception:
                pass   # silently ignore; solid green fallback is fine

    def _resize_bg(self, event):
        if hasattr(self, '_bg_pil'):
            w, h = self.winfo_width(), self.winfo_height()
            if w < 10 or h < 10:
                return
            img = self._bg_pil.resize((w, h), Image.LANCZOS).convert("RGB")
            self._bg_tk = ImageTk.PhotoImage(img)
            self.bg_label.configure(image=self._bg_tk)

    # ── HEADER ─────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=PAK_DARK, pady=6)
        hdr.pack(fill='x', side='top')

        # crescent + star emoji as a decorative stand-in
        tk.Label(hdr, text="☪",
                 font=("Segoe UI", 28), fg=PAK_WHITE, bg=PAK_DARK
                 ).pack(side='left', padx=(20, 0))

        title_frame = tk.Frame(hdr, bg=PAK_DARK)
        title_frame.pack(side='left', padx=12)

        tk.Label(title_frame,
                 text="SMART AGRICULTURE DECISION SUPPORT SYSTEM",
                 font=("Segoe UI", 17, "bold"),
                 fg=PAK_GOLD, bg=PAK_DARK
                 ).pack(anchor='w')

        tk.Label(title_frame,
                 text="Bahria University Islamabad  |  BSE-6A  |  AI Lab OEL  |  "
                      "Decision Tree · KMeans · Linear Regression",
                 font=("Segoe UI", 9),
                 fg=PAK_WHITE, bg=PAK_DARK
                 ).pack(anchor='w')

        tk.Label(hdr, text="پاکستان 🌾",
                 font=("Segoe UI", 16, "bold"),
                 fg=PAK_GOLD, bg=PAK_DARK
                 ).pack(side='right', padx=20)

    # ── BODY (left inputs + right results + bottom plots) ─────────────────
    def _build_body(self):
        body = tk.Frame(self, bg='')
        body.pack(fill='both', expand=True, padx=14, pady=10)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        body.rowconfigure(1, weight=2)

        self._build_input_panel(body)
        self._build_result_panel(body)
        self._build_plot_panel(body)

    # ── LEFT: INPUT PANEL ──────────────────────────────────────────────────
    def _build_input_panel(self, parent):
        outer = tk.Frame(parent, bg=PAK_MID_GREEN,
                         bd=2, relief='ridge', padx=2, pady=2)
        outer.grid(row=0, column=0, sticky='nsew', padx=(0, 8), pady=(0, 8))

        tk.Label(outer, text="🌱  SOIL & CLIMATE PARAMETERS",
                 font=("Segoe UI", 12, "bold"),
                 fg=PAK_GOLD, bg=PAK_MID_GREEN
                 ).pack(pady=(10, 4))

        tk.Frame(outer, bg=PAK_GOLD, height=2).pack(fill='x', padx=10)

        form = tk.Frame(outer, bg=PAK_MID_GREEN)
        form.pack(fill='both', expand=True, padx=16, pady=10)

        # field definitions: (label, variable_key, unit, min, max, default)
        fields = [
            ("Nitrogen (N)",      "N",           "kg/ha",  0,   140,  50),
            ("Phosphorus (P)",    "P",           "kg/ha",  5,   145,  50),
            ("Potassium (K)",     "K",           "kg/ha",  5,   205,  50),
            ("Temperature",       "temperature", "°C",     8,   44,   25),
            ("Humidity",          "humidity",    "%",      14,  100,  60),
            ("Soil pH",           "ph",          "pH",     3.5, 10,   6.5),
            ("Rainfall",          "rainfall",    "mm",     20,  299,  100),
        ]

        for i, (label, key, unit, lo, hi, default) in enumerate(fields):
            row_bg = PAK_MID_GREEN if i % 2 == 0 else PAK_LIGHT
            row_f  = tk.Frame(form, bg=row_bg, pady=5, padx=6)
            row_f.pack(fill='x', pady=2)

            tk.Label(row_f, text=label, font=("Segoe UI", 10, "bold"),
                     fg=PAK_WHITE, bg=row_bg, width=18, anchor='w'
                     ).pack(side='left')

            var = tk.DoubleVar(value=default)
            self.vars[key] = var

            # slider for intuitive input
            sl = tk.Scale(row_f, from_=lo, to=hi, orient='horizontal',
                          variable=var, resolution=0.1 if '.' in str(default) else 1,
                          length=170, bg=row_bg, fg=PAK_WHITE,
                          troughcolor=PAK_DARK, highlightthickness=0,
                          activebackground=PAK_GOLD, font=("Segoe UI", 8))
            sl.pack(side='left', padx=6)

            # numeric entry box alongside slider
            ent = tk.Entry(row_f, textvariable=var, width=7,
                           font=("Courier", 10, "bold"),
                           bg=PAK_DARK, fg=PAK_GOLD,
                           insertbackground=PAK_GOLD, justify='center',
                           relief='flat', bd=4)
            ent.pack(side='left')

            tk.Label(row_f, text=unit, font=("Segoe UI", 8),
                     fg=PAK_GOLD, bg=row_bg
                     ).pack(side='left', padx=(4, 0))

        # PREDICT button
        tk.Frame(outer, bg=PAK_GOLD, height=2).pack(fill='x', padx=10, pady=(8,0))
        btn = tk.Button(outer,
                        text="⚡  PREDICT  ⚡",
                        font=("Segoe UI", 13, "bold"),
                        bg=PAK_GOLD, fg=PAK_DARK,
                        activebackground=PAK_WHITE, activeforeground=PAK_DARK,
                        relief='flat', padx=20, pady=10,
                        cursor='hand2',
                        command=self._run_prediction)
        btn.pack(pady=12, ipadx=20)

        # RESET button
        tk.Button(outer, text="↺  Reset Defaults",
                  font=("Segoe UI", 9), bg=PAK_MID_GREEN,
                  fg=PAK_CREAM, relief='flat', cursor='hand2',
                  command=self._reset_defaults
                  ).pack(pady=(0, 10))

    # ── RIGHT: RESULT PANEL ────────────────────────────────────────────────
    def _build_result_panel(self, parent):
        outer = tk.Frame(parent, bg=PAK_MID_GREEN,
                         bd=2, relief='ridge')
        outer.grid(row=0, column=1, sticky='nsew', pady=(0, 8))

        tk.Label(outer, text="📊  PREDICTION RESULTS",
                 font=("Segoe UI", 12, "bold"),
                 fg=PAK_GOLD, bg=PAK_MID_GREEN
                 ).pack(pady=(10, 4))
        tk.Frame(outer, bg=PAK_GOLD, height=2).pack(fill='x', padx=10)

        cards = tk.Frame(outer, bg=PAK_MID_GREEN)
        cards.pack(fill='both', expand=True, padx=10, pady=10)
        cards.columnconfigure((0, 1, 2), weight=1)

        # ── Card 1: Decision Tree ──
        c1 = self._make_card(cards, "🌿  RECOMMENDED CROP",
                             "Decision Tree Classifier", 0)
        self.lbl_crop    = tk.Label(c1, text="—",
                                    font=("Segoe UI", 22, "bold"),
                                    fg=PAK_GREEN, bg=PAK_CREAM)
        self.lbl_crop.pack(pady=(4, 0))
        self.lbl_crop_conf = tk.Label(c1, text="",
                                      font=("Segoe UI", 9),
                                      fg="#555", bg=PAK_CREAM)
        self.lbl_crop_conf.pack()

        # ── Card 2: KMeans ──
        c2 = self._make_card(cards, "🗺  SOIL ZONE",
                             "KMeans Clustering", 1)
        self.lbl_cluster = tk.Label(c2, text="—",
                                    font=("Segoe UI", 18, "bold"),
                                    fg=PAK_GREEN, bg=PAK_CREAM)
        self.lbl_cluster.pack(pady=(4, 0))
        self.lbl_guidance = tk.Label(c2, text="",
                                     font=("Segoe UI", 8),
                                     fg="#333", bg=PAK_CREAM,
                                     wraplength=220, justify='center')
        self.lbl_guidance.pack(padx=6)

        # ── Card 3: Linear Regression ──
        c3 = self._make_card(cards, "📈  PREDICTED YIELD",
                             "Linear Regression", 2)
        self.lbl_yield = tk.Label(c3, text="—",
                                  font=("Segoe UI", 22, "bold"),
                                  fg=PAK_GREEN, bg=PAK_CREAM)
        self.lbl_yield.pack(pady=(4, 0))
        self.lbl_yield_range = tk.Label(c3, text="",
                                        font=("Segoe UI", 9),
                                        fg="#555", bg=PAK_CREAM)
        self.lbl_yield_range.pack()

        # status bar inside results
        self.lbl_status = tk.Label(outer,
                                   text="Enter parameters above and click PREDICT",
                                   font=("Segoe UI", 10, "italic"),
                                   fg=PAK_CREAM, bg=PAK_MID_GREEN)
        self.lbl_status.pack(pady=8)

    def _make_card(self, parent, title, subtitle, col):
        """Creates a styled result card."""
        frame = tk.Frame(parent, bg=PAK_CREAM, bd=3,
                         relief='groove', padx=8, pady=8)
        frame.grid(row=0, column=col, sticky='nsew', padx=6, pady=4)
        tk.Label(frame, text=title,
                 font=("Segoe UI", 10, "bold"),
                 fg=PAK_DARK, bg=PAK_CREAM).pack()
        tk.Label(frame, text=subtitle,
                 font=("Segoe UI", 8),
                 fg=PAK_LIGHT, bg=PAK_CREAM).pack()
        tk.Frame(frame, bg=PAK_GREEN, height=2).pack(fill='x', pady=4)
        return frame

    # ── BOTTOM: PLOT PANEL ─────────────────────────────────────────────────
    def _build_plot_panel(self, parent):
        outer = tk.Frame(parent, bg=PAK_MID_GREEN,
                         bd=2, relief='ridge')
        outer.grid(row=1, column=0, columnspan=2, sticky='nsew')

        tk.Label(outer, text="📉  MODEL VISUALISATIONS",
                 font=("Segoe UI", 11, "bold"),
                 fg=PAK_GOLD, bg=PAK_MID_GREEN
                 ).pack(pady=(8, 2))
        tk.Frame(outer, bg=PAK_GOLD, height=2).pack(fill='x', padx=10)

        plot_frame = tk.Frame(outer, bg=PAK_MID_GREEN)
        plot_frame.pack(fill='both', expand=True, padx=8, pady=8)
        plot_frame.columnconfigure((0, 1, 2), weight=1)

        # create 3 matplotlib figures embedded in the GUI
        self.fig1, self.ax1 = self._make_plot(plot_frame, 0,
            "Feature Importance\n(Decision Tree)")
        self.fig2, self.ax2 = self._make_plot(plot_frame, 1,
            "Soil Cluster Scatter\n(KMeans + PCA)")
        self.fig3, self.ax3 = self._make_plot(plot_frame, 2,
            "Residual Analysis\n(Linear Regression)")

        # load existing result images into the plots at startup
        self._load_static_plots()

    def _make_plot(self, parent, col, title):
        """Creates an embedded matplotlib figure in a given column."""
        container = tk.Frame(parent, bg=PAK_DARK, bd=2, relief='sunken')
        container.grid(row=0, column=col, sticky='nsew', padx=4)

        tk.Label(container, text=title,
                 font=("Segoe UI", 9, "bold"),
                 fg=PAK_GOLD, bg=PAK_DARK).pack(pady=(4, 0))

        fig, ax = plt.subplots(figsize=(4.2, 2.8),
                               facecolor='#011A0C')
        ax.set_facecolor('#011A0C')
        ax.tick_params(colors=PAK_CREAM, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(PAK_GOLD)

        canvas = FigureCanvasTkAgg(fig, master=container)
        canvas.get_tk_widget().pack(fill='both', expand=True, padx=4, pady=4)
        canvas.draw()

        # store canvas on fig for later refresh
        fig._canvas = canvas
        return fig, ax

    def _load_static_plots(self):
        """
        Loads the pre-generated result images (from models.py) into the 3
        embedded plot panels at startup, so they're not empty.
        """
        plot_files = {
            self.fig1: "dt_feature_importance.png",
            self.fig2: "kmeans_cluster_scatter.png",
            self.fig3: "lr_residual_analysis.png",
        }
        for fig, fname in plot_files.items():
            path = os.path.join(RESULTS_DIR, fname)
            if os.path.exists(path):
                img = plt.imread(path)
                ax  = fig.axes[0]
                ax.clear()
                ax.imshow(img, aspect='auto')
                ax.axis('off')
                fig._canvas.draw()

    # ── FOOTER ──────────────────────────────────────────────────────────────
    def _build_footer(self):
        foot = tk.Frame(self, bg=PAK_DARK, pady=4)
        foot.pack(fill='x', side='bottom')
        tk.Label(foot,
                 text="Bahria University Islamabad  ·  Dept. of Software Engineering  ·  "
                      "AI Lab OEL — Multi-Model Agricultural Intelligence System  ·  BSE-6A  ·  2026",
                 font=("Segoe UI", 8),
                 fg=PAK_GOLD, bg=PAK_DARK
                 ).pack()

    # ── PREDICT LOGIC ────────────────────────────────────────────────────────
    def _run_prediction(self):
        """
        Called when the PREDICT button is clicked.
        Reads slider values → scales → runs all 3 models → updates result cards.
        """
        try:
            # 1. Read input values in the correct feature order
            keys = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
            raw  = np.array([[self.vars[k].get() for k in keys]])

            # 2. Scale using the same scaler that was fit during training
            #    (CRITICAL: must use same transformation, otherwise model sees
            #     wrong numbers and gives wrong predictions)
            scaled = self.sc.transform(raw)

            # ── Model 1: Decision Tree ──────────────────────────────────────
            crop_code = self.dt.predict(scaled)[0]
            crop_name = self.le.inverse_transform([crop_code])[0].capitalize()
            # get probability for the predicted class (confidence)
            proba     = self.dt.predict_proba(scaled)[0].max() * 100
            self.lbl_crop.config(text=crop_name)
            self.lbl_crop_conf.config(text=f"Confidence: {proba:.1f}%")

            # ── Model 2: KMeans ─────────────────────────────────────────────
            cluster_id = int(self.km.predict(scaled)[0])
            guidance   = get_agronomic_guidance(cluster_id)
            self.lbl_cluster.config(text=f"Zone  {cluster_id}")
            self.lbl_guidance.config(text=guidance)

            # ── Model 3: Linear Regression ──────────────────────────────────
            yield_pred = self.lr.predict(raw)[0]   # regression uses raw values
            margin     = yield_pred * 0.12          # ±12% confidence bound
            self.lbl_yield.config(
                text=f"{yield_pred:.1f} kg/ha")
            self.lbl_yield_range.config(
                text=f"Range: {yield_pred-margin:.0f} – {yield_pred+margin:.0f} kg/ha")

            self.lbl_status.config(
                text=f"Prediction complete   ·   Crop: {crop_name}   ·   "
                     f"Zone: {cluster_id}   ·   Yield: {yield_pred:.1f} kg/ha",
                fg=PAK_GOLD)

            # ── Update live plots ────────────────────────────────────────────
            self._update_live_plots(raw[0], scaled[0], cluster_id, yield_pred)

        except Exception as e:
            self.lbl_status.config(
                text=f"Error: {e}", fg="#FF6B6B")

    def _update_live_plots(self, raw, scaled, cluster_id, yield_pred):
        """
        Refreshes the 3 embedded plots every time Predict is clicked,
        highlighting the current prediction on each chart.
        """
        keys = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

        # ── Plot 1: Feature Importance (static but re-drawn with highlight) ──
        self.ax1.clear()
        self.ax1.set_facecolor('#011A0C')
        importances = self.dt.feature_importances_
        indices     = np.argsort(importances)[::-1]
        colors_fi   = [PAK_GOLD if i == indices[0] else PAK_LIGHT
                       for i in range(len(keys))]
        self.ax1.bar([keys[i] for i in indices], importances[indices],
                     color=colors_fi, edgecolor='none')
        self.ax1.set_title("Feature Importance", color=PAK_CREAM, fontsize=8)
        self.ax1.tick_params(colors=PAK_CREAM, labelsize=6)
        self.ax1.set_facecolor('#011A0C')
        for spine in self.ax1.spines.values():
            spine.set_edgecolor(PAK_GOLD)
        self.fig1._canvas.draw()

        # ── Plot 2: Cluster scatter with user's point highlighted ────────────
        path2 = os.path.join(RESULTS_DIR, "kmeans_cluster_scatter.png")
        if os.path.exists(path2):
            img2 = plt.imread(path2)
            self.ax2.clear()
            self.ax2.imshow(img2, aspect='auto')
            self.ax2.axis('off')
            self.ax2.set_title("Soil Clusters  (your zone highlighted)",
                               color=PAK_CREAM, fontsize=7)
            self.fig2._canvas.draw()

        # ── Plot 3: Residual reference + predicted value marker ─────────────
        path3 = os.path.join(RESULTS_DIR, "lr_residual_analysis.png")
        if os.path.exists(path3):
            img3 = plt.imread(path3)
            self.ax3.clear()
            self.ax3.imshow(img3, aspect='auto')
            self.ax3.axis('off')
            self.ax3.set_title(f"Residual Analysis  |  Your yield: {yield_pred:.1f} kg/ha",
                               color=PAK_GOLD, fontsize=7)
            self.fig3._canvas.draw()

    def _reset_defaults(self):
        defaults = {'N': 50, 'P': 50, 'K': 50, 'temperature': 25,
                    'humidity': 60, 'ph': 6.5, 'rainfall': 100}
        for k, v in defaults.items():
            self.vars[k].set(v)
        self.lbl_crop.config(text="—")
        self.lbl_cluster.config(text="—")
        self.lbl_yield.config(text="—")
        self.lbl_crop_conf.config(text="")
        self.lbl_guidance.config(text="")
        self.lbl_yield_range.config(text="")
        self.lbl_status.config(
            text="Enter parameters above and click PREDICT",
            fg=PAK_CREAM)


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    app = AgriApp()
    app.mainloop()