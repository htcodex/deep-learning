"""
Génère report/RAPPORT.pdf à partir de report/RAPPORT.md.

Chaîne de production (sans dépendance LaTeX) :
    1. on ajoute au rapport une annexe « figures » embarquant les PNG de outputs/ ;
    2. pandoc convertit le Markdown (GFM + math $...$) en HTML autonome
       (math -> MathML, images et CSS embarqués en base64) ;
    3. un navigateur Chromium (Edge ou Chrome) en mode « headless » imprime
       cet HTML en PDF (rendu natif des tableaux, du MathML et des figures).

Usage :  python report/build_pdf.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_MD = os.path.join(ROOT, "report", "RAPPORT.md")
CSS = os.path.join(ROOT, "report", "_pdf_style.css")
OUT_PDF = os.path.join(ROOT, "report", "RAPPORT.pdf")

# Figures à embarquer dans l'annexe (chemin relatif à la racine -> légende).
FIGURES = [
    ("Partie I", [
        ("outputs/part1/init_val_accuracy.png",
         "Exactitude de validation selon la stratégie d'initialisation."),
        ("outputs/part1/init_train_loss.png",
         "Perte d'apprentissage selon l'initialisation."),
        ("outputs/part1/confusion_matrix.png",
         "Matrice de confusion du MLP sur le jeu de test."),
    ]),
    ("Partie II", [
        ("outputs/part2/samples.png", "Échantillon d'images Fashion-MNIST."),
        ("outputs/part2/mlp_vs_cnn.png",
         "Exactitude de validation : MLP vs CNN."),
        ("outputs/part2/architecture_study.png",
         "Influence des choix architecturaux (padding, stride, pooling, filtres, 1x1)."),
        ("outputs/part2/feature_maps.png",
         "Cartes de caractéristiques de la première convolution."),
        ("outputs/part2/filters.png",
         "Filtres appris par la première convolution."),
        ("outputs/part2/confusion_cnn.png",
         "Matrice de confusion du CNN sur le jeu de test."),
    ]),
    ("Partie III", [
        ("outputs/part3/lm_perplexity.png",
         "Perplexité de validation : RNN vs LSTM vs GRU."),
        ("outputs/part3/clipping_perplexity.png",
         "Effet du gradient clipping sur la perplexité."),
        ("outputs/part3/clipping_grad_norm.png",
         "Norme du gradient (avant clipping) par itération."),
        ("outputs/part3/seq2seq_loss.png",
         "Seq2Seq : pertes d'entraînement et de validation."),
    ]),
]


def build_annex() -> str:
    lines = ['<div style="page-break-before: always;"></div>',
             "", "## 9. Annexe — figures expérimentales", ""]
    fig_no = 1
    for part, figs in FIGURES:
        lines.append(f"### {part}")
        lines.append("")
        for path, caption in figs:
            if not os.path.exists(os.path.join(ROOT, path)):
                continue
            lines.append(f"![]({path})")
            lines.append("")
            lines.append(f"*Figure {fig_no} — {caption}*")
            lines.append("")
            fig_no += 1
    return "\n".join(lines)


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    for name in ("msedge", "chrome", "google-chrome"):
        p = shutil.which(name)
        if p:
            return p
    return None


def main():
    # 1. rapport + annexe -> markdown combiné (à la racine pour résoudre outputs/)
    with open(REPORT_MD, encoding="utf-8") as f:
        md = f.read()
    combined = md + "\n\n" + build_annex() + "\n"
    combined_md = os.path.join(ROOT, "_rapport_combined.md")
    with open(combined_md, "w", encoding="utf-8") as f:
        f.write(combined)

    # 2. pandoc -> HTML autonome (MathML + ressources embarquées)
    html_path = os.path.join(ROOT, "_rapport.html")
    pandoc_cmd = [
        "pandoc", "_rapport_combined.md",
        "-f", "gfm+tex_math_dollars",
        "-t", "html5",
        "--standalone", "--embed-resources", "--mathml",
        "-c", "report/_pdf_style.css",
        "--metadata", "lang=fr",
        "-o", "_rapport.html",
    ]
    print("[pandoc] génération du HTML autonome…")
    subprocess.run(pandoc_cmd, cwd=ROOT, check=True)

    # 3. navigateur headless -> PDF
    browser = find_browser()
    if not browser:
        print("[erreur] aucun navigateur Chromium (Edge/Chrome) trouvé.")
        print("         Le HTML autonome reste disponible :", html_path)
        sys.exit(1)

    tmp_dir = os.path.join(tempfile.gettempdir(), "rapport_build_" + uuid.uuid4().hex[:8])
    os.makedirs(tmp_dir, exist_ok=True)
    # HTML autonome -> copie dans un dossier sans espaces (URLs file:// plus sûres)
    tmp_html = os.path.join(tmp_dir, "rapport.html")
    shutil.copy(html_path, tmp_html)
    tmp_pdf = os.path.join(tmp_dir, "rapport.pdf")
    user_dir = os.path.join(tmp_dir, "profile")

    file_url = "file:///" + tmp_html.replace("\\", "/")
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={user_dir}",       # profil isolé : évite d'attacher
        "--no-pdf-header-footer",            # pas d'en-tête/pied de page
        "--print-to-pdf-no-header",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=15000",
        f"--print-to-pdf={tmp_pdf}",
        file_url,
    ]
    print(f"[navigateur] impression PDF via {os.path.basename(browser)}…")
    subprocess.run(cmd, check=True)

    if not os.path.exists(tmp_pdf):
        print("[erreur] le navigateur n'a pas produit de PDF.")
        sys.exit(1)
    shutil.copy(tmp_pdf, OUT_PDF)
    size_kb = os.path.getsize(OUT_PDF) / 1024
    print(f"[ok] PDF généré -> {OUT_PDF} ({size_kb:.0f} Ko)")

    # nettoyage
    for p in (combined_md, html_path):
        try:
            os.remove(p)
        except OSError:
            pass
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
