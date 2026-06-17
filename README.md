# Projet de fin de module — Deep Learning (EMSI 2025–2026)

**Conception, implémentation, comparaison et analyse critique de modèles de deep
learning pour données tabulaires, images et séquences.**

Ce dépôt contient le code source complet, les scripts exécutables, les sorties
expérimentales (courbes, tableaux, métriques) et le rapport scientifique
(`report/RAPPORT.md`) répondant aux trois parties du sujet :

| Partie | Thème | Données | Modèles |
|-------:|-------|---------|---------|
| I  | Données tabulaires | Breast Cancer Wisconsin (scikit-learn) | MLP (`nn.Sequential` + classe) |
| II | Images | Fashion-MNIST (torchvision) | MLP baseline vs CNN type LeNet |
| III| Séquences / traduction | Corpus parallèle EN→FR + texte (caractères) | RNN / LSTM / GRU + Seq2Seq |

## 1. Installation

```bash
# 1) PyTorch (version CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 2) le reste des dépendances
pip install -r requirements.txt
```

Python 3.10+ recommandé. Aucun GPU n'est requis (tout tourne sur CPU) ; le code
utilise automatiquement un GPU s'il est disponible (`try_gpu`).

## 2. Exécution

```bash
# Tout le projet (réglages complets)
python run_all.py

# Version rapide (démonstration, moins d'époques)
python run_all.py --quick

# Ou partie par partie :
python src/part1_mlp/run_part1.py --epochs 80
python src/part2_cnn/run_part2.py --epochs 8 --subset 10000
python src/part3_seq/run_part3.py --lm-epochs 25 --s2s-epochs 150
```

Les figures, fichiers JSON de métriques et modèles sauvegardés sont écrits dans
`outputs/part1`, `outputs/part2`, `outputs/part3`.

### Générer le rapport PDF

Le rapport est fourni en **`report/RAPPORT.pdf`** (et en source `report/RAPPORT.md`).
Pour le régénérer après une nouvelle exécution :

```bash
python report/build_pdf.py        # nécessite pandoc + un navigateur Chromium (Edge/Chrome)
```

Le script assemble le rapport + une annexe embarquant toutes les figures de
`outputs/`, convertit en HTML autonome via pandoc (math → MathML), puis imprime en
PDF via un navigateur en mode *headless*. Aucune distribution LaTeX n'est requise.

## 3. Structure du projet

```
projet_deep_learning/
├── run_all.py                 # orchestrateur des 3 parties
├── requirements.txt
├── data/
│   ├── fra_eng_small.txt      # corpus parallèle anglais→français (fourni)
│   └── torchvision/           # Fashion-MNIST (téléchargé au 1er lancement)
├── src/
│   ├── common/                # utilitaires partagés (device, métriques, tracés)
│   ├── part1_mlp/             # Partie I — MLP / données tabulaires
│   ├── part2_cnn/             # Partie II — CNN / images
│   └── part3_seq/             # Partie III — RNN / LSTM / GRU / Seq2Seq
├── outputs/                   # figures, métriques, modèles (générés)
└── report/RAPPORT.md          # rapport scientifique structuré
```

## 4. Détail des modules

### Partie I — `src/part1_mlp/`
- `data.py` : chargement, nettoyage, split stratifié 60/20/20, standardisation.
- `models.py` : MLP `nn.Sequential` **et** classe `MLPModule` ; initialisations
  gaussienne / constante / Xavier ; inspection `named_parameters`/`state_dict`.
- `train.py` : boucle forward → perte → backward → step.
- `run_part1.py` : enchaîne toutes les consignes (inits, sauvegarde/rechargement,
  cohérence device, métriques + matrice de confusion).

### Partie II — `src/part2_cnn/`
- `manual_ops.py` : corrélation croisée 2D, max/avg-pooling **codés à la main**,
  calculs de tailles de sortie, et **vérification numérique vs PyTorch**.
- `models.py` : `MLPImage` (baseline) et `LeNet` paramétrable (padding, stride,
  pooling, nombre de filtres, convolution 1×1).
- `visualize.py` : échantillons, cartes de caractéristiques, filtres appris.
- `run_part2.py` : MLP vs CNN, étude architecturale, visualisations.

### Partie III — `src/part3_seq/`
- `vocab.py` : vocabulaire + tokens spéciaux `<pad> <bos> <eos> <unk>`.
- `data.py` : corpus parallèle (Seq2Seq, niveau mot) et texte (LM, niveau caractère).
- `lm_models.py` : `RNNLanguageModel` commutable RNN/LSTM/GRU.
- `seq2seq.py` : encodeur, décodeur conditionnel, perte masquée.
- `decoding.py` : décodage glouton et **beam search** (pénalisation de longueur).
- `metrics.py` : perplexité et **BLEU** (implémentation autonome).
- `train_lm.py` / `train_seq2seq.py` : entraînement, gradient clipping, teacher forcing.
- `run_part3.py` : comparaison RNN/LSTM/GRU, effet du clipping, Seq2Seq, BLEU.

## 5. Reproductibilité

Toutes les expériences fixent les graines aléatoires (`common.utils.set_seed`).
Les jeux Breast Cancer et le corpus parallèle sont fournis/embarqués : les
parties I et III sont entièrement reproductibles **hors ligne**. La partie II
télécharge Fashion-MNIST au premier lancement ; en l'absence de réseau, un jeu
synthétique structuré prend automatiquement le relais.
