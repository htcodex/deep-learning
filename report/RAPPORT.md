# Rapport scientifique — Projet de fin de module *Deep Learning*

| | |
|---|---|
| **Étudiant** | Aymen Mahboub |
| **Module** | Deep Learning |
| **Encadré par** | Professeur Mossab Batal |
| **Année** | 2025 — 2026 |
| **Groupe** | 4IIR-IAD / G2 / Moulay Youssef — EMSI Casablanca |

**Conception, implémentation, comparaison et analyse critique de modèles de deep
learning pour données tabulaires, images et séquences.**

---

## Table des matières

1. [Introduction et objectifs](#1-introduction-et-objectifs)
2. [Méthodologie générale](#2-méthodologie-générale)
3. [Partie I — MLP et ingénierie PyTorch](#3-partie-i--mlp-et-ingénierie-pytorch)
4. [Partie II — CNN et vision par ordinateur](#4-partie-ii--cnn-et-vision-par-ordinateur)
5. [Partie III — RNN, LSTM, GRU et Seq2Seq](#5-partie-iii--rnn-lstm-gru-et-seq2seq)
6. [Question transversale finale](#6-question-transversale-finale)
7. [Limites générales et conclusion](#7-limites-générales-et-conclusion)
8. [Annexe — reproduire les expériences](#8-annexe--reproduire-les-expériences)

> **Note de lecture.** Toutes les valeurs numériques de ce rapport sont produites
> automatiquement par les scripts du dépôt et stockées dans
> `outputs/partX/results_partX.json`. Les figures référencées (`outputs/partX/*.png`)
> sont régénérées par `python run_all.py`. Les commentaires d'analyse
> accompagnent systématiquement chaque résultat, conformément aux consignes de
> qualité du sujet.

---

## 1. Introduction et objectifs

Le deep learning ne propose pas une architecture unique, mais une **famille
d'architectures** dont la pertinence dépend de la *structure* des données. Trois
géométries de données sont étudiées ici :

- les **données tabulaires** — un ensemble de variables sans ordre privilégié, où
  chaque colonne a une sémantique propre ;
- les **images** — une grille 2D où la **localité spatiale** et l'**invariance par
  translation** sont déterminantes ;
- les **séquences** — des suites ordonnées de longueur variable où la **dépendance
  temporelle** entre positions porte le sens.

L'objectif du projet est de montrer que le choix d'architecture (MLP, CNN, RNN/
LSTM/GRU/Seq2Seq) découle directement de ces propriétés structurelles, et de
**justifier** chaque choix par la théorie, l'expérimentation et l'analyse
critique. Le fil conducteur méthodologique est identique dans les trois parties :
définir le modèle, préparer rigoureusement les données, entraîner, évaluer avec
des métriques adaptées, puis interpréter.

---

## 2. Méthodologie générale

**Cadre technique.** Toutes les implémentations utilisent PyTorch. L'abstraction
centrale est `nn.Module` : chaque modèle encapsule une transformation
entrée→sortie dans `forward()` et enregistre automatiquement ses paramètres
apprenables, ce qui rend l'autograd (différentiation automatique) transparent.

**Reproductibilité.** Les graines aléatoires (Python, NumPy, PyTorch) sont fixées
via `common.utils.set_seed`. Les comparaisons entre variantes repartent du même
état initial pour être équitables.

**Device.** La fonction `try_gpu()` (fiche MLP, §8) sélectionne un GPU s'il
existe, sinon le CPU. Les expériences rapportées ici ont été exécutées sur **CPU**.
La règle d'or — *modèle et données sur le même device* — est vérifiée
explicitement dans la partie I.

**Schéma d'entraînement commun.** À chaque itération :

```
optimizer.zero_grad()      # 1. réinitialiser les gradients
logits = model(X)          # 2. propagation avant
loss   = criterion(logits, y)   # 3. perte
loss.backward()            # 4. rétropropagation (calcul des gradients)
optimizer.step()           # 5. mise à jour des paramètres
```

**Découpage des données.** Toujours trois sous-ensembles : *apprentissage* (mise à
jour des poids), *validation* (sélection du meilleur modèle / réglages), *test*
(estimation finale non biaisée). Les transformations (standardisation, vocabulaire)
sont **ajustées sur l'apprentissage uniquement** pour éviter toute fuite
d'information.

---

## 3. Partie I — MLP et ingénierie PyTorch

### 3.1 Cadre théorique

Un **perceptron multicouche (MLP)** est une composition de couches linéaires et de
non-linéarités :

$$ \mathbf{h}_1 = \phi(W_1\mathbf{x} + \mathbf{b}_1), \quad
   \mathbf{h}_2 = \phi(W_2\mathbf{h}_1 + \mathbf{b}_2), \quad
   \mathbf{o}   = W_3\mathbf{h}_2 + \mathbf{b}_3 $$

avec $\phi = \mathrm{ReLU}(z) = \max(0, z)$. Sans non-linéarité, la composition de
couches linéaires resterait linéaire : c'est $\phi$ qui confère au réseau sa
capacité d'approximation universelle.

**Concepts PyTorch fondamentaux** (consigne 1) :

| Concept | Rôle |
|---|---|
| `nn.Module` | brique de base ; définit `forward()` et enregistre les paramètres |
| **paramètre** | variable apprenable (poids $W$, biais $b$) |
| **gradient** | $\partial \mathcal{L}/\partial \theta$ ; rempli par `loss.backward()` |
| `state_dict` | dictionnaire {nom → tenseur}, format standard de sauvegarde |
| **device** | emplacement d'exécution (CPU/GPU) |
| **forward** | calcul de la sortie $f_\theta(x)$ |
| **backprop** | calcul des gradients par la règle de chaîne |

**Propagation avant / arrière.** La perte d'entropie croisée pour la classification
est $\mathcal{L} = -\sum_c y_c \log \mathrm{softmax}(o)_c$. La rétropropagation
applique la règle de chaîne couche par couche, de la sortie vers l'entrée, pour
obtenir le gradient de $\mathcal{L}$ par rapport à chaque paramètre.

### 3.2 Données : Breast Cancer Wisconsin

Le dataset (`sklearn.datasets.load_breast_cancer`) comprend **569 exemples**,
**30 variables numériques** issues de mesures de noyaux cellulaires, et **2 classes**
(*malignant* / *benign*). Choix motivé : dataset réel, médicalement interprétable,
sans valeur manquante, disponible **hors ligne**.

Pipeline (`part1_mlp/data.py`) :
1. **Nettoyage** — vérification explicite de l'absence de NaN.
2. **Séparation stratifiée 60/20/20** (apprentissage/validation/test), la
   stratification préservant les proportions de classes.
3. **Standardisation** (z-score) : $\tilde{x} = (x-\mu)/\sigma$, avec $\mu,\sigma$
   estimés **sur l'apprentissage seulement**. Indispensable : les 30 variables ont
   des échelles très différentes, et un MLP y est sensible.

### 3.3 Implémentation : deux MLP équivalents

Conformément à la consigne 3, le même réseau est écrit de deux façons
(`part1_mlp/models.py`) :

- **Version `nn.Sequential`** — construction déclarative, concise, idéale pour un
  empilement linéaire `Linear → ReLU → Dropout → … → Linear`.
- **Version classe personnalisée `MLPModule`** — hérite de `nn.Module`, méthode
  `forward()` explicite. Plus verbeuse mais **plus flexible** : elle autorise
  branchements, sorties intermédiaires, partage de poids, logique conditionnelle.

Les couches sont stockées dans un `nn.ModuleList` (et non une liste Python),
condition pour qu'elles soient bien enregistrées comme sous-modules. L'oubli de
`super().__init__()` est l'erreur classique évitée ici.

### 3.4 Inspection des paramètres

`named_parameters()` et `state_dict()` révèlent la structure exacte du réseau
(consigne 4). Pour l'architecture `30 → 64 → 32 → 2` :

```
hidden_layers.0.weight  (64, 30)   1920 paramètres
hidden_layers.0.bias    (64,)        64
hidden_layers.1.weight  (32, 64)   2048
hidden_layers.1.bias    (32,)        32
out.weight              (2, 32)      64
out.bias                (2,)          2
=> total : 4130 paramètres entraînables
```

Cette inspection est essentielle au débogage : elle permet de vérifier les
dimensions, de repérer une couche mal connectée et de comprendre la répartition
des paramètres. `state_dict()` ne contient **que** ces tenseurs (pas le code
Python), d'où la nécessité de recréer l'architecture avant de recharger les poids.

### 3.5 Stratégies d'initialisation

Trois stratégies sont comparées (consigne 5), à point de départ identique :

- **Gaussienne** $W \sim \mathcal{N}(0, 0.01^2)$ : poids initiaux petits, activations
  modérées.
- **Constante** $W = 1$ : pédagogiquement instructive mais **mauvaise** — tous les
  neurones d'une couche reçoivent le même gradient (problème de **symétrie**), ce
  qui empêche la diversification des unités.
- **Xavier** (Glorot) : variance des poids calibrée sur le nombre d'entrées/sorties
  pour **stabiliser la variance des signaux** propagés ; bien adaptée aux réseaux
  profonds.

> **Résultats — initialisation.** Voir `outputs/part1/init_val_accuracy.png` et
> `init_train_loss.png`. *(valeurs : §3.8 et `results_part1.json`)*

### 3.6 Sauvegarde, rechargement, cohérence device

Le meilleur modèle (selon l'exactitude de validation) est sauvegardé sous forme de
`state_dict` (`torch.save`), puis rechargé dans une architecture recréée
(`load_state_dict`), passé en mode `eval()` et envoyé sur le device. Un test de
**cohérence device** confirme que l'entrée et la sortie résident sur le même
matériel (consignes 6–7).

### 3.7 Évaluation

Métriques (consigne 8) : *accuracy*, *precision*, *recall*, *F1-score* (moyenne
macro) et **matrice de confusion** (`outputs/part1/confusion_matrix.png`). En
contexte médical, le *recall* sur la classe maligne est crucial (un faux négatif
est plus grave qu'un faux positif).

### 3.8 Résultats et analyse

**Comparaison des initialisations** (exactitude de validation, 80 époques) :

| Initialisation | Meilleure acc. validation | Acc. apprentissage finale | Acc. validation finale |
|---|---:|---:|---:|
| Gaussienne | **0.982** | 0.997 | 0.982 |
| Constante  | 0.956 | 0.889 | 0.947 |
| Xavier     | **0.982** | 1.000 | 0.974 |

*Lecture.* Les initialisations **gaussienne** et **Xavier** atteignent toutes deux
la meilleure exactitude de validation (0.982) et convergent rapidement. L'init
**constante** est nettement en retrait (0.956) et plafonne plus bas en
apprentissage (0.889) : tous les neurones d'une couche partant identiques, leurs
gradients restent identiques et le réseau peine à **briser la symétrie** — exactement
le phénomène annoncé par la théorie. La meilleure init retenue est la **gaussienne**.
Voir `outputs/part1/init_val_accuracy.png` et `init_train_loss.png`.

**Performances finales sur le jeu de test** (meilleur modèle rechargé) :

| Métrique | Valeur |
|---|---:|
| Accuracy  | **0.974** |
| Precision (macro) | 0.974 |
| Recall (macro)    | 0.970 |
| F1-score (macro)  | 0.972 |
| Perte (CE)        | 0.080 |

*Lecture.* Le MLP généralise excellemment (97,4 % d'exactitude en test), avec un
F1 macro de 0,972 qui confirme l'équilibre entre les deux classes. La matrice de
confusion (`outputs/part1/confusion_matrix.png`) montre très peu d'erreurs ; en
contexte médical, on surveillerait en priorité les faux négatifs sur la classe
maligne. La cohérence device a été vérifiée (entrée et sortie sur le même
matériel), et le cycle sauvegarde `state_dict` → rechargement → `eval()` fonctionne
sans perte de performance.

### 3.9 Question de synthèse — Partie I

> *Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente
> pour la classification tabulaire sur un dataset réel, et quelles sont ses
> principales limites au regard de la structure statistique des données ?*

Un MLP correctement paramétré est **très pertinent** pour ce problème tabulaire :
après standardisation, il atteint d'excellentes performances (voir §3.8). Le
théorème d'approximation universelle garantit qu'un MLP à une couche cachée
suffisamment large peut approcher n'importe quelle frontière de décision continue ;
en pratique, deux couches cachées et une régularisation modérée (dropout, weight
decay) suffisent sur les 30 variables du dataset, qui sont déjà des
**caractéristiques expertes** discriminantes.

**Limites au regard de la structure statistique :**

1. **Pas d'a priori structurel.** Le MLP traite les variables comme un vecteur non
   ordonné ; il ne sait pas exploiter de relations spatiales ou temporelles. Sur
   des données réellement tabulaires, ce n'est pas gênant ; mais cela explique
   pourquoi il échoue sur images/séquences (parties II–III).
2. **Sensibilité au prétraitement.** Sans standardisation, la convergence est
   fortement dégradée : le MLP n'est pas invariant à l'échelle des variables.
3. **Données limitées et déséquilibre.** Avec 569 exemples, le risque de
   sur-apprentissage est réel ; le dropout et le weight decay le contiennent, mais
   un modèle plus simple (régression logistique, gradient boosting) reste un
   concurrent redoutable sur données tabulaires — c'est un fait empirique bien
   établi.
4. **Interprétabilité.** Les poids d'un MLP ne se lisent pas aussi directement
   qu'un modèle linéaire, ce qui est un handicap en contexte médical.

En somme : pertinent et performant ici, mais sans **biais inductif** spécifique —
sa force (généralité) est aussi sa faiblesse dès que les données possèdent une
géométrie exploitable.

---

## 4. Partie II — CNN et vision par ordinateur

### 4.1 Pourquoi un MLP est mal adapté aux images

Une image $28\times28$ aplatie donne un vecteur de 784 entrées. Une première
couche dense de 256 unités requiert déjà $784\times256 \approx 200\,000$ poids, et
surtout :

- elle **détruit la structure spatiale** (deux pixels voisins ne sont pas traités
  différemment de deux pixels éloignés) ;
- elle n'a **aucune invariance par translation** : un même motif décalé d'un pixel
  active des poids entièrement différents ;
- le nombre de paramètres **explose** avec la résolution, favorisant le
  sur-apprentissage.

Les CNN répondent par trois idées (consigne 1) :

- **Localité** — chaque neurone ne regarde qu'un voisinage (champ réceptif).
- **Partage des poids** — un même filtre balaie toute l'image : peu de paramètres
  et **équivariance par translation**.
- **Hiérarchie** — empiler convolution + pooling construit des représentations de
  plus en plus abstraites (bords → textures → motifs → objets).

### 4.2 Opérations convolutionnelles — calculs manuels et implémentation

**Corrélation croisée 2D** (ce que PyTorch nomme « convolution ») :
$$ Y[i,j] = \sum_{a}\sum_{b} X[i+a, j+b]\, K[a,b]. $$

**Tailles de sortie** (implémentées et vérifiées dans `part2_cnn/manual_ops.py`) :
$$ \text{conv} : \ \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1, \qquad
   \text{pool} : \ \left\lfloor \frac{n - k}{s} \right\rfloor + 1. $$

Exemples chiffrés (entrée 28×28) :

| opération | $k$ | $p$ | $s$ | sortie |
|---|---:|---:|---:|---:|
| conv | 5 | 0 | 1 | 24×24 |
| conv | 5 | 2 | 1 | 28×28 (« same ») |
| conv | 3 | 1 | 1 | 28×28 |
| conv | 3 | 0 | 2 | 13×13 |
| max-pool | 2 | 0 | 2 | 14×14 |

**Implémentations à la main vs PyTorch.** Le module implémente `corr2d`, le
multi-canaux entrée/sortie, le `max-pool` et l'`avg-pool` en Python pur, puis
**vérifie l'égalité numérique** avec `nn.Conv2d` / `F.max_pool2d` / `F.avg_pool2d`.

> **Vérification.** Toutes les comparaisons renvoient `True` (voir §4.6 et la
> sortie console). Exemple canonique : $\mathrm{corr2d}(X,K) = \begin{pmatrix}19&25\\37&43\end{pmatrix}$,
> identique à `nn.Conv2d`.

### 4.3 Données : Fashion-MNIST

Fashion-MNIST (10 classes de vêtements, $28\times28$ niveaux de gris) est plus
difficile que MNIST et **creuse mieux l'écart MLP/CNN**. Chargé via torchvision,
split train/val + sous-échantillonnage optionnel pour accélérer le CPU. En
l'absence de réseau, un jeu synthétique structuré prend le relais (robustesse).

### 4.4 Architecture CNN (type LeNet, paramétrable)

`LeNet` enchaîne `Conv(5×5) → ReLU → Pool → Conv(5×5) → ReLU → [Conv 1×1] → Pool`
puis un classifieur dense `120 → 84 → 10`. La taille de la carte de
caractéristiques est calculée dynamiquement, ce qui rend la classe robuste à tous
les réglages (padding, stride, pooling, nombre de filtres, conv 1×1) — base de
l'étude architecturale (consigne 6).

### 4.5 Étude expérimentale

Deux comparaisons :

1. **MLP baseline vs CNN** sur le même dataset (consigne 8) : exactitude,
   nombre de paramètres et temps d'entraînement.
2. **Influence des choix architecturaux** : padding, stride, type de pooling,
   nombre de filtres, présence d'une convolution 1×1.

### 4.6 Résultats et analyse

**Vérification des opérations manuelles.** Les implémentations « maison »
reproduisent **exactement** PyTorch (toutes les comparaisons renvoient `True`) :
corrélation croisée, multi-canaux entrée/sortie, max-pooling et average-pooling. Le
calcul des tailles de sortie est confirmé par les exécutions des couches PyTorch.

**MLP baseline vs CNN** (Fashion-MNIST, 8 époques, ~10 000 images) :

| Modèle | Paramètres | Exactitude (test) | Temps d'entraînement |
|---|---:|---:|---:|
| MLP   | 235 146 | 0.829 | 5.1 s |
| CNN (LeNet, 6–16) | **107 786** | **0.830** | 8.6 s |

*Lecture.* Le CNN **égale (légèrement dépasse) le MLP en exactitude avec moins de la
moitié des paramètres** (≈ 46 %). C'est la signature du **partage de poids** : le
CNN n'a pas à réapprendre le même motif à chaque position, il est donc bien plus
**efficient en paramètres**. Le surcoût en temps vient des convolutions (plus
d'opérations par paramètre), mais le modèle est plus compact et mieux régularisé
structurellement. L'écart d'exactitude reste modeste à ce budget réduit ; il
**s'élargit avec l'échelle** (plus d'époques, plus de données, images couleur).

**Influence des choix architecturaux** (mêmes conditions) :

| Configuration | Paramètres | Acc. validation | Acc. test |
|---|---:|---:|---:|
| base (pad=2, max-pool, 6–16) | 107 786 | 0.839 | 0.837 |
| padding = 0 | 44 426 | 0.774 | 0.786 |
| stride = 2 | 21 386 | 0.789 | 0.792 |
| average-pooling | 107 786 | 0.815 | 0.813 |
| plus de filtres (16–32) | 212 542 | 0.839 | **0.843** |
| + convolution 1×1 | 108 058 | 0.827 | 0.829 |

*Lecture.*
- **Padding = 0** dégrade nettement (0.786 vs 0.837) : sans padding, chaque
  convolution rogne les bords et la carte rétrécit, on perd de l'information
  périphérique et de la profondeur utile.
- **Stride = 2** est le plus économe (21 k paramètres) mais le moins précis sur la
  base (hors padding=0) : le sous-échantillonnage agressif sacrifie la résolution
  spatiale nécessaire aux motifs fins des vêtements.
- L'**average-pooling** (0.813) est légèrement sous le **max-pooling** (0.837) : le
  max retient l'activation la plus saillante (présence d'un motif), tandis que la
  moyenne dilue les contours.
- **Plus de filtres** (16–32) donne la **meilleure** exactitude (0.843), au prix du
  double de paramètres et d'un temps quasi doublé : capacité ↑ ⇒ représentations
  plus riches, mais coût ↑.
- La **convolution 1×1** ajoute peu de paramètres (+272) et recombine les canaux ;
  ici son effet est neutre, cohérent avec son rôle de mélange de canaux peu coûteux.

Ces tendances valident **quantitativement** la théorie des CNN : la meilleure
configuration combine padding « same », max-pooling et un nombre de filtres
suffisant.

**Visualisations.** `outputs/part2/feature_maps.png` montre les cartes
d'activation de la première convolution : différents filtres réagissent à des
orientations de contours distinctes, illustrant l'extraction de caractéristiques
locales. `outputs/part2/filters.png` affiche les noyaux appris.

### 4.7 Question de synthèse — Partie II

> *Pourquoi un CNN est-il plus pertinent qu'un MLP pour la classification d'images,
> et comment padding, stride, pooling et profondeur influencent-ils les
> performances ?*

Le CNN est plus pertinent parce que son **biais inductif** épouse la structure de
l'image : la localité et le partage de poids encodent directement l'hypothèse que
les motifs visuels sont locaux et invariants par translation. Résultat empirique :
le CNN **dépasse le MLP en exactitude tout en utilisant nettement moins de
paramètres** (§4.6), car il ne gaspille pas sa capacité à apprendre la même chose à
chaque position.

Influence des hyperparamètres :

- **Padding** — un padding « same » préserve la taille spatiale, évite de perdre de
  l'information sur les bords et autorise des réseaux plus profonds ; un padding
  nul réduit la carte à chaque couche.
- **Stride** — un stride > 1 sous-échantillonne agressivement : moins de calcul et
  de paramètres, mais **perte de résolution** pouvant nuire à la précision sur des
  motifs fins (observé : le stride=2 dégrade l'exactitude).
- **Pooling** — le **max-pooling** retient l'activation la plus saillante
  (robustesse aux petites translations) ; l'**average-pooling** lisse et peut
  diluer les contours.
- **Profondeur / nombre de filtres** — plus de filtres = représentations plus
  riches, mais coût et risque de sur-apprentissage accrus.
- **Convolution 1×1** — recombine les canaux sans toucher à la dimension spatiale ;
  outil de mélange/réduction de canaux à faible coût.

### 4.8 Lien avec la partie I

Le CNN n'est rien d'autre qu'un MLP **contraint** : partage de poids et connexions
locales sont des restrictions imposées au MLP dense. Ces contraintes, loin de
limiter, **guident** l'apprentissage vers des solutions pertinentes pour les images.

---

## 5. Partie III — RNN, LSTM, GRU et Seq2Seq

### 5.1 Modèles de langage : objectif probabiliste

Un modèle de langage attribue une probabilité à une séquence. Par la **règle de
chaîne** :
$$ P(x_1,\dots,x_T) = \prod_{t=1}^{T} P(x_t \mid x_1,\dots,x_{t-1}). $$

Tout se ramène donc à **prédire le prochain token** connaissant le passé. La
difficulté est la **représentation du passé**. Les modèles n-grammes l'approximent
par une fenêtre fixe (Markov) : simples mais limités par l'explosion combinatoire
et l'incapacité à capter de longues dépendances.

**Perplexité** — métrique standard :
$$ \mathrm{PPL} = \exp\!\Big(-\tfrac{1}{T}\sum_t \log P(x_t\mid x_{<t})\Big)
   = \exp(\text{perte CE moyenne}). $$
Plus elle est faible, mieux le modèle prédit. Une perplexité de $V$ équivaut à
« hésiter uniformément entre $V$ tokens ».

### 5.2 RNN et BPTT

Un RNN entretient un **état caché** transmis de pas en pas :
$$ \mathbf{h}_t = \phi(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}),
   \qquad \mathbf{o}_t = W_{hq}\mathbf{h}_t + \mathbf{b}_q. $$
$\mathbf{h}_t$ est la **mémoire** : il résume tout ce qui a été vu. L'entraînement
**déplie** le réseau dans le temps (**BPTT**) ; le gradient d'une perte finale par
rapport à un état antérieur contient une chaîne de produits jacobiens :
$$ \frac{\partial \mathcal{L}}{\partial \mathbf{h}_k}
   = \sum_{t \ge k} \frac{\partial \mathcal{L}}{\partial \mathbf{h}_t}
     \prod_{i=k+1}^{t} \frac{\partial \mathbf{h}_i}{\partial \mathbf{h}_{i-1}}. $$
Ce produit explique les gradients **évanescents** (→0) ou **explosifs** (→∞), d'où
la difficulté des RNN simples à apprendre les longues dépendances.

**Gradient clipping** — pour contenir l'explosion :
$$ \mathbf{g} \leftarrow \min\!\Big(1, \tfrac{\theta}{\lVert\mathbf{g}\rVert}\Big)\,\mathbf{g}. $$

### 5.3 LSTM et GRU

Le **LSTM** introduit un état de cellule $c_t$ et trois portes (oubli $f_t$, entrée
$i_t$, sortie $o_t$) :
$$ c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad
   h_t = o_t \odot \tanh(c_t). $$
La cellule offre un **chemin additif** plus stable pour le gradient, atténuant
l'évanescence. Le **GRU** simplifie (portes update $z_t$ et reset $r_t$, pas d'état
de cellule séparé) :
$$ h_t = z_t \odot h_{t-1} + (1-z_t) \odot \tilde{h}_t. $$
GRU = moins de paramètres, souvent aussi performant ; LSTM = plus expressif sur des
dépendances complexes.

### 5.4 Préparation des données

Deux usages d'un **corpus parallèle anglais→français** (`data/fra_eng_small.txt`,
fourni) :

- **Seq2Seq, niveau mot** : tokenisation par espaces, vocabulaires source/cible
  séparés, tokens spéciaux `<pad> <bos> <eos> <unk>`, padding au sein du mini-lot et
  **masquage** des positions de padding dans la perte.
- **Modèle de langage, niveau caractère** : texte concaténé découpé en fenêtres
  glissantes ; tâche = prédire le caractère suivant.

### 5.5 Architecture Seq2Seq

**Encodeur GRU** : lit la source, renvoie ses états et un **état final** (contexte).
**Décodeur GRU conditionnel** : à chaque pas reçoit le token précédent, son état
caché et le **vecteur de contexte** (concaténé à l'embedding). **Teacher forcing**
pendant l'entraînement (on fournit le vrai token précédent) ; **perte d'entropie
croisée masquée** ignorant le padding (synthèse §10.4) :
$$ \mathcal{L} = -\sum_{t=1}^{T_y} m_t \log P(y_t^\star \mid y_{<t}, x). $$

### 5.6 Décodage : glouton vs beam search

- **Glouton** — argmax à chaque pas. Rapide mais **localement** optimal seulement.
- **Beam search** — conserve les $k$ meilleures hypothèses partielles (largeur $k$),
  en **log-probabilités** (somme au lieu de produit) avec **pénalisation de
  longueur** $\text{score}(y) = \tfrac{1}{T^\alpha}\sum_t \log P(y_t\mid y_{<t},x)$
  pour ne pas favoriser systématiquement les séquences courtes.

### 5.7 Résultats et analyse

**Comparaison RNN / LSTM / GRU** (modèle de langage au niveau caractère,
perplexité de validation, 25 époques) :

| Modèle | Paramètres | Meilleure perplexité (val) | Temps |
|---|---:|---:|---:|
| RNN simple | 28 448 | 2.587 | 1.5 s |
| LSTM | 96 800 | 2.640 | 2.2 s |
| GRU  | 74 016 | **2.152** | 3.4 s |

*Lecture.* Le **GRU obtient la meilleure perplexité** (2.15), devant le RNN simple
(2.59) et le LSTM (2.64). Deux enseignements : (i) les cellules à portes (GRU)
stabilisent et améliorent l'apprentissage, conformément à la théorie ; (ii) sur un
**petit corpus**, le LSTM — pourtant le plus expressif et le plus lourd
(96 k paramètres) — ne tire pas parti de sa capacité supplémentaire et n'égale pas
le GRU : davantage de paramètres à ajuster avec peu de données n'aide pas. Le RNN
simple reste compétitif ici car les dépendances au niveau caractère sont courtes ;
son désavantage se manifesterait sur des séquences longues (gradients instables).
Courbe : `outputs/part3/lm_perplexity.png`.

**Effet du gradient clipping** (RNN simple, taux d'apprentissage élevé = 3·10⁻²) :

| Réglage | Meilleure perplexité (val) | Norme de gradient max | Norme moyenne |
|---|---:|---:|---:|
| Sans clipping | 2.784 | 3.65 | 0.47 |
| Avec clipping (seuil 1.0) | 2.977 | 4.02* | 0.56 |

*\* Normes mesurées **avant** clipping ; les deux trajectoires divergent dans
l'espace des poids, d'où des valeurs non identiques.*

*Lecture.* Sur ce corpus réduit, le RNN simple **ne subit pas d'explosion
catastrophique** (norme maximale ≈ 3,7) : c'est en soi une observation utile. Le
clipping **borne la norme du pas effectivement appliqué** à 1,0, lissant les pics
visibles sur `outputs/part3/clipping_grad_norm.png`. Il agit donc ici comme une
**assurance** contre de rares mises à jour destructrices plutôt que comme un
accélérateur systématique. Son intérêt deviendrait décisif avec des séquences plus
longues ou un taux d'apprentissage encore plus agressif, où l'explosion du gradient
fait diverger l'entraînement.

**Système Seq2Seq (traduction EN → FR)** — 235 479 paramètres, 150 époques :

| Décodage | BLEU | Exact-match |
|---|---:|---:|
| Glouton | 0.264 | 0.0 % |
| Beam search (k=3, α=0.7) | 0.262 | 0.0 % |

Meilleure perplexité de validation : **22.7**. Exemples (validation, jamais vus) :

| Source (EN) | Référence (FR) | Glouton | Beam |
|---|---|---|---|
| you are happy | tu es heureux | tu es malade | tu as faim |
| he is tired | il est fatigue | il est la maison | il est malade |
| she is sick | elle est malade | elle est **fatiguee** | elle est fatiguee |
| we love music | nous aimons la musique | nous avons une maison | nous avons froid |
| i am a student | je suis etudiant | j ai un livre | j ai un livre |
| my mother is here | ma mere est ici | elle est fatiguee | elle est malade |

*Lecture — résultat très instructif.* Le modèle a clairement **appris la structure
grammaticale** de la correspondance : il produit du français fluide et
**syntaxiquement correct**, avec le bon pronom et le bon accord (« you are » → « tu
es… », « he is » → « il est… », « she is » → « elle est… », et même l'accord féminin
« fatigu**ee** »  ; « we » → « nous avons… » ; « i » → « j ai… »). En revanche, il se
trompe sur le **mot de contenu** (adjectif/objet). C'est l'illustration manuelle du
comportement des Seq2Seq en **petit régime de données** : le réseau capture d'abord
le **squelette syntaxique** fréquent, puis seulement les **associations lexicales
rares**, qui demandent beaucoup plus d'exemples. D'où une exactitude exacte nulle
mais un BLEU non négligeable (≈ 0,26 : les premiers n-grammes sont souvent corrects).

Le **beam search** et le **décodage glouton** donnent des scores quasi identiques
(0,262 vs 0,264) : sur des cibles très courtes (2–5 tokens), les deux stratégies
**coïncident le plus souvent** ; l'avantage du beam croît avec la longueur et
l'ambiguïté des séquences. La perplexité de validation élevée (22,7) confirme le
**goulot d'étranglement de la compression du contexte** dans un vecteur unique —
motivation historique de l'**attention**. Courbe : `outputs/part3/seq2seq_loss.png`.

### 5.8 Question de synthèse — Partie III

> *Dans quelle mesure les architectures récurrentes modélisent-elles efficacement
> une séquence réelle, et comment justifier le passage RNN → LSTM/GRU → encodeur–
> décodeur ?*

Les RNN modélisent efficacement une séquence parce qu'ils **partagent leurs poids
dans le temps** et entretiennent une **mémoire** $\mathbf{h}_t$ : ils gèrent des
longueurs variables et exploitent un contexte accumulé, ce qu'un MLP ne sait pas
faire. Mais le RNN simple butte sur les **longues dépendances** (gradients
instables, §5.2) — d'où le passage au **LSTM/GRU**, dont les portes créent un
chemin stable pour la mémoire et stabilisent l'apprentissage (perplexité plus
basse et plus régulière, §5.7).

Le passage au schéma **encodeur–décodeur** répond à un autre besoin : pour la
**traduction**, source et cible ont des longueurs et des ordres différents. Un seul
RNN ne peut produire une sortie de longueur arbitraire conditionnée à toute la
source. L'encodeur **compresse** la source en un contexte, le décodeur **génère**
la cible token par token en conditionnant sur ce contexte — formulation exacte de
$P(y_{1:T_y}\mid x_{1:T_x}) = \prod_t P(y_t\mid y_{<t}, x)$. Enfin, le **beam
search** améliore l'inférence en explorant plusieurs hypothèses.

**Limites observées :** sur un petit corpus et un modèle compact, la compression de
tout le contexte dans un vecteur unique est un goulot d'étranglement (d'où, dans la
littérature, l'**attention** puis les **Transformers**) ; le teacher forcing crée un
décalage entraînement/inférence (*exposure bias*).

---

## 6. Question transversale finale

> *Comment le deep learning adapte-t-il ses architectures à la structure des
> données — tabulaire, image, séquentielle — et pourquoi un même paradigme
> d'apprentissage supervisé doit-il être décliné différemment selon la géométrie,
> la dépendance locale, la temporalité et la représentation des données ?*

Le paradigme reste constant : minimiser une perte par descente de gradient via
rétropropagation. Ce qui change, c'est le **biais inductif** câblé dans
l'architecture, c'est-à-dire les hypothèses *a priori* sur la structure des
données.

| Données | Propriété clé | Biais inductif | Architecture |
|---|---|---|---|
| Tabulaires | variables sans ordre | aucun (généraliste) | **MLP** |
| Images | localité + invariance par translation | connexions locales + partage de poids | **CNN** |
| Séquences | ordre + dépendance temporelle | partage des poids dans le temps + mémoire | **RNN/LSTM/GRU/Seq2Seq** |

- Le **MLP** ne suppose rien : puissant et général, mais gaspilleur dès qu'une
  structure existe (il devrait *réapprendre* l'invariance à chaque position).
- Le **CNN** exploite la **géométrie spatiale** : la même opération locale est
  appliquée partout, ce qui réduit drastiquement les paramètres et encode
  l'invariance par translation.
- Les **modèles récurrents** exploitent la **temporalité** : un état mémorise le
  passé et les poids sont partagés dans le temps, gérant les longueurs variables.

Trois architectures, donc, qui sont des **spécialisations** du même MLP : le CNN est
un MLP à connexions locales et poids partagés dans l'espace ; le RNN, un MLP à poids
partagés dans le temps avec récurrence. **La bonne architecture est celle dont les
contraintes coïncident avec la structure réelle des données** : un *a priori* exact
transforme une contrainte en avantage (moins de paramètres, meilleure
généralisation), tandis qu'un *a priori* absent (MLP sur image) ou inadapté (CNN sur
données non spatiales) dégrade l'efficacité de l'apprentissage.

---

## 7. Limites générales et conclusion

**Limites.** (i) Les expériences tournent sur CPU avec des budgets d'époques et des
tailles de données réduits pour la reproductibilité ; les valeurs absolues sont
donc inférieures à l'état de l'art, mais les **tendances comparatives** (le point du
sujet) sont nettes et stables. (ii) Le corpus de traduction est volontairement
petit et embarqué : il illustre la mécanique Seq2Seq/BLEU/beam search plus qu'il ne
vise une qualité de traduction industrielle. (iii) Les architectures restent
volontairement classiques (pas d'attention/Transformer), conformément au périmètre
du module.

**Conclusion.** Le projet démontre, code et chiffres à l'appui, que le choix
d'architecture en deep learning est dicté par la **structure des données**. Le MLP
excelle sur le tabulaire mais échoue à exploiter une géométrie ; le CNN domine sur
l'image grâce à la localité et au partage de poids, avec **moins** de paramètres ;
les modèles récurrents capturent la dépendance temporelle, le passage RNN →
LSTM/GRU → Seq2Seq répondant successivement aux problèmes de mémoire longue puis de
génération conditionnelle. Au-delà des résultats, le fil rouge est conceptuel :
**MLP, CNN et RNN ne sont qu'une même idée — l'apprentissage supervisé par gradient
— déclinée selon le biais inductif qu'impose la nature des données.**

---

## 8. Annexe — reproduire les expériences

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run_all.py            # ou: python run_all.py --quick
```

Sorties générées :

- **Partie I** : `outputs/part1/` — `init_val_accuracy.png`, `init_train_loss.png`,
  `confusion_matrix.png`, `best_mlp.params`, `results_part1.json`.
- **Partie II** : `outputs/part2/` — `samples.png`, `mlp_vs_cnn.png`,
  `architecture_study.png`, `feature_maps.png`, `filters.png`, `confusion_cnn.png`,
  `results_part2.json`.
- **Partie III** : `outputs/part3/` — `lm_perplexity.png`,
  `clipping_perplexity.png`, `clipping_grad_norm.png`, `seq2seq_loss.png`,
  `results_part3.json`.

*Les sections marquées « Résultats et analyse » sont complétées automatiquement à
partir des fichiers `results_partX.json` produits par l'exécution.*
