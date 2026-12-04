# FOMC Sentiment-Based Portfolio Optimization

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter_Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)

**Le langage de la Réserve fédérale apporte-t-il une information utile pour répartir un portefeuille entre les secteurs américains ?**

Ce projet analyse les transcriptions de **366 réunions du Federal Open Market Committee (FOMC)** et les rapproche des rendements de **12 industries américaines**. L’idée est de mesurer deux dimensions du discours : **le ton de la politique monétaire** et **la nouveauté du propos par rapport aux réunions précédentes**. Ces deux signaux servent ensuite à construire des portefeuilles sectoriels et à comparer leurs performances à un benchmark sans information textuelle.

| Univers | Décision d’allocation | Horizon de prévision AR | Contraintes |
|---|---|---|---|
| 12 industries américaines | À chaque réunion du FOMC | 21 séances de Bourse | 100 % investi, sans vente à découvert, maximum 25 % par secteur |

## Lancer le projet

Le notebook propose deux points d’entrée selon ce que l’on souhaite reproduire.

| Je souhaite… | Fichier à placer à côté du notebook | Exécution |
|---|---|---|
| **Reproduire les graphiques, les allocations et les backtests** | `01_signaux_transcripts_bruts.csv` | Laisser `REBUILD_SIGNALS = False` et exécuter toutes les cellules. Aucun GPU nécessaire. |
| **Recalculer les signaux à partir des textes** | `transcripts.xlsx` | Utiliser de préférence un GPU. Le notebook calcule les scores par réunion, puis crée le CSV final. |

**Dans Google Colab :** ouvrir le notebook `.ipynb`, déposer le fichier choisi dans `/content`, puis sélectionner **Exécution → Tout exécuter**. Les rendements sectoriels et le taux sans risque sont lus depuis les fichiers Parquet locaux s’ils existent ; sinon, le notebook les télécharge depuis la bibliothèque de Kenneth French.

> **Pour une première lecture du projet, commencer avec le CSV des signaux.** Il permet de passer directement de l’interprétation du discours aux décisions d’allocation. Le calcul NLP complet n’est utile que pour reconstruire ou modifier les signaux.

## Du texte au portefeuille

```mermaid
flowchart TD
    A["Transcriptions brutes par intervention"] --> B["CBSent : sentiment monétaire"]
    A --> C["MiniLM : surprise textuelle"]
    B --> D["Deux signaux par réunion"]
    C --> D
    D --> E["Régressions sectorielles à 21 séances"]
    D --> F["Sélection de réunions historiques comparables"]
    G["Rendements quotidiens des 12 industries"] --> E
    G --> F
    E --> H["Allocation moyenne-variance"]
    F --> I["Allocation par régime"]
    H --> J["Backtest face au benchmark"]
    I --> J
```

## 1. Les données

### Transcriptions des réunions

Dans `transcripts.xlsx`, **une ligne correspond à une intervention**, et non à une réunion entière. Le notebook utilise principalement trois colonnes :

| Colonne | Utilisation |
|---|---|
| `date` | Identifier la réunion à laquelle appartient l’intervention. |
| `sequence` | Reconstituer l’ordre des prises de parole. |
| `text` | Analyser le contenu de l’intervention. |

Les interventions sont triées par date et par ordre de parole, puis regroupées **en mémoire**. Cette étape évite de stocker une réunion entière dans une seule cellule Excel, dont la longueur est limitée. Le sentiment est mesuré phrase par phrase ; la surprise est mesurée à l’échelle de la réunion.

### Rendements sectoriels

L’univers d’investissement est celui des **12 Industry Portfolios** de Kenneth French. Nous utilisons les rendements quotidiens *value-weighted* : **à l’intérieur de chaque industrie**, les entreprises sont pondérées par leur capitalisation boursière. Le notebook détermine ensuite une seconde pondération : **le poids de chaque industrie dans le portefeuille final**.

Les secteurs couvrent notamment les biens de consommation durables et non durables, l’industrie manufacturière, l’énergie, la chimie, les équipements professionnels, les télécommunications, les services aux collectivités, le commerce, la santé et la finance. Le taux sans risque quotidien est utilisé pour calculer les rendements excédentaires et les ratios de performance.

## 2. Construire les deux signaux

### Signal 1 — Le discours est-il hawkish ou dovish ?

Le modèle préentraîné **CBSent** attribue à chaque phrase trois probabilités : *dovish*, *hawkish* et *neutral*. Le projet utilise le modèle en **inférence**, sans le réentraîner.

Pour une phrase \(p\), le score est :

$$
s_p = P(\text{dovish}\mid p) - P(\text{hawkish}\mid p).
$$

Le sentiment d’une réunion est la **moyenne des scores de ses phrases**. Chaque phrase a le même poids ; un intervenant qui prononce davantage de phrases contribue donc davantage au score final.

| Score | Lecture |
|---|---|
| Proche de **−1** | Discours fortement **hawkish** : orientation monétaire restrictive. |
| Proche de **0** | Discours principalement neutre, ou équilibre entre propos hawkish et dovish. |
| Proche de **+1** | Discours fortement **dovish** : orientation monétaire accommodante. |

**Exemple :** si CBSent attribue à une phrase 85 % de probabilité *hawkish*, 5 % *dovish* et 10 % *neutral*, son score est `0,05 − 0,85 = −0,80`. Il s’agit d’un score de **tonalité du texte**, pas d’une probabilité de hausse des taux.

### Signal 2 — Le discours change-t-il par rapport aux réunions précédentes ?

Le modèle **all-MiniLM-L6-v2** transforme le texte en vecteurs numériques qui représentent son contenu sémantique. Comme une transcription est longue, elle est découpée en blocs de **200 tokens**. Les vecteurs des blocs sont moyennés en tenant compte de leur longueur, puis normalisés pour obtenir **un vecteur par réunion**.

Le vecteur de la réunion courante est comparé au vecteur moyen des **huit réunions précédentes** :

$$
\text{Surprise}_t =
\frac{1-\cos\left(E_t,\overline{E}_{t-8:t-1}\right)}{2}.
$$

Le score appartient à **[0, 1]**. Plus il est élevé, plus le contenu de la réunion s’écarte des discours récents. Les huit premières réunions servent à construire l’historique de référence et n’ont donc pas de score de surprise.

> **Pourquoi garder deux signaux ?** Une réunion peut être très hawkish mais peu surprenante si la Fed tient le même discours depuis plusieurs mois. À l’inverse, un nouveau sujet peut modifier fortement le contenu d’une réunion sans rendre son ton global plus hawkish ou plus dovish. La surprise mesure ici une **nouveauté textuelle**.

## 3. Comparer cinq allocations

| Stratégie | Comment sont déterminés les poids ? |
|---|---|
| **Benchmark** | Allocation de référence construite à partir des rendements passés, sans signal textuel. |
| **MV + sentiment** | Prévision sectorielle à 21 séances à partir du rendement passé et du sentiment CBSent, puis optimisation moyenne-variance. |
| **MV + surprise** | Même méthode, en utilisant la surprise textuelle plutôt que le sentiment. |
| **MV + 2 signaux** | Prévision sectorielle combinant le rendement passé, le sentiment et la surprise. |
| **MV régimes** | Sélection de réunions historiques comparables, puis maximisation du Sharpe estimé sur les séances qui ont suivi ces réunions, sans terme autorégressif. |

### Approche A — Prévoir le rendement de chaque secteur

À chaque réunion, une **régression Ridge** est estimée séparément pour chaque industrie. La variable à prévoir est le **rendement cumulé du secteur sur les 21 séances suivant la clôture d’exécution**. Le modèle produit donc **une prévision par secteur**, et non une prévision différente pour chacun des 21 jours.

Dans la variante complète, la prévision dépend de trois informations :

1. Le rendement cumulé du secteur sur les **21 séances passées**.
2. Le **sentiment** de la réunion actuelle.
3. La **surprise** de cette même réunion.

Le modèle est réestimé sur **au plus 120 réunions passées**, avec un minimum de **60 observations admissibles**. Une réunion ne rejoint l’apprentissage que lorsque son rendement futur à 21 séances est entièrement observé avant la nouvelle exécution. La standardisation est elle aussi ajustée sur le seul échantillon d’apprentissage.

Les 12 prévisions forment le vecteur de rendements attendus \(\hat{\mu}\). La covariance \(\hat{\Sigma}\) est estimée avec **Ledoit-Wolf** sur des blocs historiques de 21 séances. Les variantes utilisent la même covariance à une date donnée : la comparaison porte donc sur ce que le sentiment et la surprise apportent aux **prévisions de rendement**.

L’optimiseur de Markowitz choisit les poids \(w\) qui maximisent :

$$
w^\top\hat{\mu} - \frac{\gamma}{2} w^\top\hat{\Sigma}w
\qquad \text{avec} \qquad
\sum_j w_j = 1,\quad 0 \leq w_j \leq 25\%.
$$

### Approche B — Rechercher des réunions comparables

La stratégie par régimes pose une autre question : **après les réunions qui ressemblaient à celle d’aujourd’hui, quels secteurs ont offert le meilleur compromis entre rendement et risque ?**

À chaque décision :

1. On sélectionne les anciennes réunions dont la période de détention est déjà terminée.
2. On standardise leurs scores de sentiment et de surprise, puis **K-means** forme trois groupes sur ce seul historique.
3. La réunion actuelle est affectée au groupe dont le centre est le plus proche. Si le groupe contient moins de **15 réunions**, la stratégie utilise toute la fenêtre historique admissible.
4. Pour chaque réunion retenue, on récupère les **rendements quotidiens à partir du lendemain de sa clôture d’exécution et jusqu’à la clôture du rééquilibrage suivant**.
5. On rassemble ces séances, on retire le taux sans risque quotidien et on estime les poids qui **maximisent le Sharpe historique** sur cet échantillon, sous les mêmes contraintes de portefeuille.

**Exemple :** si la réunion actuelle appartient à un groupe contenant 25 anciennes réunions, ce sont les séances de marché correspondant à ces **25 épisodes** qui alimentent l’optimisation. Un épisode plus long apporte davantage d’observations quotidiennes. Les groupes sont recalculés à chaque décision : le « groupe 2 » d’une date n’a pas nécessairement la même signification que le « groupe 2 » d’une autre date.

## 4. Lire les résultats

Le notebook sépare deux questions : **les signaux améliorent-ils la lecture des rendements sectoriels ?** Et **cette information se traduit-elle par un meilleur portefeuille ?**

| Sortie du notebook | Question à laquelle elle répond |
|---|---|
| **Historique des deux signaux** | Quand le discours a-t-il été le plus hawkish, le plus dovish ou le plus atypique ? |
| **Prévisions positives et négatives** | Quand le modèle annonce une hausse ou une baisse, quel rendement observe-t-on réellement ? |
| **Cartes sectorielles : prévu vs réalisé** | Quels secteurs ont progressé ou reculé après les réunions hawkish, dovish ou à forte surprise ? |
| **Carte des régimes** | Quelles réunions passées ont été jugées comparables et utilisées pour la dernière décision ? |
| **Poids des derniers rééquilibrages** | Comment les prévisions et le risque estimé se traduisent-ils en positions concrètes ? |
| **Capital en base 100 et drawdowns** | Comment évoluent les stratégies et quelles pertes subissent-elles depuis leur dernier sommet ? |

Le backtest simule un rééquilibrage **à la clôture de la première séance de Bourse suivant chaque réunion**. Le rendement de cette séance revient aux anciens poids ; les nouveaux poids s’appliquent après la clôture. Entre deux réunions, les positions évoluent avec les marchés. **L’horizon de prévision de 21 séances n’impose donc pas une vente au bout de 21 jours.**

Les stratégies sont comparées sur les mêmes dates, sur **l’historique complet**, puis sur la **période depuis 2000**. Le rendement cumulé et le **CAGR** décrivent la performance totale et annualisée ; la volatilité, le **Sharpe**, le **Sortino** et le **drawdown maximal** permettent de juger le risque pris pour l’obtenir.

## 5. Bibliothèques utilisées

| Bibliothèque | Rôle dans le projet |
|---|---|
| `pandas` · `numpy` | Préparation des textes, alignement des dates, rendements, signaux et poids. |
| `torch` · `transformers` | Chargement de CBSent et classification des phrases, sur CPU ou GPU. |
| `sentence-transformers` | Encodage sémantique des réunions avec MiniLM. |
| `scikit-learn` | Standardisation, régressions Ridge, clustering K-means et covariance Ledoit-Wolf. |
| `scipy` | Optimisation des portefeuilles sous contraintes. |
| `matplotlib` | Visualisation des signaux, des régimes, des allocations et des performances. |
| `openpyxl` · `pyarrow` | Lecture des transcriptions Excel et des données financières au format Parquet. |
| `tqdm` | Suivi de la progression pendant le traitement des réunions. |

## Sources

- [Federal Reserve — FOMC Historical Materials](https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm)
- [Kenneth R. French Data Library — portefeuilles sectoriels et taux sans risque](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- [CBSent — modèle de classification du discours monétaire](https://huggingface.co/Woochachino/cbsent)
- [all-MiniLM-L6-v2 — modèle de représentation sémantique](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
