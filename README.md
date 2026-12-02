# Classification automatique de questions — CNN vs DistilBERT

Projet académique de Deep Learning comparant deux architectures pour la classification de questions en 6 catégories sémantiques sur le dataset TREC.

---

## Problématique

Classifier automatiquement des questions par type d'intention (description, entité, abréviation, humain, lieu, numérique) afin de permettre le routage intelligent de tickets, la gestion de FAQ ou l'amélioration de systèmes de question-réponse.

---

## Dataset — TREC

| Split | Exemples |
|-------|----------|
| Train | 5 452 questions |
| Test  | 500 questions  |

**6 classes (label-coarse) :**

| Label | Catégorie | Exemple |
|-------|-----------|---------|
| 0 | Description | *How did serfdom develop in Russia?* |
| 1 | Entity | *What films featured Popeye Doyle?* |
| 2 | Abbreviation | *What is the full form of .com?* |
| 3 | Human | *Who was Galileo?* |
| 4 | Location | *What county is Modesto, California in?* |
| 5 | Numeric | *When did Hawaii become a state?* |

---

## Architecture des modèles

### Modèle 1 — CNN (TensorFlow / Keras)

- **Embedding** : 100 dimensions, vocabulaire 10 000 mots
- **3 couches Conv1D** (256 → 128 → 64 filtres) avec BatchNormalization et LeakyReLU
- **GlobalMaxPooling1D** + Dense(128) + Dropout(0.5)
- **Optimiseur** : Adam (lr=0.0005), 20 epochs, batch size 32
- **Paramètres** : ~1,2 M

### Modèle 2 — DistilBERT (HuggingFace Transformers / PyTorch)

- **Modèle de base** : `distilbert-base-uncased` (pré-entraîné)
- **Fine-tuning** : 3 epochs, batch size 16, lr=2e-5
- **Tokenisation** : AutoTokenizer, max_length=128
- **Paramètres** : ~67 M (pré-entraînés)

---

## Résultats

### CNN — Accuracy : **88 %**

| Classe | Precision | Recall | F1-score |
|--------|-----------|--------|----------|
| Description | 0.90 | 0.94 | 0.92 |
| Entity | 0.70 | 0.88 | 0.78 |
| Abbreviation | 0.78 | 0.78 | 0.78 |
| Human | 0.94 | 0.89 | 0.91 |
| Location | 0.99 | 0.88 | 0.93 |
| Numeric | 0.97 | 0.79 | 0.87 |

### DistilBERT — Accuracy : **96 %**

| Classe | Precision | Recall | F1-score |
|--------|-----------|--------|----------|
| Description | 0.93 | 1.00 | 0.97 |
| Entity | 0.96 | 0.87 | 0.92 |
| Abbreviation | 1.00 | 1.00 | 1.00 |
| Human | 0.98 | 0.95 | 0.97 |
| Location | 0.98 | 0.97 | 0.98 |
| Numeric | 0.96 | 0.99 | 0.98 |

**DistilBERT surpasse le CNN de +8 points** grâce à sa compréhension contextuelle pré-entraînée sur de larges corpus.

---

## Exemple de prédiction

```python
predict_question_type("Who invented the telephone?")
# → "human"
```

---

## Stack technique

- **Python** — TensorFlow / Keras, PyTorch, HuggingFace Transformers
- **NLP** — Tokenisation, padding, embeddings, fine-tuning BERT
- **Évaluation** — Scikit-learn (`classification_report`, `confusion_matrix`)
- **Données** — Pandas, NumPy

---

## Lancement

### Prérequis

```bash
pip install tensorflow torch transformers scikit-learn pandas numpy tqdm
```

### Exécution

Ouvrir le notebook `Question_Classification_Dataset__TREC__Groupe3.ipynb` dans Jupyter et exécuter les cellules dans l'ordre :

1. **Prétraitement** — chargement TREC, tokenisation, padding
2. **CNN** — entraînement 20 epochs
3. **DistilBERT** — fine-tuning 3 epochs
4. **Évaluation** — rapport de classification des deux modèles
5. **Prédiction** — test sur une question personnalisée

Les fichiers `train.csv` et `test.csv` doivent être placés dans le même dossier que le notebook.

---

## Auteur

Jean-Samuel HAUDIE — Projet Deep Learning, IA School
