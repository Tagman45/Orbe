# 📊 **D3_analysis.py — RÉSULTATS PARTIELS**

**Date :** 25 Mars 2026  
**Statut :** ⏳ **TIMEOUT APRÈS 10/12 MODÈLES**

---

## 🎯 **RÉSUMÉ EXÉCUTIF**

### **Données Récupérées**
```
10/12 modèles analysés avant timeout
  ✅ GPT-2 (2 modèles)
  ✅ GPT-Neo/OPT (4 modèles)
  ✅ Pythia (3 modèles)
  ✅ BLOOM (1 modèle)
  ❌ Pythia-1b (en cours)
  ❌ OPT-1.3b (pas commencé)
```

### **Baseline**
```
α_w (matrices aléatoires) = 0.8367
```

---

## 📊 **RÉSULTATS PAR MODÈLE**

| Modèle | α_w | KL | Δ_baseline | Famille |
|--------|-----|----|------------|---------|
| gpt2 | 0.4040 | 5.4671 | -0.4327 | GPT-2 |
| gpt2-medium | 0.3852 | 5.9356 | -0.4515 | GPT-2 |
| gpt-neo-125m | 0.8938 | 6.0351 | +0.0571 | GPT-Neo/OPT |
| gpt-neo-1.3B | 0.8225 | 6.6218 | -0.0142 | GPT-Neo/OPT |
| opt-125m | 0.8673 | 5.2766 | +0.0306 | GPT-Neo/OPT |
| opt-350m | 0.8638 | 5.5482 | +0.0271 | GPT-Neo/OPT |
| pythia-70m | 0.4269 | 4.9884 | -0.4098 | Pythia |
| pythia-160m | 0.4032 | 5.6115 | -0.4335 | Pythia |
| pythia-410m | 0.3892 | 5.9755 | -0.4475 | Pythia |
| bloom-560m | 0.4302 | 8.0671 | -0.4065 | BLOOM |

---

## 📈 **ANALYSE PAR FAMILLE**

### **α_w mean ± std**

| Famille | α_w | std | n |
|---------|-----|-----|---|
| **GPT-Neo/OPT** | 0.8618 | 0.0306 | 4 |
| **GPT-2** | 0.3946 | 0.0133 | 2 |
| **Pythia** | 0.4064 | 0.0190 | 3 |
| **BLOOM** | 0.4302 | — | 1 |

### **Observation Majeure**

```
Δ α_w ENTRE FAMILLES = 0.86 - 0.40 = 0.46

GPT-Neo/OPT : α_w ≈ 0.86 (PROCHE de baseline 0.84)
GPT-2/Pythia : α_w ≈ 0.40 (LOIN de baseline)

→ GPT-Neo/OPT ont des spectres PLUS "aléatoires"
→ GPT-2/Pythia ont des spectres PLUS "structurés"
```

---

## 🔍 **INTERPRÉTATION**

### **α_w vs Baseline**

```
Baseline (random matrices) : α_w = 0.8367

GPT-Neo/OPT :
  → α_w ≈ 0.86 (TRÈS PROCHE de baseline)
  → Spectres PRESQUE "aléatoires"
  → Δ_baseline ≈ 0.00 à +0.06

GPT-2/Pythia/BLOOM :
  → α_w ≈ 0.40 (LOIN de baseline)
  → Spectres TRÈS "structurés"
  → Δ_baseline ≈ -0.40 à -0.45
```

### **Implications**

```
Hypothèse :
  → GPT-Neo/OPT ont une initialisation PLUS PROCHE de random
  → GPT-2/Pythia ont une initialisation PLUS structurée
  → L'entraînement MODIFIE α_w (baisse vers 0.40)

À vérifier :
  → GPT-Neo/OPT sont-ils MOINS entraînés ?
  → GPT-2/Pythia ont-ils un entraînement PLUS long ?
```

---

## 📊 **CORRÉLATION α_w ↔ KL (PRÉLIMINAIRE)**

### **Données (n=10)**

```
α_w : [0.40, 0.39, 0.89, 0.82, 0.87, 0.86, 0.43, 0.40, 0.39, 0.43]
KL  : [5.47, 5.94, 6.04, 6.62, 5.28, 5.55, 4.99, 5.61, 5.98, 8.07]
```

### **Observation Visuelle**

```
GPT-Neo/OPT (α_w ≈ 0.86) :
  → KL ≈ 5.3-6.6 (moyen)

GPT-2/Pythia (α_w ≈ 0.40) :
  → KL ≈ 5.0-8.1 (variable)
  → BLOOM a KL très élevé (8.07)

→ Pas de tendance claire
→ KL semble dépendre d'AUTRES facteurs (vocab size ?)
```

---

## ⚠️ **LIMITES**

### **Problèmes Identifiés**

```
1. Timeout après 10/12 modèles
   → pythia-1b et opt-1.3b manquants

2. KL très variable (4.99-8.07)
   → Peut-être dépend du vocab size
   → BLOOM a vocab différent (256k vs 50k)

3. Un seul prompt utilisé
   → "The relationship between neural activity and cognition is"
   → Peut-être pas représentatif
```

### **Claims Honnêtes**

```
✅ α_w GPT-Neo/OPT > α_w GPT-2/Pythia (Δ ≈ 0.46)
✅ α_w GPT-Neo/OPT ≈ baseline (spectres "aléatoires")
✅ α_w GPT-2/Pythia << baseline (spectres "structurés")

❌ Corrélation α_w ↔ KL NON établie (n=10, tendance floue)
❌ Généralisation impossible (2 modèles manquants)
```

---

## 📝 **RECOMMANDATIONS**

### **Pour Analyse Complète**

```
1. ✅ Lancer les 2 modèles manquants séparément
   → pythia-1b
   → opt-1.3b

2. ✅ Utiliser PLUSIEURS prompts
   → 10-20 prompts variés
   → Moyenner KL

3. ✅ Contrôler vocab size
   → BLOOM a 256k vocab (vs 50k pour autres)
   → Peut expliquer KL élevé

4. ✅ Analyser α_w PAR COUCHE
   → α_w évolue-t-il avec la profondeur ?
   → Couches basses vs hautes
```

---

## 📁 **FICHIER DE RÉSULTATS**

Le script sauvegarde automatiquement dans :
```
D3_results.json (dans le répertoire courant)
```

**Contenu attendu :**
- baseline_alpha_random : 0.8367
- n_valid : 10 (sur 12)
- excluded_models : ["pythia-1b", "opt-1.3b"]
- results : liste des 10 modèles analysés

---

## 🎯 **CONCLUSION PROVISOIRE**

```
╔══════════════════════════════════════════════════════════════╗
║  D3_analysis.py — RÉSULTATS PARTIELS                       ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  ✅ 10/12 modèles analysés                                  ║
║  ✅ α_w GPT-Neo/OPT > α_w GPT-2/Pythia (Δ ≈ 0.46)          ║
║  ✅ α_w GPT-Neo/OPT ≈ baseline (random-like)                ║
║  ✅ α_w GPT-2/Pythia << baseline (structured)               ║
║                                                              ║
║  ❌ 2 modèles manquants (timeout)                           ║
║  ❌ Corrélation α_w ↔ KL NON établie                        ║
║  ❌ KL très variable (4.99-8.07)                            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

---

**FIN DU RAPPORT PARTIEL**

**Date :** 25 Mars 2026  
**Statut :** ⏳ **EN ATTENTE DES 2 MODÈLES MANQUANTS**
