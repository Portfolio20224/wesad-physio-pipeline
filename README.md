# Chaîne de traitement PPG + température cutanée, du signal brut à l'outil de création

Prend un pouls (PPG) et une température cutanée bruts, les filtre, détecte les battements, calcule FC, RMSSD et HF par fenêtre glissante, gèle les indicateurs pendant les artefacts, normalise par rapport à la baseline de chaque participant, puis publie un flux d'indicateurs horodaté en millisecondes, en CSV ou en **OSC** vers TouchDesigner ou Unreal Engine. Démontré sur le jeu de données ouvert **WESAD** (15 participants, protocole baseline / stress / amusement / méditation).

> 🎬 Démo vidéo : *(lien à ajouter)* · 📄 Note technique : *(lien à ajouter)*

<!-- Figure clé à ajouter : indicateurs normalisés par condition, 15 sujets -->
<!-- Tableau de résultats à ajouter : Wilcoxon baseline/stress, corrélation avec le SAM -->

## Démarrage rapide

```bash
pip install -r requirements.txt
python -m pytest                      # tests (les étapes à venir sont marquées xfail)
python pipeline.py --synthetic        # chaîne complète sur une session synthétique, sans téléchargement
python pipeline.py --subject S2       # un sujet WESAD (voir data/README.md)
python realtime_sim.py --synthetic --speed 10 --osc 127.0.0.1:9000
```

## Architecture

```
                 E4 (poignet)                                    sorties
  BVP 64 Hz ─► filter_ppg ─► detect_peaks ─► IBI ─┐
                (passe-bande)  (+ interpolation)  │
  ACC 32 Hz ─────────────────────────────────────►├─► artifact_mask ─► compute_hrv ──┐
                                                  │   (IBI + mouvement)  FC/RMSSD/HF │
  TEMP 4 Hz ─► compute_temp_features ────────────────────────────────────────────────┤
                (moyenne, pente)                                                     ▼
                                                         freeze (gel limité) ─► normalize_baseline
                                                                                     │ (calibration)
                                                                                     ▼
                                                                              arousal_index
                                                                                     │
                                          ┌──────────────────────────────────────────┼─────────────┐
                                          ▼                                          ▼             ▼
                                   indicators.csv (t_ms)                    OSC /physio/<p>/…   tableau de bord
```

Tous les flux partagent un horodatage commun en ms ; chaque indicateur est daté de la **fin** de sa fenêtre, donc calculable en temps réel.

## Avancement

| Étape | Module | État |
|---|---|---|
| Chargement WESAD + synchronisation des flux | `io/wesad.py` | ✅ |
| Données synthétiques avec vérité terrain | `synthetic.py` | ✅ |
| Format de session (un flux par capteur, ms, événements) | `recording.py` | ✅ |
| Filtrage passe-bande (hors ligne et causal) | `filtering.py` | ⏳ |
| Détection de pics + interpolation sous-échantillon | `peaks.py` | ⏳ |
| FC, RMSSD, HF par fenêtre | `hrv.py` | ⏳ |
| Température : moyenne et pente | `temperature.py` | ⏳ |
| Artefacts (IBI + accéléromètre) et gel limité | `artifacts.py` | ⏳ |
| Normalisation baseline (protocole / calibration) | `baseline.py` | ⏳ |
| Indice d'arousal + confrontation au SAM | `indices.py` | ⏳ |
| Simulation temps réel par blocs | `realtime_sim.py` | ⏳ (rejeu ✅) |
| Sortie OSC à plages fixes | `osc_out.py` | ⏳ (plages ✅) |

## Structure

```
pipeline.py            chaîne hors ligne, de bout en bout
realtime_sim.py        rejeu par blocs + traitement en flux
src/physiopipe/        modules de traitement
tests/                 tests unitaires et contrats des étapes à venir
scripts/               vérification des données, génération des données d'exemple
docs/                  format de session, plages OSC
data/                  WESAD (non versionné) et données d'exemple
```

## Données et citation

WESAD n'est pas redistribué ici : voir [`data/README.md`](data/README.md). Les auteurs l'autorisent pour un usage scientifique et non commercial, avec citation :

> P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018. https://doi.org/10.1145/3242969.3242985
