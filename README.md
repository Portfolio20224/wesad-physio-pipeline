# Chaîne de traitement PPG + température cutanée, du signal brut à l'outil de création

Prend un pouls (PPG) et une température cutanée bruts, les filtre, détecte les battements, calcule FC, RMSSD et HF par fenêtre glissante, gèle les indicateurs pendant les artefacts, normalise par rapport à la baseline de chaque participant, puis publie un flux d'indicateurs horodaté en millisecondes, en CSV ou en **OSC** vers TouchDesigner ou Unreal Engine. Démontré sur le jeu de données ouvert **WESAD** (15 participants, protocole baseline / stress / amusement / méditation).

> 🎬 Démo vidéo : https://www.loom.com/share/114f6d7b453d4609b651784ceb645b63 · 📄 Note technique :  (docs/Note technique - chaîne PPG et température.pdf)

**Résultats sur WESAD (15 sujets)**

| Mesure du pouls au poignet, contre l'ECG du thorax (médianes sur 13 sujets non utilisés pour le réglage) | Détecteur initial | Chaîne finale |
|---|---|---|
| Erreur de FC par fenêtre de 60 s | 4,7 bpm | **0,9 bpm** |
| Fenêtres à moins de 5 bpm de l'ECG | 69 % | **99 %** |
| Erreur de FC pendant le stress (TSST) | 15,2 bpm | **1,3 bpm** |
| Erreur de RMSSD | 82 ms | **12 ms** |
| Couverture (fenêtres où la chaîne sort une valeur) | 69 % | 59 % |

| Indice d'arousal (15 sujets) | Calibration en début de session (comme en direct) | Baseline du protocole |
|---|---|---|
| Stress > baseline | 13/15 sujets, Wilcoxon p = 0,001 | 14/15 sujets, p = 0,0001 |
| Corrélation avec l'arousal SAM, intra-sujet (Spearman) | 0,42 | 0,55 |
| Corrélation avec la valence SAM, intra-sujet | −0,27 | −0,38 |

Avant correction de la détection, l'indice ne distinguait pas le stress (8/15 sujets, p = 0,68). Plafond donné par l'ECG : la FC monte pendant le stress chez 15/15 sujets.
Limite principale : la couverture varie de 29 % à 80 % selon les sujets, et pour 4 sujets le pouls est illisible pendant tout le stress (l'indice repose alors sur la température) — voir `evaluate.py`, variantes `pulse` et `temp`.

![Indicateurs par condition](docs/img/conditions.png)

## Démarrage rapide

```bash
pip install -r requirements.txt
python -m pytest                      # 32 tests, contre une vérité terrain synthétique
python scripts/make_example_data.py   # 6 sujets synthétiques au format WESAD (avec SAM)
python pipeline.py --data-root data/example --subject all
python evaluate.py --data-root data/example
python scripts/plot_session.py outputs/sessions/SYN1

python pipeline.py --subject all      # les 15 sujets WESAD (voir data/README.md)
python evaluate.py
python validate.py --subject all      # PPG du poignet contre ECG du thorax, battement par battement
python scripts/plot_validation.py S2 --configs prominence,slope,slope-sqi0.6
python scripts/plot_tradeoff.py
python validate.py --subject all --configs slope-sqi0.6 --realtime   # le mode temps réel contre l'ECG

python scripts/osc_monitor.py         # terminal 1 : affiche le flux OSC reçu
python realtime_sim.py --subject S2,S3,S10 --osc 127.0.0.1:9000 --speed 5 --start 1500   # terminal 2 : un « public » de 3 participants
```

Recevoir le flux dans TouchDesigner (réseau construit par `touchdesigner/build_network.py`) ou Unreal Engine, et plan de la démo vidéo : [`docs/creative_tools.md`](docs/creative_tools.md).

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
| Filtrage passe-bande (hors ligne et causal) | `filtering.py` | ✅ |
| Détection de pics + interpolation sous-échantillon | `peaks.py` | ✅ |
| FC, RMSSD, HF par fenêtre | `hrv.py` | ✅ |
| Température : moyenne et pente | `temperature.py` | ✅ |
| Artefacts (IBI + accéléromètre) et gel limité | `artifacts.py` | ✅ |
| Normalisation baseline (protocole / calibration) | `baseline.py` | ✅ |
| Indice d'arousal + confrontation au SAM (variantes tous / pouls seul / température seule) | `indices.py`, `evaluate.py` | ✅ |
| Figure de contrôle par session | `scripts/plot_session.py` | ✅ |
| Référence ECG (pics R) + validation PPG vs ECG | `reference.py`, `validate.py` | ✅ |
| Détecteurs PPG : pente max. (défaut), Elgendi et al. (2013), proéminence | `peaks.py` (`--peak-method`) | ✅ |
| Indice de qualité par battement (gabarit) | `artifacts.py` (`--sqi`) | ✅ |
| Figure du compromis couverture / précision | `scripts/plot_tradeoff.py` | ✅ |
| Traitement temps réel causal, bloc par bloc | `realtime.py` | ✅ |
| Simulation d'un public (plusieurs participants) + moyenne de groupe | `realtime_sim.py` | ✅ |
| Sortie OSC à plages fixes + moniteur | `osc_out.py`, `scripts/osc_monitor.py` | ✅ |
| Réseau TouchDesigner de démo (construit par script) | `touchdesigner/build_network.py` | ✅ (à vérifier dans TouchDesigner) |

## Validation contre l'ECG

WESAD enregistre un ECG thoracique (700 Hz) synchronisé avec le PPG du poignet. `validate.py` s'en sert comme vérité terrain :
part des battements ECG retrouvés (sensibilité), part des pics PPG qui sont de vrais battements (précision), erreur de FC
et de RMSSD par fenêtre, couverture (part des fenêtres où la chaîne sort une valeur), séparément en baseline et en stress.
L'ECG donne aussi le plafond du test baseline/stress : ce que la meilleure mesure de pouls possible permettrait de montrer.

**Ce que la validation a montré sur WESAD, et ce qui a été changé** (réglages choisis sur S2 et S10 uniquement ; les 13 autres sujets servent de confirmation, et donnent les mêmes chiffres) :

1. *Horloges qui dérivent.* Le délai pic R → pic PPG varie de 0,15 à 0,72 s au cours d'une session : le E4 et le RespiBAN n'ont été synchronisés qu'une fois, à la main. L'appariement des battements estime donc ce délai localement (fenêtre de ±30 s).
2. *Forme du pouls sur le E4.* Le sommet systolique est un plateau large (0,1–0,4 s), la montée est raide. Le repère retenu est le **point de pente maximale de la montée** (détecteur d'Elgendi appliqué à la dérivée), plus stable que le sommet.
3. *Pouls illisible pendant certaines tâches.* Pendant le TSST de S2, aucun pouls n'est visible : du bruit passe pour des battements à un rythme plausible, et ni le critère physiologique ni l'accéléromètre ne le détectent. Ajout d'un **indice de qualité par battement** (corrélation avec le gabarit médian des 20 battements précédents, causal). La chaîne gèle au lieu d'inventer une FC.

![Compromis couverture / précision](docs/img/tradeoff.png)

Le seuil de qualité règle le compromis : plus il est haut, moins la chaîne parle, mais plus ce qu'elle dit est juste (`--sqi`). Le critère accéléromètre n'apporte presque plus rien une fois l'indice de qualité en place.

La sensibilité « battement par battement » (environ 57 %) n'est pas un bon indicateur ici : la dérive des horloges limite l'appariement, alors que 99 % des fenêtres sont à moins de 5 bpm de l'ECG. Les erreurs par fenêtre sont les mesures retenues.

## Temps réel

`realtime.py` applique la même chaîne de façon causale, sur des blocs de 250 ms : filtre à état conservé, détection sur un tampon de 12 s, indice de qualité calculé sur les battements précédents, calibration sur les 2 premières minutes, une ligne d'indicateurs toutes les 5 s. Mesuré sur WESAD :
- **calcul** : moins de 1 ms par bloc de 250 ms en moyenne, soit environ 0,5 % du temps disponible ;
- **latence** : chaque fenêtre est émise 1 s après sa fin, le temps que ses derniers battements soient validés ;
- **justesse** : face à l'ECG, même erreur que le mode hors ligne (S2 : 0,64 bpm dans les deux cas ; S10 : 1,05 contre 1,06 bpm), pour 1 à 3 points de couverture en moins.

## Choix techniques notables

- **Pics** : point de pente maximale de la montée (voir la validation). Le détecteur par proéminence reste disponible : son seuil est relatif aux 3 s **passées** (causal), sans quoi un artefact à venir masquait les battements qui le précèdent.
- **Interpolation parabolique** des pics : à 64 Hz, un échantillon vaut 15,6 ms ; l'erreur médiane de calage passe d'environ 4 à 1,5 ms sur les données synthétiques.
- **Gel** déclenché par la qualité des 10 dernières secondes, pas par celle de la fenêtre de 60 s : FC et RMSSD n'utilisent déjà que les battements valides, et le ratio sur 60 s maintenait le gel 45 s après la fin de l'artefact.
- **Deux normalisations** : calibration en début de session (ce que permet le direct) et baseline du protocole (borne haute hors ligne), comparées dans l'évaluation.

![Session de contrôle](docs/img/session_SYN1.png)

## Structure

```
pipeline.py            chaîne hors ligne, de bout en bout (indicators.csv, beats.csv)
evaluate.py            comparaison des conditions et confrontation au SAM
validate.py            PPG du poignet contre ECG du thorax
realtime_sim.py        rejeu par blocs, public simulé, sortie OSC
src/physiopipe/        modules de traitement
tests/                 tests contre une vérité terrain synthétique, temps réel vs hors ligne, OSC
scripts/               figures, vérification et export des données, moniteur OSC
docs/                  format de session, plages OSC, outils de création
data/                  WESAD (non versionné) et données d'exemple
```

## Données et citation

WESAD n'est pas redistribué ici : voir [`data/README.md`](data/README.md). Les auteurs l'autorisent pour un usage scientifique et non commercial, avec citation :

> P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018. https://doi.org/10.1145/3242969.3242985
