# Format de session (v0.1)

Un dossier par session : `outputs/sessions/<sujet>/`.

| Fichier | Contenu | Colonnes |
|---|---|---|
| `session.json` | Métadonnées : version du format, sujet, origine des temps, fréquence, unité et colonnes de chaque flux | — |
| `BVP.csv` | PPG du poignet, 64 Hz | `t_ms, bvp` |
| `ACC.csv` | Accéléromètre du poignet, 32 Hz, en 1/64 g | `t_ms, acc_x, acc_y, acc_z` |
| `TEMP.csv` | Température cutanée, 4 Hz, en °C | `t_ms, temp_c` |
| `EDA.csv` | Activité électrodermale, 4 Hz, en µS | `t_ms, eda_us` |
| `events.csv` | Marqueurs d'événements (début de chaque condition) | `t_ms, label_id, label_name, event` |
| `beats.csv` | Battements détectés, datés du second battement de chaque intervalle | `t_ms, ibi_ms, valid` |
| `indicators.csv` | Flux d'indicateurs, une ligne par fenêtre | `t_ms, hr_bpm, rmssd_ms, hf_ms2, n_beats, valid_ratio, recent_valid_ratio, temp_mean_c, temp_slope_c_per_min, frozen, hr_bpm_z, rmssd_ms_z, temp_slope_c_per_min_z, arousal, arousal_terms, label` |

Règles :
- **Un flux par capteur**, chacun à sa fréquence native : pas de rééchantillonnage à l'enregistrement.
- **`t_ms`** : entier, en millisecondes, même origine pour tous les fichiers (début de session ; pour WESAD, début de l'enregistrement RespiBAN).
- Pour `indicators.csv`, `t_ms` est la **fin** de la fenêtre : la valeur ne dépend que du passé, comme en temps réel.
- `frozen = 1` signale une valeur gelée pendant un artefact ; au-delà de la durée maximale de gel, la valeur est vide (NaN).
