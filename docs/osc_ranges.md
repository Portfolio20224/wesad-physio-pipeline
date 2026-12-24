# Sortie OSC : adresses et plages

Transport UDP, par défaut `127.0.0.1:9000`. Une valeur `float` par message. Chaque valeur est **bornée** à sa plage avant l'envoi, ce qui permet au patch récepteur (TouchDesigner, Unreal Engine) de la mapper directement.

| Adresse | Plage | Unité | Description |
|---|---|---|---|
| `/physio/<p>/hr` | 40 – 180 | bpm | Fréquence cardiaque |
| `/physio/<p>/rmssd` | 0 – 200 | ms | RMSSD |
| `/physio/<p>/temp_slope` | −1 – 1 | °C/min | Pente de température cutanée |
| `/physio/<p>/arousal` | 0 – 1 | — | Indice d'arousal |
| `/physio/<p>/quality` | 0 – 1 | — | Part de battements valides dans la fenêtre |
| `/physio/<p>/frozen` | 0 ou 1 | — | 1 tant que les indicateurs sont gelés |
| `/physio/group/arousal_mean` | 0 – 1 | — | Arousal moyen sur l'ensemble des participants |

`<p>` est l'identifiant du participant (`S2`, `SYN1`…). Source de vérité : `src/physiopipe/osc_out.py` (`CHANNELS`) ; garder ce tableau synchronisé.
