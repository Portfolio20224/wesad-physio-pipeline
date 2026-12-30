# Sortie OSC : adresses et plages

Transport UDP, par défaut `127.0.0.1:9000`. Une valeur `float` par message, une ligne d'indicateurs toutes les 5 s par participant, émise 1 s après la fin de sa fenêtre. Chaque valeur est **bornée** à sa plage avant l'envoi, ce qui permet au patch récepteur (TouchDesigner, Unreal Engine) de la mapper directement.

| Adresse | Plage | Unité | Description |
|---|---|---|---|
| `/physio/<p>/hr` | 40 – 180 | bpm | Fréquence cardiaque |
| `/physio/<p>/rmssd` | 0 – 200 | ms | RMSSD |
| `/physio/<p>/temp_slope` | −1 – 1 | °C/min | Pente de température cutanée |
| `/physio/<p>/arousal` | 0 – 1 | — | Indice d'arousal (0,5 = niveau de calibration) |
| `/physio/<p>/quality` | 0 – 1 | — | Part de battements valides sur les 10 dernières secondes |
| `/physio/<p>/frozen` | 0 ou 1 | — | 1 tant que FC et RMSSD sont gelées (qualité du pouls insuffisante) |
| `/physio/<p>/calibrating` | 0 ou 1 | — | 1 pendant la calibration de début de session (pas encore d'arousal) |
| `/physio/group/arousal_mean` | 0 – 1 | — | Arousal moyen des participants disponibles |
| `/physio/group/n_live` | 0 – 64 | nombre | Participants dont l'arousal est disponible |

`<p>` est l'identifiant du participant (`S2`, `SYN1`…).

**Valeurs indisponibles.** Une valeur absente (gel au-delà de 10 s, calibration) n'est **pas envoyée** : le récepteur garde sa dernière valeur. `frozen`, `quality` et `calibrating` sont toujours envoyés et disent quelle confiance accorder aux autres. Pendant un gel du pouls, l'arousal peut continuer d'arriver : il repose alors sur la seule température cutanée.

Source de vérité : `src/physiopipe/osc_out.py` (`CHANNELS`, `SOURCE`) ; garder ce tableau synchronisé.
