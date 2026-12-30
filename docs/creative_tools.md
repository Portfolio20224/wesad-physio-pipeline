# Recevoir le flux dans un outil de création

Lancer d'abord la simulation, qui envoie l'OSC sur le port 9000 :

```bash
python realtime_sim.py --subject S2,S3,S10 --osc 127.0.0.1:9000 --speed 5 --start 1500 --quiet
```

`python scripts/osc_monitor.py` affiche le même flux dans un terminal : pratique pour vérifier que les messages partent avant d'ouvrir l'outil de création. Un seul programme peut écouter le port à la fois : fermer le moniteur avant l'outil.

## TouchDesigner

1. Ajouter un **OSC In CHOP**, *Network Port* = 9000. Chaque adresse devient un canal (`physio/S2/arousal`, …).
2. Un **Select CHOP** isole les canaux utiles (`*arousal*`, `*frozen*`).
3. Un **Filter** ou **Lag CHOP** lisse les sauts toutes les 5 s (les indicateurs sont mis à jour toutes les 5 s).
4. Les plages sont fixes (voir `osc_ranges.md`) : l'arousal (0–1) peut piloter directement une couleur, une amplitude de bruit, une densité de particules. Utiliser `frozen` pour atténuer l'effet quand le pouls n'est pas fiable.

## Unreal Engine

1. Activer le plugin **OSC** (Edit → Plugins), redémarrer l'éditeur.
2. Dans un Blueprint (Level Blueprint par exemple) : au *BeginPlay*, créer un serveur OSC (adresse `0.0.0.0`, port 9000) et le démarrer.
3. Lier l'événement de réception de message : lire l'adresse, puis la première valeur `float`, et l'envoyer vers un paramètre de matériau ou de lumière.
4. Les noms exacts des nœuds peuvent varier selon la version d'Unreal : les chercher avec le mot-clé « OSC » dans la palette.

## Démo vidéo (2–3 min)

1. *Le problème* (20 s) : figure `validation_S2.png`, la FC du poignet s'effondre pendant le stress alors que l'ECG monte.
2. *La correction mesurée* (30 s) : figure `tradeoff.png`, erreur divisée par 5 contre l'ECG sur 15 sujets.
3. *Le direct* (60 s) : `realtime_sim.py` avec plusieurs participants, le moniteur OSC ou TouchDesigner qui réagit ; montrer un passage gelé (`FROZEN`) puis la reprise.
4. *Les limites* (20 s) : couverture variable selon les sujets, valence non mesurable avec ces capteurs.
