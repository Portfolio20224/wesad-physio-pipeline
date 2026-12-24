# Données

## WESAD (à télécharger, ne pas versionner)

1. Télécharger l'archive depuis la page officielle : https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html (≈ 2,5 Go).
2. Décompresser ici, pour obtenir `data/WESAD/S2/S2.pkl`, `data/WESAD/S2/S2_quest.csv`, etc.
3. Vérifier : `python scripts/check_data.py --data-root data/WESAD --load`

Les auteurs autorisent un usage scientifique et non commercial, avec citation de l'article.
`data/WESAD/` est dans `.gitignore` : les données ne sont jamais publiées dans ce repo.

## Données d'exemple (synthétiques, versionnables)

`python scripts/make_example_data.py` écrit `data/example/SYN1/SYN1.pkl`, au même format que WESAD,
avec une vérité terrain connue (instants des battements, intervalle d'artefact). Elles servent aux tests
et à faire tourner la chaîne sans télécharger WESAD.
