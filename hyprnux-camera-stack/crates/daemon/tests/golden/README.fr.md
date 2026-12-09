# Références de l'image par défaut

*[English version](README.md)*

Ces fichiers sont ce que donnait le code du démon de la caméra à l'enregistrement
de la référence, avant le travail de parité (lot L0).
`tests/golden.rs` refait tourner le même code et compare ligne par ligne ;
la moindre différence fait échouer le test. Les lignes qui commencent par
`#` sont des commentaires et ne sont pas comparées.

## Ce qui est enregistré

| Fichier | Contenu |
|---------|---------|
| `tuning-simulated.txt` | Pour chaque image, les mots de `Tuning` que donnent les boucles (`f32::to_bits` de la balance des blancs, du gain numérique, de la matrice de couleur et du gain analogique ; `f64::to_bits` du relèvement et du rendu), sur les statistiques du capteur simulé : paliers de lumière, scintillement à 100 Hz, zones colorées, 600 images. |
| `cpu-steady.txt`, `cpu-lamp.txt` | `fake:steady` et `fake:lamp` (une zone claire qui fait bouger le relèvement des tons moyens) en boucle fermée, 90 images : les mots de `Tuning`, la somme de contrôle de la table de tons, la grille de gains, la somme des statistiques et la somme de contrôle de la sortie de la voie CPU (`sample_checksum`, comme `frame.rs`). |
| `cpu-render.txt` | Le rendu CPU d'images brutes synthétiques fixes (une mire, des bords avec des points saturés et sous le noir, une scène sombre et bruitée) à plusieurs tailles, formats, rendus et relèvements. |
| `gpu-*.txt` | La même chose sur le GPU Intel de cette machine. La ligne `# gpu:` donne l'adaptateur et la version du pilote de l'enregistrement. |

`baseline/` contient les réglages livrés. `overrides/brightness-0.5/`
contient les mêmes passes avec `brightness = 0.5` venant de l'utilisateur :
un lot suivant prouve ainsi qu'un réglage atteint toujours l'image.
`sizes/` contient les rendus d'une taille offerte après L0, avec les
réglages livrés : `cpu-render-3840x2160.txt` et `gpu-render-3840x2160.txt`
(la mire et les bords en 3840x2160).

## Lancer le test

```bash
cd hyprnux-camera-stack
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  cargo test -p hyprnux-camera-stack --test golden
```

La partie GPU est sautée, avec une ligne qui dit pourquoi, quand :

- `HYPRNUX_CAMERA_GOLDEN_GPU=off` est posée ;
- `VK_ICD_FILENAMES` ne nomme pas le seul pilote Intel ;
- aucun nœud de rendu Intel ni appareil Vulkan ne s'ouvre ;
- une référence a été enregistrée sur un autre adaptateur ou une autre
  version du pilote.

Le `check()` du paquet n'a pas besoin de GPU.

`HYPRNUX_CAMERA_TEST_RUN_DIR` choisit le dossier de travail (sinon celui
que Cargo donne par cible).

## Écrire les références

`HYPRNUX_CAMERA_GOLDEN_WRITE` réécrit les références au lieu de comparer :

- `HYPRNUX_CAMERA_GOLDEN_WRITE=overrides` ne réécrit que `overrides/`. Un
  lot qui change exprès l'effet d'un réglage peut s'en servir, et son
  commit dit pourquoi.
- `HYPRNUX_CAMERA_GOLDEN_WRITE=sizes` n'écrit que les fichiers manquants
  de `sizes/` et compare tout le reste. Le lot qui offre une nouvelle
  taille le lance une fois ; un fichier déjà là n'est jamais réécrit.
- `HYPRNUX_CAMERA_GOLDEN_WRITE=baseline` réécrit tout. Le lot L0 l'a lancé
  une fois, à l'enregistrement de la référence.

**Les lots suivants ne doivent JAMAIS régénérer les références de
`baseline/`.** Une différence là est un changement de l'image par défaut,
ce qui est interdit : on corrige le code, pas la référence. S'il
faut réenregistrer une référence (autre machine, ou nouveau pilote GPU pour
les fichiers `gpu-*`), on le fait avec le code du commit L0, dans une
copie de travail séparée de ce commit, jamais avec le code d'un lot
suivant.
