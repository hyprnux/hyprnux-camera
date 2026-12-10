---
title: Réglages de la caméra
description: "Réglez la caméra en modifiant un fichier : où sont les trois fichiers config.toml, lequel l'emporte, les préréglages, les fichiers par capteur, chaque réglage et son défaut, des exemples, et ce que fait une erreur."
audience: user
---

# Réglages de la caméra

Vous pouvez régler la caméra en modifiant un fichier. La page Caméra de l'application Réglages écrit ce même fichier, mais vous n'en avez pas besoin.

## Où sont les fichiers

| Fichier | Pour qui |
|---|---|
| `~/.config/hyprnux/camera/config.toml` | vous seul |
| `/etc/hyprnux/camera/config.toml` | tous les utilisateurs de cet ordinateur (à modifier en root) |
| `/usr/share/hyprnux/camera/config.toml` | les valeurs livrées par le paquet, chacune avec un commentaire qui l'explique. Ne le modifiez pas : une mise à jour le remplace. Copiez-y des lignes. |

**Lequel l'emporte.** Pour chaque réglage, votre fichier l'emporte sur celui de l'ordinateur, qui l'emporte sur le fichier livré. N'écrivez que les réglages que vous voulez changer. Un réglage absent vient du fichier du dessous.

Chaque fichier est au format TOML : un réglage par ligne, son nom, `=`, puis sa valeur. Une ligne qui commence par `#` est un commentaire : écrivez-en autant que vous voulez.

```toml
# Plus clair, et sans scintillement sous des lampes en 60 Hz.
brightness = 1.25
flicker = "60"
```

Écrivez les noms tels quels, sans guillemets, un par ligne. Ne les mettez pas sous un en-tête `[section]` et ne reliez pas deux noms par un point : ce fichier n'a pas de sections.

Les dossiers n'existent peut-être pas encore. Créez-les : `mkdir -p ~/.config/hyprnux/camera`, ou `sudo mkdir -p /etc/hyprnux/camera`.

## Préréglages

Un préréglage est un ensemble nommé de réglages dans un fichier à lui, `<nom>.toml`, dans un dossier `presets` à côté des fichiers `config.toml` :

| Dossier | Pour qui |
|---|---|
| `~/.config/hyprnux/camera/presets/` | vous seul |
| `/etc/hyprnux/camera/presets/` | tous les utilisateurs de cet ordinateur (à modifier en root) |
| `/usr/share/hyprnux/camera/presets/` | les préréglages livrés par le paquet. Ne les modifiez pas : une mise à jour les remplace. Copiez-en un sous un autre nom. |

Le nom d'un préréglage est fait de lettres minuscules, de chiffres, de points et de tirets, jusqu'à 48 caractères ; `none` n'est pas un nom. Un fichier du même nom dans un dossier plus haut remplace entièrement celui du dessous : les deux ne se mélangent pas.

Un préréglage s'écrit comme `config.toml`. Il peut contenir tous les réglages sauf `preset` et `min-size`, et il a trois réglages à lui, chacun facultatif : `label`, le nom à afficher en anglais ; `label-fr`, le nom à afficher en français ; `sensor`, le seul capteur sur lequel il s'applique (par exemple `"ov08x40"`). Enregistrez ceci sous `~/.config/hyprnux/camera/presets/office.toml` :

```toml
# Mon rendu de bureau.
label = "Office"
label-fr = "Bureau"
contrast = 1.1
saturation = 1.15
gamma = 2.4
```

Puis choisissez-le dans votre `config.toml`. Une ligne à côté de `preset` l'emporte sur le préréglage :

```toml
# Le rendu de bureau, avec un peu plus de couleur.
preset = "office"
saturation = 1.2
```

La caméra prend alors `contrast` 1.1 et `gamma` 2.4 du préréglage, et `saturation` 1.2 de votre ligne.

**Lequel l'emporte.** Les réglages du préréglage l'emportent sur les fichiers du dessous du fichier qui le nomme. Les autres lignes de ce fichier, et les fichiers du dessus, l'emportent sur le préréglage. `preset = "none"` dans votre fichier ne choisit aucun préréglage, même si le fichier de l'ordinateur en nomme un.

**Quand un préréglage manque.** Si aucun dossier ne contient le préréglage, ou si son fichier est cassé, la caméra le signale et applique vos réglages sans lui. Un préréglage fait pour un autre capteur n'est pas appliqué non plus. Un préréglage qui se casse pendant que la caméra tourne garde sa dernière version correcte.

Le paquet livre cinq styles et un préréglage d'un seul réglage :

- `natural` (Naturel) : les matrices de couleur livrées (`matrix = 1`), contraste et couleur inchangés.
- `vivid` (Vif) : `natural` avec plus de couleur (`saturation = 1.3`).
- `faithful` (Fidèle) : les matrices de couleur publiées à pleine force (`matrix = 2`).
- `contrasted` (Contrasté) : `faithful` avec des noirs plus profonds et des blancs plus clairs (`contrast = 1.15`).
- `relief` (Relief) : un rendu marqué, avec un contraste de 1,3, un gamma de 2,6, une couleur de 1,2, un léger renforcement des contours et les matrices livrées. Il règle aussi `flicker = "50"` : dans un pays en 60 Hz, ajoutez `flicker = "60"` à côté de `preset`.
- `contrast-1.15` : un contraste de 1,15, rien d'autre.

Chaque préréglage livré donne une image qui lui est propre : un test refuse celui dont les réglages sont ceux livrés, ou ceux d'un autre préréglage. Pour voir ce qu'un préréglage fait à une scène d'essai, sans caméra, rendez-en une avec l'outil (le dossier donné à `--out` ne doit pas exister) :

```
$ hyprnux-camera-stack-tool isp-render --synthetic 1 --scene chart --size 720p --preset vivid --out ~/vivid-chart
```

`--settings FILE` fait de même avec un fichier de réglages. Le rendu prend en compte l'image (`brightness`, `contrast`, `gamma`, `saturation`) et les matrices de couleur (`matrix`), et nomme les réglages qu'il ne peut pas montrer (`sharpness`, `denoise`, `flicker` et d'autres).

## Fichiers par capteur

Certaines données d'image changent d'un module de caméra à l'autre : les matrices de couleur, le lieu des blancs, la correction d'objectif, et le niveau de noir et le bruit mesurés du capteur. Elles sont dans un fichier au nom du capteur, `<capteur>.toml`, dans un dossier `sensors` à côté des fichiers `config.toml` :

| Fichier | Pour qui |
|---|---|
| `~/.config/hyprnux/camera/sensors/ov08x40.toml` | vous seul |
| `/etc/hyprnux/camera/sensors/ov08x40.toml` | tous les utilisateurs de cet ordinateur (à modifier en root) |
| `/usr/share/hyprnux/camera/sensors/ov08x40.toml` | les valeurs livrées par le paquet, chacune avec un commentaire qui l'explique. Ne le modifiez pas : une mise à jour le remplace. Copiez-y des lignes. |

Chaque réglage l'emporte seul : votre fichier, puis celui de l'ordinateur, puis le fichier livré. Le fichier livré liste tous les réglages, ceux qui ne sont pas encore mesurés en commentaire. Ses matrices de couleur s'appliquent à la force de `matrix` (voir « Image » plus bas) : avec la valeur par défaut `0`, elles ne changent rien. `ccm-2700 = []` retire une matrice. Votre propre fichier doit rester sous 4 Kio ; un fichier plus long est ignoré.

Pour l'OV08X40, Réglages a une page avancée pour cela, nommée Étalonnage du capteur, qui s'affiche tant que la caméra utilisée a ce capteur. Elle liste les valeurs utilisées par la caméra (les matrices de couleur et le point blanc par température, l'ombrage de l'objectif, le niveau de noir et le bruit du capteur) et dit, pour chacune, si le paquet la fournit, si le fichier de l'ordinateur la règle ou si c'est vous. Vous changez une valeur à la fois, et le bouton de remise à zéro de chaque section retire ses lignes de votre fichier, si bien que la caméra revient aux valeurs fournies. La page écrit votre propre fichier et garde ses autres lignes et ses commentaires. Une liste de nombres se tape sur une ligne, séparés par une virgule et une espace (`1, 0, 0, 0, 1, 0, 0, 0, 1`). Une valeur que la caméra ignorerait n'est pas enregistrée, un fichier trop long non plus.

## Défauts d'un capteur

Certaines caméras rendent mieux avec des réglages à elles. Pour un tel capteur, le paquet livre un fichier à son nom, `<capteur>.toml`, dans un dossier `sensor-defaults` à côté du `config.toml` livré :

| Fichier | Pour qui |
|---|---|
| `/usr/share/hyprnux/camera/sensor-defaults/ov02e10.toml` | les défauts livrés par le paquet pour la caméra OV02E10. Ne le modifiez pas : une mise à jour le remplace. |
| `/usr/share/hyprnux/camera/sensor-defaults/unmeasured.toml` | les défauts d'un capteur qui n'a pas de fichier à lui et sur lequel la pile n'a pas été mesurée. Ne le modifiez pas : une mise à jour le remplace. |

C'est un niveau à part, entre le fichier livré et celui de l'ordinateur. Pour chaque réglage, votre fichier l'emporte sur celui de l'ordinateur, qui l'emporte sur les défauts du capteur, qui l'emportent sur le fichier livré. Un réglage que le fichier du capteur ne cite pas vient du fichier livré. Seul le dossier livré a ce niveau : pour changer un réglage pour toutes les caméras d'un ordinateur, ou pour vous seul, écrivez-le dans votre fichier ou dans celui de l'ordinateur, qui l'emportent sur lui.

Un capteur sans fichier ici utilise les valeurs livrées, sauf si la pile n'a pas été mesurée sur lui : les capteurs sur lesquels elle l'a été sont listés dans `measured-sensors.toml`, à côté de `config.toml`. Un capteur qui n'est pas dans cette liste et n'a pas de fichier à lui lit `unmeasured.toml` comme son niveau, de même rang. Ce fichier fixe `matrix = 1` : le capteur prend la matrice de couleur générique à la force livrée, là où le `0` livré laisserait ses couleurs en l'état. Rien n'y est ajusté à une caméra. Le service de la caméra dit une fois dans son journal que ces valeurs sont en vigueur. Le paquet livre aujourd'hui un fichier pour un capteur, celui de l'OV02E10, en plus du générique. Les valeurs de l'OV02E10 ont été réglées à l'œil, sous une seule lumière, sur une seule machine : elles seront revues après une mesure.

Le fichier s'écrit comme `config.toml`. Il ne peut pas fixer ce qui est un choix du moment et non un défaut : une pose manuelle (`exposure`, `exposure-us`, `gain`, `white-balance` et `kelvin`), `min-size` (seul le relais le lit), et un `preset` autre que `"none"`. Une ligne qui en fixe un est ignorée, avec une note, et les autres lignes restent. La caméra lit le fichier au démarrage d'un flux et de nouveau avec le `config.toml` livré ; elle ne le surveille pas seul.

Les tableaux ci-dessous donnent les défauts communs, ceux du fichier livré. `hyprnux-camera-stack-tool settings --sensor ov02e10` affiche les réglages d'une caméra de ce capteur, avec le fichier d'où vient chaque valeur. Sans `--sensor`, `settings` prend la caméra que le service de la caméra sert, sauf si `--data-dir` ou `--config-dir` nomme un dossier. `--check` lit un fichier d'un dossier `sensor-defaults` comme le fait la caméra, et dit les lignes qu'il ignore. `hyprnux-camera-stack-tool sensor-file ov02e10 --defaults FICHIER` affiche les lignes d'un fichier que vous avez réglé qui diffèrent des défauts communs, comme le texte d'un tel fichier, et nomme les lignes qu'il laisse de côté. `hyprnux-camera-stack-tool sensor-file --config FICHIER --kelvin K` lit à la place un fichier de réglages et affiche la matrice de couleur que donnent ses lignes `matrix` et `mix-` pour la lumière de `K` kelvins, comme les lignes `ccm-fallback-kelvin` et `ccm-K` d'un fichier par capteur ; `red-gain` et `blue-gain` sortent en commentaires, et un préréglage nommé n'est pas appliqué. `--config` sans `--kelvin` est une erreur d'usage.

## Les réglages

Les nombres s'écrivent tels quels, avec un point (`0.5`, `1`), oui et non s'écrivent `true` et `false`, et les choix en texte entre guillemets droits (`"light"`). Les valeurs de `flicker` sont aussi du texte : `flicker = "50"`, avec les guillemets. Les noms restent en anglais.

### Image

| Réglage | Valeurs | Défaut | Effet |
|---|---|---|---|
| `preset` | `"none"` ou le nom d'un préréglage | `"none"` | Choisit un préréglage : voir « Préréglages » plus haut. |
| `brightness` | −2 à 2 | `0.75` | Plus clair ou plus sombre, en EV : `1` double la lumière, `-1` la divise par deux. `0` donne l'exposition mesurée telle quelle ; `0.75` est le rendu livré. `exposure-bias` est un autre nom de ce réglage ; quand un fichier règle les deux, `brightness` l'emporte. |
| `contrast` | 0 à 2 | `1` | Au-dessus de 1 : noirs plus profonds et blancs plus clairs. En dessous : plus plat. |
| `gamma` | 0.1 à 10 | `2.2` | Au-dessus de 2.2 : ombres et tons moyens plus clairs. Le noir et le blanc restent. |
| `saturation` | 0 à 4 | `1` | Plus ou moins de couleur. `0` donne du noir et blanc. |
| `vibrance` | −1 à 2 | `0` | Avive les couleurs ternes et épargne les couleurs vives ; sous 0, les ternit. Les gris restent gris. `0` ne change rien. Avec `"balanced"` seulement. |
| `matrix` | 0 à 2 | `0` | La force des matrices de couleur du capteur : `0` aucune, `1` celles livrées, `2` celles publiées. Un capteur sans matrice propre prend une matrice générique à cette force. Un capteur non mesuré et sans fichier de défauts à lui part à `1`. |
| `hue` | −180 à 180 | `0` | Fait tourner toutes les couleurs, en degrés ; les gris restent gris. |

**La matrice générique.** Un capteur dont le fichier ne contient aucune matrice de couleur ignorait `matrix`. Il prend désormais une matrice générique, la même pour tous les capteurs dans ce cas, à la force de `matrix`. Elle vient des matrices publiées d'un autre module (Armin Felder, libcamera patchwork 28297, CC0-1.0) ; elle n'est pas ajustée à votre caméra. Un préréglage qui dose la matrice (`natural`, `faithful`, `relief`) change donc maintenant l'image sur un capteur sans données de couleur, où il ne changeait rien avant. Avec `matrix = 0`, rien ne change. Un capteur sur lequel la pile n'a pas été mesurée et qui n'a pas de fichier de défauts à lui part avec `matrix = 1` (voir « Défauts d'un capteur » plus haut), sauf si vous réglez `matrix` vous-même.

**Couleur libre.** `red-gain` et `blue-gain` multiplient le rouge et le bleu que donne la balance des blancs, et gardent la luminosité d'un gris. Les six réglages `mix-` mélangent les couleurs de l'image : `mix-xy` est la part de la couleur `y` ajoutée à la couleur `x` (la première lettre est la ligne, la seconde la colonne). La diagonale suit, de sorte que chaque ligne fasse toujours 1 et que les gris restent gris : `mix-rg = 0.1` ajoute un dixième du vert au rouge et laisse neuf dixièmes du rouge propre. Quand tous les mélanges valent `0`, il n'y a aucun mélange. Les mélanges s'appliquent après la matrice du capteur, et `hue` après les mélanges.

### Traitement

| Réglage | Valeurs | Défaut | Effet |
|---|---|---|---|
| `treatment` | `"light"`, `"balanced"` | `"balanced"` | `"light"` : le moins d'énergie, avec les étapes du traitement léger sur tout flux NV12 jusqu'à 1080p (le profil économique, plus bas). Un flux au-delà de 1080p ou dans un autre format passe par le traitement complet, avec tous les réglages. `"balanced"` : moins de bruit, toujours peu d'énergie. Les réglages marqués « Avec `"balanced"` seulement » ne changent rien avec `"light"`, sauf sur un flux au-delà de 1080p ou dans un autre format que NV12. Un gain élevé relève `detail` avec `"light"`, voir plus bas. |
| `detail` | `"auto"`, `"smooth"`, `"natural"`, `"sharp"` | `"auto"` | `"smooth"` : moins de bruit, un peu moins de détail fin. `"sharp"` : contours plus nets, plus de bruit. `"auto"` : `"natural"` avec `"light"`, `"smooth"` avec `"balanced"`. Avec `"light"` seulement : `"balanced"` a ses propres réglages de bruit plus bas. Avec `"light"`, un gain élevé relève votre choix sans jamais l'abaisser. Dès un gain de 4, `"sharp"` devient `"natural"`, et dès un gain de 8 tout choix devient `"smooth"`. Il revient quand le gain passe sous 3,2 et 6,4, quelques images plus tard. |
| `temporal` | `true`, `false` | `true` | Réduit le bruit dans le temps sur les zones fixes. Un mouvement lent et peu contrasté peut laisser une légère traîne. |
| `temporal-strength` | 0.25 à 2 | `1` | La force de `temporal` : plus haut, les zones fixes sont plus lisses et les traînes plus longues ; plus bas, le mouvement est suivi plus vite, avec plus de bruit. Avec `"balanced"` seulement. Quand le gain monte au-dessus de 2, la caméra la relève jusqu'à la moitié de sa valeur (jamais au-dessus de 2) tant que `temporal` est actif. |
| `denoise` | 0 à 2 | `1` | La réduction du bruit dans chaque image. `0` la coupe. `true` est lu comme 1 et `false` comme 0. Avec `"balanced"` seulement. Quand le gain monte au-dessus de 2, la caméra lisse davantage, jusqu'au gain le plus haut du capteur. À `1`, une image prise à un gain de 2 ou moins reste telle qu'avant. Au-dessus de `1`, elle lisse davantage à tout gain (sa force ne grandit plus au-delà de `1.5`). |
| `sharpness` | 0 à 4 | `0` | Rend les contours plus nets ; les détails les plus fins, sous le bruit, restent tels quels. `0` le coupe. Avec `"balanced"` seulement. |
| `reduction` | `"auto"`, `"block4"`, `"footprint"`, `"demosaic-area"`, `"demosaic-cubic"` | `"auto"` | Comment une image plus petite est faite à partir des pixels du capteur. `"auto"` choisit la meilleure méthode pour chaque taille ; une autre valeur est prise là où la taille le permet, sinon le choix de `"auto"`, avec une note. Avec `"balanced"` seulement. |
| `site-pattern` | `true`, `false` | `true` | Corrige le motif fin 4×4 du capteur. Avec `"balanced"` seulement, le profil économique le corrige toujours. |

### Lumière et exposition

| Réglage | Valeurs | Défaut | Effet |
|---|---|---|---|
| `flicker` | `"auto"`, `"50"`, `"60"`, `"off"` | `"auto"` | Retire le scintillement des lampes du secteur. `"auto"` le détecte ; `"60"` pour l'Amérique du Nord et les autres pays en 60 Hz. |
| `slow-in-dark` | `true`, `false` | `true` | Dans le noir, jusqu'à 1/15 s par image : moins de bruit, mais ce qui bouge est plus flou. |
| `exposure` | `"auto"`, `"lock"`, `"manual"` | `"auto"` | `"lock"` garde l'exposition du moment. `"manual"` utilise `exposure-us` et `gain`. |
| `exposure-us` | 1 à 1000000, un nombre entier | `10000` | Le temps d'exposition en microsecondes, avec `"manual"` seulement. |
| `gain` | 1 à 64 | `1` | Le gain du capteur, avec `"manual"` seulement. |
| `digital-gain` | `"sensor"`, `"unity"`, `"2x"`, `"4x"` | `"sensor"` | Le gain numérique du capteur : `"sensor"` tel que le pilote le règle, `"unity"` aucun (le gain analogique prend le relais), `"2x"` et `"4x"` deux et quatre fois l'unité, ramenés à ce que le capteur permet (sur l'OV02E10, les codes 512 et 1020). |
| `highlights` | 0.1 à 10, ou `"off"` | `0.5` | La part de l'image, en pour cent, qui peut brûler avant que l'exposition baisse. `"off"` la laisse brûler. |
| `even-light` | `"off"`, `"mild"`, `"strong"` | `"mild"` | Zones claires et sombres ensemble. `"mild"` baisse un peu l'exposition quand les hautes lumières brûlent et éclaircit les ombres ; `"strong"` empêche aussi les blancs de brûler. |
| `white-balance` | `"auto"`, `"lock"`, `"manual"` | `"auto"` | `"lock"` garde le blanc du moment. `"manual"` utilise `kelvin`. |
| `kelvin` | 2800 à 6500, un nombre entier | `5000` | La couleur de la lumière avec `"manual"` : bas pour une lumière chaude, haut pour la lumière du jour. Sur une caméra sans calibration des couleurs, `"manual"` part du blanc que la caméra a estimé et le déplace selon une pente générique : la couleur est proche, pas exacte. |
| `temperature` | −1 à 1 | `0` | Plus froid (sous 0) ou plus chaud (au-dessus de 0) que la balance des blancs. |
| `tint` | −1 à 1 | `0` | Plus vert (sous 0) ou plus magenta (au-dessus de 0). |
| `red-gain` | 0,5 à 2 | `1` | Plus ou moins de rouge que ne donne la balance des blancs. `1` ne change rien. |
| `blue-gain` | 0,5 à 2 | `1` | Plus ou moins de bleu que ne donne la balance des blancs. `1` ne change rien. |
| `mix-rg` | −0,5 à 0,5 | `0` | La part de vert ajoutée au rouge de l'image. `0` ne change rien. |
| `mix-rb` | −0,5 à 0,5 | `0` | La part de bleu ajoutée au rouge de l'image. |
| `mix-gr` | −0,5 à 0,5 | `0` | La part de rouge ajoutée au vert de l'image. |
| `mix-gb` | −0,5 à 0,5 | `0` | La part de bleu ajoutée au vert de l'image. |
| `mix-br` | −0,5 à 0,5 | `0` | La part de rouge ajoutée au bleu de l'image. |
| `mix-bg` | −0,5 à 0,5 | `0` | La part de vert ajoutée au bleu de l'image. |
| `awb-clip` | `true`, `false` | `true` | La balance des blancs ignore les zones brûlées. |

### Tailles

| Réglage | Valeurs | Défaut | Effet |
|---|---|---|---|
| `min-size` | `"off"`, ou une taille entre guillemets de `"320x240"` à `"1920x1080"` | `"1280x720"` | La plus petite taille d'image proposée aux applications. Avec `"1280x720"`, un navigateur ne prend plus 640x480. `"off"` propose toutes les tailles. Un préréglage ne peut pas le régler. |

**Tailles et cadences proposées.** Une application qui ne demande aucune taille reçoit la plus petite taille proposée d'au moins 1280x720 : 1280x720, ou 1920x1080 avec `min-size = "1920x1080"`. Une caméra dont toutes les tailles sont sous `min-size` les propose toutes. Une application qui fixe un nombre entier d'images par seconde (28 pour les 200/7 de l'OV08X40, comme le fait un navigateur) reçoit la cadence réelle du capteur, et l'horodatage de chaque image la porte.

**Les tailles dans l'aperçu.** L'aperçu liste les tailles que la caméra propose aux applications : `min-size` en coupe donc aussi la liste. Avec la valeur par défaut `"1280x720"`, l'OV08X40 propose 6 de ses 12 tailles : 3852x2176, 3840x2160, 1920x1080, 1440x1080, 1280x960 et 1280x720. Les six plus petites (1024x768, 960x540, 854x480, 640x480, 640x360 et 320x240) apparaissent avec `min-size = "off"` ou un minimum plus bas. L'aperçu s'ouvre en 1920x1080 (à la taille tenue quand une autre application tient la caméra) et dessine une taille en pixels natifs quand elle tient dans l'écran. L'image pleine, 3852x2176, est plus large qu'un écran de 3840 pixels : la fenêtre dit qu'elle est réduite (d'environ 0,3 % sur un écran 3840x2400), et **Pixels natifs** la montre en entier, avec des barres de défilement. Tant qu'une autre application tient la caméra à une taille, c'est la seule taille que l'aperçu peut diffuser.

**Quand un changement s'applique.** Un changement enregistré atteint la caméra en marche en quelques images, sans la redémarrer : dans `config.toml`, dans un préréglage comme dans un fichier par capteur. La plupart des réglages agissent dès l'image suivante. `treatment`, `detail`, `temporal` et `reduction`, et dans un fichier par capteur `black-level` et les valeurs `noise-` et `quad-`, changent la façon dont l'image est construite : la caméra construit le nouveau traitement à côté de celui qui tourne et passe de l'un à l'autre entre deux images, avec une ligne dans le journal ; si la construction échoue, celui qui tourne reste. `min-size` change les tailles que la caméra propose : tout de suite quand aucune application n'utilise la caméra, sinon dès que la dernière la ferme, jamais pendant un flux.

**Le traitement léger.** Avec `treatment = "light"`, la caméra fait tourner son traitement le plus léger, pour les images en 1280x720 et 1920x1080 ; tout autre flux NV12 (une autre taille, un autre capteur, ou un `black-level` par capteur autre que 64) passe par le profil économique, avec une note. Ce profil est le traitement complet avec les étapes du traitement léger, c'est-à-dire la réduction du bruit dans le temps (`temporal`, à sa force simple), ni lissage ni netteté sauf si `detail` en demande un (`"smooth"` ou `"sharp"`), pas de vibrance, la `reduction` automatique, et le motif du capteur toujours corrigé. Au-delà de 1080p (l'image pleine du capteur, 3852x2176, et sa réduction en 3840x2160), et pour un flux dans un autre format que NV12, `"balanced"` s'applique toujours, avec tous les réglages. Le traitement léger et le profil économique appliquent tous les réglages sauf ceux marqués « Avec `"balanced"` seulement », et `detail` choisit leur seule étape de lissage ou de netteté. Quand le gain monte, ils relèvent cette étape (voir `detail`), si bien que l'image d'une pièce sombre est plus lisse et un peu moins nette. `"balanced"` lisse davantage de lui-même quand le gain monte (voir `denoise` et `temporal-strength`). La page Caméra montre aussi avec `"light"` les réglages marqués « Avec `"balanced"` seulement », car elle ne connaît pas le flux, et ne montre `detail` qu'avec `"light"`.

**Exposition manuelle.** Le capteur a des limites. Le plus long `exposure-us` est d'environ 66 ms, le temps d'une image à 15 par seconde, et un temps plus long sort des limites. Si `exposure-us` ou `gain` en sort, la caméra prend l'exposition du fichier du dessous, à défaut `"auto"`, et le signale (voir « Erreurs » plus bas).

Le fichier peut aussi contenir des réglages de l'autre pile caméra de Hyprnux, comme `look`. Cette caméra les ignore.

## Exemples

**Tout l'ordinateur un peu plus clair.** Lancez `sudoedit /etc/hyprnux/camera/config.toml` et écrivez :

```toml
# Un demi-cran au-dessus du 0.75 livré, pour tous les utilisateurs.
brightness = 1.25
```

Chaque utilisateur a une image plus claire d'un demi-cran que le rendu livré, sauf si son propre fichier règle `brightness`.

**Un utilisateur choisit le traitement économie.** Dans `~/.config/hyprnux/camera/config.toml` :

```toml
# Le moins d'énergie : le traitement léger.
treatment = "light"
```

**Les lampes scintillent dans un pays en 60 Hz.** Pour tout l'ordinateur, dans `/etc/hyprnux/camera/config.toml` :

```toml
# Secteur en 60 Hz ici : les guillemets sont nécessaires.
flicker = "60"
```

## Voir ce qui est en vigueur

La commande `settings` affiche chaque réglage avec sa valeur telle que vous l'écririez et le fichier d'où elle vient. Ici, le fichier de l'ordinateur règle `brightness` et `flicker`, et celui de l'utilisateur règle `treatment` et `saturation` :

```text
$ hyprnux-camera-stack-tool settings
key                value       from
preset             "none"      built in
treatment          "light"     ~/.config/hyprnux/camera/config.toml
detail             "auto"      /usr/share/hyprnux/camera/config.toml (natural, from treatment light)
temporal           true        /usr/share/hyprnux/camera/config.toml
temporal-strength  1           /usr/share/hyprnux/camera/config.toml
denoise            1           /usr/share/hyprnux/camera/config.toml
sharpness          0           /usr/share/hyprnux/camera/config.toml
reduction          "auto"      /usr/share/hyprnux/camera/config.toml
brightness         1.25        /etc/hyprnux/camera/config.toml
contrast           1           /usr/share/hyprnux/camera/config.toml
gamma              2.2         /usr/share/hyprnux/camera/config.toml
saturation         1.2         ~/.config/hyprnux/camera/config.toml
vibrance           0           /usr/share/hyprnux/camera/config.toml
matrix             0           built in
hue                0           /usr/share/hyprnux/camera/config.toml
highlights         0.5         /usr/share/hyprnux/camera/config.toml
even-light         "mild"      /usr/share/hyprnux/camera/config.toml
site-pattern       true        /usr/share/hyprnux/camera/config.toml
exposure           "auto"      /usr/share/hyprnux/camera/config.toml
exposure-us        10000       /usr/share/hyprnux/camera/config.toml (read with manual only)
gain               1           /usr/share/hyprnux/camera/config.toml (read with manual only)
digital-gain       "sensor"    /usr/share/hyprnux/camera/config.toml
white-balance      "auto"      /usr/share/hyprnux/camera/config.toml
kelvin             5000        /usr/share/hyprnux/camera/config.toml (read with manual only)
temperature        0           /usr/share/hyprnux/camera/config.toml
tint               0           /usr/share/hyprnux/camera/config.toml
red-gain           1           /usr/share/hyprnux/camera/config.toml
blue-gain          1           /usr/share/hyprnux/camera/config.toml
mix-rg             0           /usr/share/hyprnux/camera/config.toml
mix-rb             0           /usr/share/hyprnux/camera/config.toml
mix-gr             0           /usr/share/hyprnux/camera/config.toml
mix-gb             0           /usr/share/hyprnux/camera/config.toml
mix-br             0           /usr/share/hyprnux/camera/config.toml
mix-bg             0           /usr/share/hyprnux/camera/config.toml
awb-clip           true        /usr/share/hyprnux/camera/config.toml
flicker            "60"        /etc/hyprnux/camera/config.toml
slow-in-dark       true        /usr/share/hyprnux/camera/config.toml
min-size           "1280x720"  /usr/share/hyprnux/camera/config.toml

ignored:
  ~/.config/hyprnux/camera/config.toml:4: unknown key "contrst", ignored
used by the libcamera stack only:
  ~/.config/hyprnux/camera/config.toml:5: "look"

A change reaches a running camera within a few images; min-size waits until no application uses the camera.
```

Les lignes sous `ignored:` sont les lignes de vos fichiers que la caméra n'utilise pas, avec leur numéro de ligne et la raison. Les lignes sous `used by the libcamera stack only:` sont des réglages de l'autre pile caméra : elles sont normales dans un fichier partagé. Ajoutez `--json` pour un script.

Pour vérifier un fichier avant de compter dessus, donnez-le à `--check`. La commande affiche une ligne par réglage, avec son numéro de ligne. Un fichier d'un dossier `presets` est vérifié comme un préréglage, où `label`, `label-fr` et `sensor` sont de bons réglages :

```text
$ hyprnux-camera-stack-tool settings --check ~/.config/hyprnux/camera/config.toml
2  treatment      ok
3  brightness     ignored: 3 is not a number from -2 to 2
4  contrst        ignored: unknown key
5  flicker        ignored: 60 is not "auto", "50", "60" or "off" (a number, where text in quotes is expected)
```

Un fichier qui n'est pas du TOML valide donne une seule ligne et aucun réglage :

```text
$ hyprnux-camera-stack-tool settings --check ~/.config/hyprnux/camera/config.toml
~/.config/hyprnux/camera/config.toml: not valid TOML at line 2, column 13: string values must be quoted, expected literal string; the file is ignored, its last good version stays
```

Un fichier `.toml` d'un dossier `sensors` est vérifié comme un fichier par capteur. Un bon fichier donne une seule ligne ; une erreur donne son numéro de ligne et la raison :

```text
$ hyprnux-camera-stack-tool settings --check /usr/share/hyprnux/camera/sensors/ov08x40.toml
/usr/share/hyprnux/camera/sensors/ov08x40.toml: every key is good (a per-sensor file)
```

Aucune des deux commandes ne démarre la caméra. `--check` se termine avec le code 0 quand tous les réglages sont bons, 1 quand l'un d'eux a été ignoré, 65 quand le fichier n'est pas du TOML valide, et 66 quand il ne peut pas être lu. Les messages restent en anglais.

## Erreurs

Une erreur n'arrête jamais la caméra.

- **Un nom mal écrit** (`contrst = 1`) : cette ligne est ignorée. Le reste du fichier fonctionne.
- **Une valeur fausse** (`brightness = 3`, `temporal = "yes"`, `flicker = 60` sans les guillemets) : ce réglage est ignoré dans ce fichier, et la valeur du fichier du dessous s'applique.
- **Une ancienne forme oui/non** (`sharpness = true`) : lue comme `1`, et `false` comme `0`, avec une note qui demande un nombre. `denoise = true` et `denoise = false` sont lus comme `1` et `0` sans note.
- **Une section ou un nom avec un point** (`[camera]`, `look.style = "p1"`) : ignorés, avec les réglages placés sous la section. Écrivez les noms seuls.
- **Un fichier cassé** : du texte sans guillemets (`treatment = light`), un guillemet en moins, un nom écrit deux fois, un fichier à moitié enregistré. Tout le fichier est ignoré, et le message donne la ligne et la colonne. Si la caméra tourne, elle garde la dernière version correcte de ce fichier jusqu'à ce que vous le corrigiez.

Chaque erreur est notée une fois dans le journal, avec le fichier et la ligne : `journalctl --user -u hyprnux-camera-stack-relay` pour votre propre fichier, `journalctl -u hyprnux-camera-stack` pour les fichiers de l'ordinateur. La commande `settings` ci-dessus montre la même chose.
