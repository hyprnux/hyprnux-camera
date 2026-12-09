---
title: Caméra intégrée (Intel IPU6)
description: "Ce que Hyprnux installe pour que la caméra Intel IPU6 d'un portable marche dans les navigateurs et les appels vidéo : la pile caméra Hyprnux sur l'OV08X40, libcamera sur les autres, et pourquoi le témoin peut rester éteint."
audience: user
---

# Caméra intégrée (Intel IPU6)

Beaucoup de portables Intel ont une caméra que Linux ne sait pas utiliser seul. Hyprnux la prépare pour vous, pour qu'elle marche dans votre navigateur et vos appels vidéo.

Ce que vous faites vous-même se passe dans les Réglages : vérifier que la caméra marche, choisir l'allure de l'image et, sur certains portables, activer la reconnaissance faciale. Une simple webcam USB n'a besoin de rien de cette page.

## Utiliser la caméra dans les Réglages

Pour vérifier que la caméra marche, ouvrez la page **Caméra** des Réglages et appuyez sur « Ouvrir l'aperçu » : la caméra s'allume et une fenêtre montre l'image.

Pour changer l'allure de l'image, choisissez un « Préréglage » dans la section « Image » : « Aucun », « Relief », « Naturel », « Vif », « Fidèle », « Contrasté » ou « Contraste 1,15 ». Les curseurs « Luminosité », « Contraste » et « Couleurs » juste dessous vont plus loin, et un curseur que vous bougez passe avant le préréglage.

Les autres sections de la page, comme « Lumière », « Exposition » et « Balance des blancs », contiennent des réglages plus fins.

Dans votre navigateur et dans les appels vidéo, choisissez la caméra nommée **Hyprnux Camera** ; sur les autres portables, elle garde le nom que lui donne le portable, comme **Built-in Front Camera**. Si votre navigateur était ouvert pendant la préparation de la caméra, redémarrez-le.

Le petit témoin à côté de la caméra devrait s'allumer pendant que la caméra filme et s'éteindre après. Un point vert de caméra apparaît aussi dans l'indicateur de confidentialité de la barre tant qu'une app utilise la caméra.

## Utiliser la reconnaissance faciale dans les Réglages

Sur un portable avec une caméra infrarouge, Hyprnux installe la reconnaissance faciale et la laisse désactivée : c'est votre choix. Une fois installée, les Réglages ont une page **Visage**.

Pour l'activer, ouvrez la page **Visage** des Réglages et activez « Reconnaissance faciale ».

Pour ajouter votre visage, appuyez sur « Ajouter un visage », placez-vous face à l'écran et tournez lentement la tête comme les Réglages le demandent.

Activez ensuite « Déverrouiller l'écran » pour regarder l'écran au lieu de taper le mot de passe. Le mot de passe reste toujours valable.

Pour retirer un visage, appuyez sur le bouton corbeille à côté de lui dans la liste « Visages » et confirmez avec « Supprimer ». Pour désactiver la reconnaissance faciale, désactivez « Reconnaissance faciale ».

## Pour les administrateurs

Cette partie s'adresse aux administrateurs, et à celles et ceux qui préparent la caméra à la main : elle contient toutes les commandes.

Beaucoup de portables Intel ont une caméra sur une unité d'image Intel IPU6. Linux voit le capteur mais ne donne seul aucune image utilisable. Hyprnux installe ce qui fait marcher la caméra dans votre navigateur et vos appels vidéo, et ce qu'il installe dépend du capteur :

- **Un capteur OmniVision OV08X40 derrière une petite puce pont d'Intel, le CVS :** la pile caméra Hyprnux, un service caméra à nous.
- **Toute autre caméra IPU6 :** libcamera, une bibliothèque de caméra, dans une copie avec les corrections de Hyprnux.

Votre portable a l'OV08X40 derrière le CVS si `lsusb` liste la puce pont sous `06cb:0701` et si le pilote `ov08x40` est chargé (`lsmod | grep ov08x40` affiche une ligne). Une simple webcam USB n'a besoin de rien de cette page.

### Ce que Hyprnux installe

#### Sur l'OV08X40 derrière le CVS

| Paquet | Ce qu'il fait |
|--------|---------------|
| `hyprnux-camera-stack` | La pile caméra Hyprnux. Un service lit le capteur et traite l'image sur la carte graphique Intel ; un second, pour chaque utilisateur, montre la caméra dans PipeWire sous le nom **Hyprnux Camera**. Elle dit aussi à WirePlumber, qui gère les périphériques de PipeWire, de ne pas chercher de caméra libcamera : la caméra n'apparaît qu'une fois |
| `hyprnux-camera-dkms` | Des copies corrigées de deux pilotes, reconstruites par DKMS pour chaque nouveau noyau 7.3. Le pilote du capteur, `ov08x40`, n'offre plus un petit mode d'image qui donne une image doublée et bruitée derrière la puce pont : chaque taille vient alors de l'image complète 3856x2176. Le pilote de la puce pont, `intel_cvs`, laisse la puce piloter le témoin de la caméra, voir [Le témoin de la caméra](#le-témoin-de-la-caméra) |
| `hyprnux-camera-tuning` | Les réglages que partagent tous les portables IPU6 : les réglages des navigateurs ci-dessous, une règle qui cache les entrées brutes de l'IPU6, et une règle qui ne laisse que le système parler directement aux puces de la caméra (par leur bus I2C) |
| `hyprnux-camera-relay` | Une seconde **Hyprnux Camera**, une caméra virtuelle pour les apps qui ouvrent elles-mêmes le périphérique de la caméra, comme Discord et guvcview. Elle ne filme que lorsqu'une app l'utilise. Voir [Les apps qui lisent le périphérique de la caméra](#les-apps-qui-lisent-le-périphérique-de-la-caméra) |

Une installation Hyprnux le fait seule : les [droplets matériels](#les-droplets-matériels) installent ces paquets aux premiers démarrages. Pour les installer à la main, par exemple sur une Arch installée par vos soins, [ajoutez d'abord le dépôt Hyprnux](https://docs.hyprnux.org/fr/guides/install/#ajouter-le-dépôt-hyprnux), puis mettez tout le système à jour, car une mise à jour partielle n'est pas prise en charge, puis installez :

```bash
sudo pacman -Syu
sudo pacman -S hyprnux-camera-stack hyprnux-camera-dkms hyprnux-camera-relay
```

pacman ajoute `hyprnux-camera-tuning` et `linux-headers` avec eux. Sur un autre noyau que le `linux` d'Arch, installez aussi les en-têtes de ce noyau, par exemple `linux-zen-headers`. Si le portable utilisait libcamera avant, retirez-la aussi : voir [Retirer libcamera](#retirer-libcamera).

Puis redémarrez l'ordinateur. Le redémarrage est nécessaire : les pilotes se chargent au démarrage, et le périphérique de la caméra virtuelle aussi. La caméra apparaît sous le nom **Hyprnux Camera** dans toute app qui prend la caméra par PipeWire, le service qui transporte le son et la vidéo entre les apps. Ses réglages, et comment les changer dans `~/.config/hyprnux/camera/config.toml`, sont dans `/usr/share/doc/hyprnux-camera-stack/config.fr.md`. La page **Caméra** des Réglages change ces mêmes réglages.

Les deux pilotes corrigés ne sont construits que pour les noyaux 7.3. Sur un noyau d'une autre série, DKMS ne construit rien et les pilotes du noyau se chargent, avec le témoin éteint, jusqu'à ce que Hyprnux mette `hyprnux-camera-dkms` à jour pour cette série ou que les en-têtes soient installés. Le noyau de repli de l'image d'installation, `linux-lts`, n'a ni en-têtes ni pilotes corrigés non plus : la caméra, et surtout la caméra infrarouge, est pour le noyau `linux` 7.3. Quand aucun noyau installé n'est de la série 7.3, `hyprnux-camera-dkms` et `hyprnux-camera-ir-dkms` le disent à chaque installation et mise à jour.

Avec Secure Boot actif, le noyau peut refuser ces pilotes DKMS : ils sont signés avec une clé que rien n'enregistre. Gardez Secure Boot désactivé pour l'instant, voir [Secure Boot](https://docs.hyprnux.org/fr/guides/secure-boot/).

#### Sur les autres portables IPU6

| Paquet | Ce qu'il fait |
|--------|---------------|
| `hyprnux-camera` | La bibliothèque de la caméra, libcamera, avec les corrections de Hyprnux pour le traitement de l'image sur la carte graphique Intel : des images moins bruitées aux petites tailles, prises au centre du capteur. Voir [Pourquoi Hyprnux fournit sa propre libcamera](#pourquoi-hyprnux-fournit-sa-propre-libcamera) |
| `pipewire-libcamera` | Le module PipeWire d'Arch qui montre les caméras de libcamera dans PipeWire |
| `hyprnux-camera-tuning` | Les mêmes réglages partagés que ci-dessus |

Installez-les avec :

```bash
sudo pacman -S hyprnux-camera-tuning hyprnux-camera pipewire-libcamera
```

pacman propose de retirer la bibliothèque de la caméra d'Arch (`libcamera`, `libcamera-ipa`, `libcamera-tools`, et `gst-plugin-libcamera` s'il est installé) : répondez oui à chaque fois. Avec `--noconfirm`, la réponse est non et l'installation s'arrête. Puis redémarrez l'ordinateur. La caméra apparaît sous le nom que lui donne libcamera, comme **Built-in Front Camera**.

### Les droplets matériels

Un droplet matériel est un petit fichier qui dit à Hyprnux quel matériel a besoin de quels paquets. Trois droplets choisissent les paquets ci-dessus, et deux autres servent la caméra infrarouge :

| Droplet | Sur quels portables | Ce qu'il demande |
|---------|---------------------|------------------|
| `camera-ipu6` | Tout portable IPU6 | `hyprnux-camera-tuning` |
| `camera-ov08x40-cvs` | Les portables qui ont les trois pièces ci-dessous | `hyprnux-camera-dkms`, `hyprnux-camera-stack` et `hyprnux-camera-relay` |
| `camera-ipu6-libcamera` | Tout autre portable IPU6 | `hyprnux-camera` et `pipewire-libcamera` |
| `camera-hm1092-ir` | Les portables IPU6 avec le capteur infrarouge HM1092 (ACPI `HIMX1092`), sur un noyau 7.3 ou plus récent | `hyprnux-camera-ir-dkms`, le pilote du capteur infrarouge |
| `face-ipu6-hm1092` | Les mêmes portables | `hyprnux-gaze` et `hyprnux-gaze-profile-ipu6-hm1092`, pour l'authentification par le visage |

| Pièce | Son identifiant |
|------|--------|
| L'unité de traitement d'image | PCI `8086:7d19` |
| Le capteur de la caméra | ACPI `OVTI08F4` |
| La puce pont devant le capteur | ACPI `INTC10E0` (USB `06cb:0701`) |

Sur un portable qui a les trois pièces, `camera-ov08x40-cvs` laisse `camera-ipu6-libcamera` de côté : libcamera n'y est jamais installée. Un portable qui a le même capteur sans puce pont reçoit libcamera : là, le pilote corrigé du capteur retirerait une taille d'image qui marche, et la pile caméra ne connaît pas ce portable.

Les droplets ne changent rien d'autre. Ils installent leurs paquets ; ils n'écrivent aucun fichier de réglage à eux et ne lancent aucun programme. Ce que change chaque paquet est dans [Ce que Hyprnux installe](#ce-que-hyprnux-installe).

Une fois leurs paquets installés, `camera-ov08x40-cvs` et `camera-hm1092-ir` vérifient que DKMS a construit leurs pilotes pour chaque noyau 7.3 installé. Ce qui se passe quand il ne l'a pas fait dépend de la raison :

- **Un noyau 7.3 est installé, mais un pilote manque** (ses en-têtes ne sont pas installés, ou la construction a échoué) : le droplet échoue avec un message qui nomme le pilote, le noyau et quoi faire. Ses paquets sont retirés et il n'est pas marqué comme appliqué : le prochain `hyprnux-droplet install` l'essaie de nouveau, trois fois au plus aux premiers démarrages. Les droplets qui en ont besoin, l'authentification par le visage comprise, ne sont pas appliqués non plus.
- **Aucun noyau de série 7.3 n'est installé** (un noyau 7.4 seulement, par exemple) : les trois droplets (`camera-ov08x40-cvs`, `camera-hm1092-ir`, `face-ipu6-hm1092`) n'installent rien et se terminent par le code de sortie 20, « sans objet » : les premiers démarrages ne comptent aucun essai et n'essaient plus. Le droplet de la caméra couleur n'est pas non plus appliqué sans ses pilotes : avec les pilotes du noyau la caméra marcherait, mais témoin éteint, et une caméra qui filme sans témoin n'est pas acceptable. Il est appliqué en entier dès qu'un noyau 7.3 est installé.

#### La caméra infrarouge et l'authentification par le visage

Certains portables IPU6 ont aussi une caméra infrarouge, avec un capteur Himax HM1092. Linux 7.3 n'a pas de pilote pour elle : `camera-hm1092-ir` en installe un, reconstruit par DKMS pour chaque noyau 7.3. L'authentification par le visage lit cette caméra.

`face-ipu6-hm1092` installe l'authentification par le visage sur les mêmes portables : Gaze, et ses réglages pour cette caméra. C'est un droplet à part, pour que le pilote infrarouge n'attende jamais Gaze, et pour que vous puissiez désactiver l'authentification par le visage en gardant le pilote. Il ne l'active pas : elle reste désactivée tant que vous ne l'activez pas. L'authentification par le visage est votre choix. Pour l'activer, ouvrez la page **Visage** des Réglages et activez « Reconnaissance faciale » ; vous y ajoutez ensuite votre visage et vous y activez « Déverrouiller l'écran ». Sans l'application Réglages, la reconnaissance faciale reste désactivée. Le mot de passe reste toujours valable. Les étapes, et comment le retirer, sont dans le [Droplet du visage](https://github.com/hyprnux/hyprnux-droplet/blob/main/droplets/face-ipu6-hm1092/README.md).

Pour l'installer à la main, avec le [dépôt Hyprnux ajouté](https://docs.hyprnux.org/fr/guides/install/#ajouter-le-dépôt-hyprnux), après `sudo pacman -Syu`, avec un noyau 7.3 (le pilote n'existe pour aucun autre) :

```bash
sudo pacman -S hyprnux-camera-ir-dkms hyprnux-gaze hyprnux-gaze-profile-ipu6-hm1092
```

Redémarrez l'ordinateur, puis activez « Reconnaissance faciale » dans la page **Visage** des Réglages et ajoutez votre visage. `hyprnux-camera-ir-dkms` apporte les en-têtes avec lui.

Sur une installation Hyprnux, les droplets matériels sont appliqués seuls aux premiers démarrages, une fois l'assistant de premier démarrage terminé : un service met le système à jour, puis applique chaque droplet qui correspond au portable. Un ordinateur qui n'est pas passé par l'assistant (une Arch installée par vos soins) ne lance jamais ce service : un administrateur applique les droplets avec `sudo hyprnux-droplet install`, une fois le [dépôt Hyprnux ajouté](https://docs.hyprnux.org/fr/guides/install/#ajouter-le-dépôt-hyprnux) et après `sudo pacman -Syu`, puis redémarre. Un `install` simple continue après un droplet qui échoue : les droplets suivants sont quand même appliqués, un droplet qui a besoin du droplet en échec est sauté et nommé dans la sortie, et le code de sortie est 20 seulement si chaque droplet en échec est sans noyau de série 7.3 (voir plus haut), 1 sinon. Appliquez un droplet seul avec `sudo hyprnux-droplet install --only <nom>`. Redémarrez l'ordinateur une fois les droplets appliqués : les pilotes et la caméra virtuelle se chargent au démarrage.

Un droplet déjà appliqué dans une autre version que celle que le système livre est amené à la version livrée (une mise à niveau, ou un retour à elle quand la version livrée est plus ancienne) : le prochain `sudo hyprnux-droplet install` ou `upgrade` le fait, et le service de premier démarrage aussi tant que son marqueur `firstboot-done` n'est pas posé. Un ordinateur dont le marqueur est déjà posé ne le reçoit pas tout seul : lancez `sudo hyprnux-droplet upgrade` (ou `install`), puis redémarrez l'ordinateur. Un portable qui a appliqué `camera-ov08x40-cvs` en version 2 (avant que la pile caméra et la caméra virtuelle y soient), ou en version 6 sans noyau 7.3 (appliqué alors sans les pilotes, témoin éteint), passe par là ; sans noyau 7.3 installé, le passage s'arrête avant pacman (sortie 20) et le portable garde ce qu'il a jusqu'à ce qu'il y en ait un. À la main, en administrateur, le même passage est :

```bash
sudo hyprnux-droplet disable camera-ov08x40-cvs
sudo hyprnux-droplet install --only camera-ov08x40-cvs
```

puis redémarrez l'ordinateur. `disable` retire les paquets que ce droplet a installés, et seulement eux : les pilotes du noyau reviennent jusqu'à ce que la seconde commande réinstalle les paquets.

Désactiver un droplet retire les paquets qu'il a installés, et seulement eux : un paquet de caméra que vous avez installé vous-même reste. Le retrait de `hyprnux-camera-dkms` remet les pilotes du noyau. Les étapes pour les administrateurs sont dans [Droplet de la caméra](https://github.com/hyprnux/hyprnux-droplet/blob/main/droplets/camera-ov08x40-cvs/README.md).

#### Les apps qui lisent le périphérique de la caméra

Discord, guvcview et certaines apps Electron listent eux-mêmes les caméras, depuis le noyau, et non depuis PipeWire. Elles listeraient des dizaines d'entrées « ipu6 » brutes et aucune image. `hyprnux-camera-relay` ajoute pour elles une caméra, elle aussi nommée **Hyprnux Camera**, qui montre la même image que celle des navigateurs. Elle ne filme que lorsqu'une app la regarde : au repos, le capteur est arrêté et le témoin éteint. Elle ne demande ni réglage ni commande : ses unités démarrent avec la session, et c'est le redémarrage après l'installation qui crée son périphérique. Sans caméra couleur sur le portable, elle attend et ne fait rien. Discord et guvcview lancés depuis le menu ne listent que cette caméra. Son détail est dans `/usr/share/doc/hyprnux-camera-relay/README.md`.

### Navigateurs

Avec ces paquets, Firefox, Zen et Chromium prennent la caméra par PipeWire et ne listent qu'une caméra. Sans eux, un navigateur liste des dizaines d'entrées brutes « ipu6 », dont aucune ne donne d'image. Redémarrez le navigateur après l'installation.

- **Firefox et Zen :** la préférence `media.webrtc.camera.allow-pipewire` est activée par défaut. Vous pouvez toujours la désactiver dans `about:config`.
- **Chromium :** la fonction `WebRtcPipeWireCamera` est activée pour tous les utilisateurs, par `/etc/chromium-flags.conf`. Si votre propre `~/.config/chromium-flags.conf` a une ligne `--enable-features`, ajoutez-y `WebRtcPipeWireCamera`. Si vous avez déjà votre propre `/etc/chromium-flags.conf`, pacman arrête l'installation : renommez-le, installez, puis recopiez ses lignes dans le nouveau fichier.

Google Chrome et les autres navigateurs construits sur Chromium ne lisent pas ce fichier. Une app qui ouvre elle-même le périphérique de la caméra, sans PipeWire, ne voit toujours aucune image. La lancer avec `pw-v4l2 <app>` (paquet `pipewire-v4l2`) peut lui en donner une ; ce n'est pas essayé avec ces caméras.

### Pourquoi Hyprnux fournit sa propre libcamera

Cette partie concerne les portables qui gardent libcamera. Sur l'OV08X40 derrière le CVS, la pile caméra Hyprnux prend sa place.

libcamera est la bibliothèque qui transforme les données brutes du capteur en image, sur la carte graphique Intel. Avec le capteur OV08X40, la version que fournit Arch dessinait une grille rose sur l'image. Hyprnux fournit donc sa propre copie de libcamera 0.7.2, `hyprnux-camera`, avec des corrections, à la place de celle d'Arch :

- Une petite image, comme un appel vidéo ou l'aperçu d'un navigateur, utilise maintenant tous les pixels du capteur, et non un sur plusieurs. Elle est moins bruitée, et un mur uni ne montre plus de grille, de bandes ni de colonnes.
- Une image d'une autre forme que celle du capteur est prise au centre du capteur, et non depuis son bord gauche, et l'exposition et les couleurs sont mesurées sur cette même zone.
- libcamera connaît maintenant l'OV08X40 : un nouveau réglage de luminosité arrive sur la bonne image.

Les apps faites pour la libcamera d'Arch, à commencer par le module caméra de PipeWire, marchent avec cette copie sans changement. Hyprnux la garde jusqu'à ce que la libcamera d'Arch ait les mêmes corrections. Quand la prochaine version majeure de libcamera arrivera dans Arch, Hyprnux y portera ces corrections.

### Le témoin de la caméra

Sur les portables qui ont la puce pont CVS, le petit témoin à côté de la caméra peut rester éteint pendant que la caméra filme. Le pilote Linux de la puce pont, `intel_cvs`, dit à la puce que l'ordinateur pilote le témoin, et aucune partie de Linux ne le pilote ensuite. Le pilote d'Intel dit à la puce de piloter le témoin elle-même. `hyprnux-camera-dkms` fait le même changement : le témoin devrait donc s'allumer pendant que la caméra filme et s'éteindre après.

Pour savoir quand une app utilise la caméra, regardez la barre : un point vert de caméra apparaît dans l'indicateur de confidentialité tant qu'une app prend la caméra par PipeWire. Une app qui lit directement le périphérique de la caméra, sans PipeWire, n'y apparaît pas.

### Vérifier

Sur l'OV08X40 derrière le CVS :

```bash
systemctl --user is-active hyprnux-camera-stack-relay
journalctl --user -u hyprnux-camera-stack
wpctl status
```

La première commande affiche `active`. La deuxième montre les messages du service caméra. `wpctl status` liste **Hyprnux Camera** sous Video, Sources, et aucun périphérique libcamera.

Sur les autres portables IPU6 :

```bash
journalctl --user -b -o cat -u wireplumber | grep 'Using tuning file'
```

Une fois la caméra ouverte une première fois, cette commande affiche le fichier de réglage qu'utilise libcamera. `wpctl status` liste la caméra sous Video, Sources.

### La retirer

Sur l'OV08X40 derrière le CVS :

```bash
sudo pacman -R hyprnux-camera-stack hyprnux-camera-dkms hyprnux-camera-relay hyprnux-camera-tuning
```

Si pacman dit qu'un autre paquet a besoin de l'un d'eux, ajoutez ce paquet à la ligne. Cela remet les pilotes du noyau au prochain démarrage.

Sur les autres portables IPU6 :

```bash
sudo pacman -R hyprnux-camera-tuning
sudo pacman -S libcamera libcamera-ipa libcamera-tools
```

La seconde commande remet la bibliothèque de la caméra d'Arch à la place de `hyprnux-camera` : répondez oui quand pacman propose de le retirer.

Dans les deux cas, un fichier de réglage modifié est gardé avec l'extension `.pacsave`.

#### Retirer libcamera

Un portable avec l'OV08X40 derrière le CVS qui utilisait libcamera avant la garde après l'installation de la pile caméra : rien ne la retire seul. Retirez-la avec :

```bash
sudo pacman -R hyprnux-camera pipewire-libcamera
```

Puis redémarrez l'ordinateur, ou fermez la session et rouvrez-la.
