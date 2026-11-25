# GaP-Baseline: Faltschachtel in Fach 1 (Kassow KR1018 + DH AG95)

Stand: 2026-11-24. Dieser Ordner enthält die Graph-as-Policy-Baseline (GaP) für die Einsetzaufgabe im
Twin `kassow_sort_steckinlay`. Er hält Methoden, Ergebnisse, Bedenken und offene Punkte fest.

Übersichtsseite mit Diagramm und Videos (privat, über das Share-Menü freigeben):
https://claude.ai/artifact/69deFazGif3drMdhPcYRNR

---

## 1. Ziel und Rahmen

- **Aufgabe:** Die Faltschachtel (203 × 152 × 24 mm, 95 g) aus der Schaumtasche der Schale greifen und
  aufrecht in **Fach 1** (Space 1, das unterste rechte Fach des losen Steckinlays, vom Roboter aus gesehen)
  einsetzen.
- **Zweck:** GaP liefert die **Baseline** für ein Paper. Verglichen wird später mit der RL-Methode des
  Kollegen (Repo `~/real2sim2real`, Branch `rl-sim2real`: gescriptete Demos → SAC-Teacher mit zufälliger
  Dynamik → DAgger-Student auf Kamerabildern). Die RL-Methode soll dieselbe Simulation verwenden.
- **Festgelegter Umfang (mit dem Nutzer vereinbart):**
  - Die Schachtel startet **immer in derselben Lage** (vorgeführte 23°-Neigung, gleiche Position),
    ohne Streuung. Die Aufgabe darf leicht sein.
  - Nur Fach 1. Kein Öffnen verbogener Fächer mit dem Greifer, keine unterschiedlich geformten Fächer.
  - Kiste und Inlay bewegen sich nicht, abgesehen von der Eigenphysik des losen Inlays (Scharniere).
  - Alles mit dem Kassow, alles in derselben Simulation.
  - **π0.5 zero-shot soll scheitern.** Das ist erfüllt (siehe Ergebnisse).

## 1a. Protokoll fürs Paper (Stand 2026-11-24, Vorgabe des Paper-Organisators)

- **Startlage:** Die Neigung der Schachtel ist pro Seed gleichverteilt in **23° ± 10°** (13°–33°, von der
  Senkrechten), über `episode_tilt(episode)` mit festen Seeds (`1000 + episode`). Jede Policy bekommt damit
  für Seed *n* exakt dieselbe Startlage. Die Liste steht in `../run/episode_tilts.csv`.
- **100 Seeds** (Episoden 0–99) mit GaP `insert_v2` und π0.5-DROID zero-shot.
- **Wie die Schachtel in der Schale steht** (wie am echten Aufbau): Unten steht sie mit der hinteren
  Kante auf dem Boden der schwarzen Box, oben lehnt die Rückseite am Rand der Box, und dahinter sitzt
  der Schaum-Stopper, der das Wegrutschen nach hinten verhindert. Ist sie flacher, rutscht sie tiefer.
  Ist sie steiler, ragt sie weiter heraus (61 mm über den Rand bei 13°, 43 mm bei 33°).
  - Gemessene Auflagepunkte der vorgeführten Lage (`../run/probe_contacts_rest.py`): Boden z = 64 mm,
    Rand z = 154 mm, Stopper auf halber Höhe hinter der Rückseite.
  - Der **zusammengedrückte Schaum** wird so abgebildet, dass der Stopper pro Episode direkt hinter der
    Rückseite sitzt (`foam_stopper`, ein festes Objekt, das pro Episode platziert wird). Echt verformbarer
    Schaum wird nicht simuliert. Der alte starre `foam_rest` ist aus der Zelle entfernt
    (Zelle `kassow_sort_cell_v2`). Weil der Stopper fest verschweißt ist, baut die Umgebung das Modell pro
    Lage neu (`(:model-key-fields object_xforms)`).
  - **Geprüft** (`../run/probe_tilt_rest.log`): Bei 13°–33° ruht die Schachtel auf 0,9° genau in der
    vorgegebenen Neigung, driftet höchstens 1,5 mm und bleibt in der Box. Mit dem 1-mm-Spalt aus
    `scene.py` kippte sie bei 33° noch auf 36,4° nach, deshalb sitzt der Stopper jetzt ohne Spalt an.
- **Änderung an `insert_v2`:** Die Lage der Schachtel wird nicht mehr frei in 6 DoF gefittet, sondern
  **nur über die Neigung**. Die Halterung (Rand, Boden, Stopper) legt den Rest fest (`vision.fit_tilt`,
  `calib.carton_pose`). Grund (`../run/probe_tiltfit.log`): Mit einer Kamera war der freie Fit 5–12 mm und
  5–9° daneben, weil die Neigung die Schachtel vor allem entlang des Sehstrahls verschiebt. Der
  Neigungs-Fit liegt bei 13°–33° unter 1,7 mm und 1,3°. Das ist Wissen über den Aufbau, kein
  Simulatorzustand, gehört aber im Paper offen erwähnt.
- Beide Graphen schaffen die Extreme 13,0° (Seed 22) und 33,0° (Seed 74), nach Behebung von Fehler 22 nachgeprüft. `insert_v2` schätzt bei Seed 74 32,55° (wahr 33,0°).
- Läufe und Logs: `../run/seeds100/` (`run_all.sh`, `gap_v2.csv`, `pi05/summary.json`, Logs).

## 1b. Korrekturen von der echten Zelle (sim_corrections_2026-11-24)

Das Paket wurde an der echten Kassow-Zelle aufgesetzt und gegen kalibrierte Kameras, Maßband und echte Bilder
geprüft. Quelle: `~/sim_corrections_2026-11-24.tar.gz` (README und Bilder). Alte Fassungen:
`../run/scene_before_corrections_2026-11-24.py` und `.json`.

| # | Was | Vorher | Jetzt | Wo |
|---|---|---|---|---|
| 1 | Lage der Kiste | Vorderkante y = −0,23 m (11,6 cm zu nah am Roboter) | y = −0,1143 m (Maßband) | `scene.py` `crate_origin`, `rear_crate_support` |
| 2 | Neigung und Tiefe der Kiste | 17,1° (atan), 0,388 m tief | **16,4°** = asin(0,105/0,3715), **0,3715 m** tief, Stütze 10,5 cm | `scene.py` |
| 3 | Schale | Wände 154 mm, Boden 64 mm, falsche Ecken | aus den Maßen neu: Wände **108 mm**, Boden **25 mm**, Steg 102 mm hoch bei 197 mm, Ecken (0,1778, −0,0635)…(0,4159, 0,2921) | `scene.py` (`TRAY_*`, `carton_rest`) |
| 3 | Ruhelage der Schachtel | Konstanten in `kassow_task.py` | einmal in `scene.py` (`carton_rest`: Rand 108 mm bei `RIM_Y` = −0,0195, Boden 25 mm, `CARTON_X` 0,2945), Task übernimmt sie | `scene.py`, `kassow_task.py` |
| 4 | Faltwände | starr in Konstruktionslage, Feder 0,14 N·m/rad (hing 4° durch) | Feder **1,5 N·m/rad**, Dämpfung 0,05; **Startwinkel pro Wand und Seed ±10°**, Federruhelage = dieser Winkel | `assets/insert.xml`, `kassow_task.wing_angles/apply_wings/make_env` |
| 5 | jev-Kamera | Task drehte sie zusätzlich um −10° | neue Kalibrierung vom 2026-11-24 (echte Kamera um −10,6° gedreht), Zusatzdrehung **0** | `assets/scene.json`, `KASSOW_JEV_TILT_DEG=0` |
| 6 | SAM-Prompt Schachtel | Punkt in der Mitte (verdeckt, SAM nahm die leere Tasche) | Punkt im oberen, sichtbaren Teil; Schwelle 0,6; ≥ 70 % der Maske muss in der möglichen Schachtelkontur liegen; sonst Box-Prompt | `perception.carton_mask` |
| 4 | Messung der Wände | SAM-Punkt oben auf der Wand + Flächenfit | **Oberkante im Farbbild** (helle Schnittkante der Pappe), Fit von Versatz (±4 cm) und Drehung (±14°) | `vision.measure_wall_edge`, `look_bay.py` |

Prüfungen danach:
- Schachtel in der gemessenen Schale (`../run/probe_tilt_rest_v3.log`): 13°–33° ruhen auf 0,1° genau,
  ≤ 0,1 mm Drift, in der vorderen Tasche.
- Wände halten ihren Winkel (`../run/probe_wings_hold.log`): über 50 s höchstens 0,82° Abweichung.
- Wahrnehmung in der Simulation, 8 Seeds mit gebogenen Wänden (`../run/probe_perception_v3e.log`):
  Neigung der Schachtel auf ≤ 1,2°, **Fachziel auf ≤ 0,5 mm / 0,1°**. Mit SAM auf der Wand lag das Ziel
  9–28 mm daneben: Von oben sieht man die Wände fast in Blickrichtung, SAM lieferte je nach Biegung die
  Wandfläche oder das Fach daneben, und beide haben die Oberkante nur als einen von zwei Rändern.
  Außerdem ist das lose Inlay im Twin 15 mm den Hang hinuntergerutscht; der alte Fit ließ nur ±1,5 mm zu.
- Echte Bilder (`../run/real_check/`): SAM findet die Schachtel (Score 0,91), Neigung 29,8°; die gemessenen
  Wandkanten liegen auf den echten Pappkanten (Versatz +16 / +11 mm, Drehung −0,3° / −0,9°).

**Fach 1 (vom Nutzer bestätigt, 2026-11-24):** der Raum **zwischen der ersten und zweiten rechten Wand**
(`scene.slot_faces`: `wing_0_right`, `wing_1_right`), nicht der Raum vor der ersten Wand.

## 2. Ergebnisse

Erfolg heißt immer: `placement(sim, 1)` aus `../scene.py` besteht. Die Schachtel liegt zwischen beiden
Fachwänden, ist weniger als 22° geneigt und ruht (< 0,02 m/s).

### 2.0 Paper-Protokoll: 100 Seeds auf der korrigierten Geometrie (2026-11-24/25)

Lauf vom 24.11. 20:18 bis 25.11. 00:34 (`../run/seeds100/run_all.sh`), Geometrie nach
`sim_corrections_2026-11-24` (Abschnitt 1b). Pro Seed: Neigung der Schachtel gleichverteilt 13°–33°,
jede der 8 Inlay-Wände um ±10° verbogen, für beide Policies identisch.

| Policy | Eingaben | Seeds | Bestanden | 95-%-Intervall (Wilson) | Zeit je Episode |
|---|---|---|---|---|---|
| GaP `insert_v2` | nur RGB (overview, wrist, jev) + SAM 3.1, Kalibrierung | 0–99 | **100** | 96,3–100 % | 53–77 s Rechenzeit (Mittel 61 s) |
| π0.5-DROID zero-shot | RGB overview + wrist, 7 Gelenke, Greifer | 0–99 | **0** | 0–3,7 % | Zeitlimit |

- **Abgedeckter Bereich bei GaP:** Neigung 13,0°–33,0°, Wandbiegung von Wand 0 und Wand 1 (die Wände von
  Fach 1) jeweils −9,98° bis +9,97°. Kein Fehlschlag, also keine Abhängigkeit von Neigung oder Biegung
  erkennbar.
- **Neigungsschätzung (GaP):** nur overview: im Mittel 0,56° daneben, höchstens 1,38°. Mit wrist: im Mittel
  0,56°, höchstens 1,25°, leicht zu steil geschätzt (+0,55° im Mittel). Die wrist-Kamera wurde in allen
  100 Episoden genutzt, die Rückfallebene (grobe Schätzung behalten) griff nie.
- **Endlage (GaP):** Neigung zum Fach 0°–12° (Median 9,3°). Minimaler Wandabstand −1,9 mm an Wand a
  (Grenze der Prüfung: −2 mm, siehe Bedenken 23) und −0,3 mm an Wand b.
- **π0.5 zero-shot:** In 99 von 100 Episoden steht die Schachtel am Ende auf weniger als 1 mm genau in der
  Startlage, π0.5 berührt sie also nicht. Nur in Seed 60 wurde sie um 21 mm verschoben, aber nicht
  gegriffen. Auch „zwischendurch erfolgreich“ (`ever_success`) kommt nie vor.

Rohdaten: `../run/seeds100/gap_v2.csv` (pro Seed Neigung, Wandwinkel, Schätzungen, Endlage),
`../run/seeds100/pi05/` (`summary.json`, pro Episode `epNN_log.json` und `epNN_policy_view.mp4`), Logs
`gap_v2.log`, `pi05.log`, `pi05_server.log`. Ungültig bzw. überholt (nicht verwenden): `INVALID_*`,
`PARTIAL_*`, `OLD_GEOMETRY_*`.

### 2.1 Frühere Ergebnisse (alte Geometrie, feste Startlage)

| Policy | Eingaben | Startlage | Episoden | Bestanden | 95-%-Intervall (Wilson) | Dauer je Episode |
|---|---|---|---|---|---|---|
| GaP `insert_v1` | Simulatordaten (privilegiert) | **in Wahrheit fest** (siehe Fehler 22) | 20 | 20 | 84–100 % | 47–57 s Rechenzeit, 41–48 s Simulation |
| GaP `insert_v2` | nur RGB + SAM 3.1, Kalibrierung | fest | 10 | 10 | 72–100 % | 53–64 s Rechenzeit, ≈ 48 s Simulation |
| π0.5-DROID zero-shot | RGB overview + wrist, 7 Gelenke, Greifer | fest | 10 | 0 | 0–28 % | 60 s (Zeitlimit) |

Weitere Ergebnisse:

- **Referenzroutine des Twins in der Task-Umgebung:** besteht mit −1,1 / 37,7 mm Wandabstand und 5,1°
  Neigung. Im Twin selbst (`verify.py --space 1`) waren es −0,9 / 39,5 mm und 4,1°.
- **Endlage:** Bei GaP lehnt die Schachtel am Ende mit 8–9° (v1) bzw. 10,5–11° (v2) an einer Fachwand.
  Das ist Physik, kein Fehler: 24 mm Schachtel in einem rund 61 mm breiten Fach stehen mittig nicht
  stabil. Die Vorführung endet genauso.
- **π0.5 zero-shot:** In keiner der 10 Episoden wird die Schachtel berührt. Pro Episode schließt π0.5 den
  Greifer 2- bis 5-mal ins Leere. Im Video streckt es den Arm zeitweise senkrecht nach oben.
- **Wahrnehmungsgenauigkeit (v2, gegen die Simulation gemessen):**

  | Größe | Methode | Fehler |
  |---|---|---|
  | Lage der Schachtel | Startlage allein (Prior) | 2,7 mm · 0,06° |
  | | Silhouetten-Fit, nur overview | 1,7 mm · 1,9° |
  | | Silhouetten-Fit, overview + wrist | 1,9 mm · 1,3° |
  | Fachziel (Mitte zwischen den Wänden) | nur Konstruktionsdaten, ohne Messung | 22,0 mm · 2,9° |
  | | jev-Kamera + SAM 3.1 + Wandfit | 0,4 mm · 0,5° |

  Das lose Inlay setzt sich in der Kiste um etwa 13 mm. Ohne Messung läge das Ziel 22 mm daneben, und das
  Fach ist nur rund 61 mm breit. Die Physik des Inlays macht Wahrnehmung also notwendig.

Rohdaten: `../run/batch_spread3.csv`, `../run/batch_v2_unpriv.csv`, `../run/pi05_zeroshot/`
(`summary.json`, pro Episode `epNN_log.json` und `epNN_policy_view.mp4`), `../run/insert_v1_eps0-4.log`.

Videos (Gesamtansicht + die ausgewerteten Kameras + laufender Knoten):
`../run/insert_v1_ep0.mp4`, `../run/insert_v2_ep0.mp4`, `../run/pi05_zeroshot_ep0.mp4`.

## 3. Methoden

### 3.1 Die Task (`kassow_task.py`)

Alles wird aus `../scene.py` übernommen statt abgeschrieben. Ändert sich der Twin, zieht die Task mit.

- **Zelle `kassow_sort_cell`:** die 27 festen Teile des Twins (Tisch, Schale, Schaum, Kiste, Inlay) als
  `statics`, von Arbeitsflächen- in Weltkoordinaten umgerechnet (+ Tischhöhe).
- **Embodiment `kr1018_ag95`**, Physik `kassow_mujoco@v1` (die MuJoCo-Einstellungen des Twins),
  Kamera-Rig `kassow_rig@v2` (jev, wrist, overview).
- **jev-Kamera um −10° um ihre optische x-Achse geneigt** (`KASSOW_JEV_TILT_DEG`), damit beide Wände von
  Fach 1 im Bild sind. Vorher lag die untere Wand unter dem Bildrand.
- **Objekt:** `fan_box`. Startlage über den Sampler `kassow_carton_spread`. Standard ist die Streuung 0,
  also immer die vorgeführte Lage. Für Belastungstests lassen sich `KASSOW_TILT_SPREAD_DEG`,
  `KASSOW_YAW_SPREAD_DEG` und `KASSOW_SHIFT_MM` setzen.
- **Ziel:** Das `(:goal …)` ist nur eine grobe Box um das Fach, damit die Bench eine Episode beenden kann.
  Was zählt, ist `score()`, also `placement(sim, 1)`. `(:terminate-on-success false)`, damit der Graph
  immer bis zum Rückzug läuft.

### 3.2 Graph `insert_v1` (privilegiert)

- **grasp:** `sim.get_object_pose` → Griffposen relativ zur Schachtel, gemessen an der Vorführung
  (`../run/keyposes.json`: Pinch an der Oberkante, TCP 58 mm entlang der Schachtelachse) → öffnen
  (`fraction_closed 0.34` ≈ q 0,32 wie in der Vorführung) → Vorgreifpose → 6 cm über der Kante → entlang
  der Schachtelachse auf die Kante → langsam schließen → 72 mm entlang der Achse aus dem Schaum ziehen
  → auf 1,30 m heben → prüfen, ob die Schachtel ≥ 40 mm mitgekommen ist.
- **insert:** `sim.kassow_slot_goal` (eigenes Werkzeug, `kassow_tools.py`, misst die Wände von Fach 1 aus
  den Körperposen) → Halteversatz der Schachtel in der Hand messen → 18 cm über dem Ziel entlang der
  Kistennormalen → einsetzen, 4 mm tiefer als die berechnete Lage → auf 38 mm öffnen → 8,5 cm zurück →
  ganz öffnen.

### 3.3 Graph `insert_v2` (ohne Simulatordaten)

Läuft mit `privileged=False`: Kein `sim.*`-Werkzeug ist registriert, und es gibt keine Tiefe. Erlaubt ist
nur, was auch der echte Aufbau hat: RGB-Bilder, Gelenkwinkel, Kamerakalibrierung, Maße und Lage der festen
Vorrichtungen sowie die vereinbarte Startlage (`calib.py`).

- **look** (`look.py`): overview-Bild → SAM 3.1 mit **Punkt-Prompt** an der projizierten Startlage →
  Silhouetten-Fit (6 DoF) der bekannten Schachtelmaße an die Maske. Die Schalenwände, die vor der
  Schachtel stehen, werden herausgerechnet. Ein schwacher Anker hält den Fit an der Startlage.
- **refine** (`refine.py`): an der Vorgreifpose das Wrist-Bild, dann ein gemeinsamer Fit aus beiden
  Ansichten.
- **Greifen** wie in v1. Halten wird über die Greiferöffnung geprüft (`robot.get_gripper` > 0,12).
- **look_bay** (`look_bay.py`): jev-Bild → SAM 3.1 per Punkt-Prompt auf jede der beiden Wände von Fach 1
  (an ihrer Konstruktionslage) → Fit von Versatz und Drehung pro Wand → Ziel mittig dazwischen, genauso
  konstruiert wie `slot_goal` im Twin.
- **Einsetzen** wie in v1. Die Lage der Schachtel in der Hand wird aus der geplanten Griffpose
  angenommen, nicht gemessen.
- `"observation_mode": "on_demand"`: Die Kameras rendern nur, wenn ein Skript `robot.get_observation`
  aufruft.

Bausteine: `sam31.py` (API-Client), `vision.py` (Projektion, Silhouetten-Fit, Wandfit, Fachziel),
`calib.py` (Kalibrierwissen).

### 3.4 Bewegung (beide Graphen)

`scripts/move_line.py` mit `scripts/kin.py`: Das Skript rechnet die Kinematik des KR1018 selbst aus
`../assets/kr1018.xml` und dem gemessenen Sockel. Es legt eine gerade kartesische Bahn mit Slerp für die
Drehung, glatt ein- und auslaufend, 0,1 m/s (Griff 0,04 m/s, Einsetzen 0,05 m/s). IK ist ein gedämpftes
Least-Squares-Verfahren, jeweils vom vorigen Bahnpunkt aus gestartet. Die Bahn wird als
Gelenktrajektorie mit `robot.execute_trajectory` gefahren. Vor jeder Bahn prüft das Skript, ob seine
Kinematik mit der des Runtimes übereinstimmt (< 2 mm). Es braucht keine Simulatordaten und läuft so auch
am echten Arm.

Warum nicht `robot.go_to_pose`: Dessen Servo ignoriert standardmäßig die Drehung um die Werkzeugachse
(67° Fehler beim Griff). Mit `roll="held"` blieb sein IK bei 16° hängen. Die Finger setzten dann auf der
Schachtel auf, statt sie quer zu greifen.

### 3.5 π0.5-DROID zero-shot (`run_pi05.py`)

So angebunden wie beim Kollegen (`real2sim2real/policy/openpi-pi05`, `MODEL_CARD.md`, RoboLab
`Pi0DroidJointposClient`):

- **Server:** `serve_policy.py droid_base` aus `~/real2sim2real/policy/openpi-pi05`, Upstream-OpenPI
  `15a9616`, Checkpoint `gs://openpi-assets-simeval/pi05_droid_jointpos` (11,6 GB, Cache unter
  `~/.cache/openpi`).
- **Anfrage:** `observation/exterior_image_1_left` = overview, `observation/wrist_image_left` = wrist,
  beide per `resize_with_pad` auf 224×224. Dazu 7 Kassow-Gelenkwinkel und der Greiferschluss
  (q / 0,93, 0 = offen).
  Prompt: „pick up the box and insert it into the bottom right compartment of the crate“.
- **Antwort:** 15 × 8 absolute Gelenkziele, Greifer bei 0,5 binarisiert (zu → q 0,93, offen → q 0),
  ausgeführt mit **15 Hz** (wie RoboLabs DROID-Umgebungen: dt 1/120, Decimation 8). Alle 15 Aktionen
  laufen, bevor neu angefragt wird. Höchstens 60 s pro Episode.
- Bei abgebrochener Verbindung neu verbinden und die Anfrage wiederholen, wie im RoboLab-Client.

## 4. Befehle

Aus dem Twin-Ordner (`examples/live/twins/kassow_sort_steckinlay`), Python aus `../../../../.venv`:

```bash
PY=../../../../.venv/bin/python
$PY gap/run_graph.py graphs/insert_v1                     # eine Episode, privilegiert
$PY gap/run_graph.py graphs/insert_v2 --unprivileged      # eine Episode, nur RGB
$PY gap/batch.py graphs/insert_v2 run/out.csv --episodes 0 10 --unprivileged
$PY gap/record_run.py graphs/insert_v2 run/out.mp4 --unprivileged   # Video
$PY gap/check_task.py 0 --replay                          # Referenzroutine in der Task-Umgebung

# π0.5: erst den Server starten (ca. 30 s mit warmem Cache), dann
(cd ~/real2sim2real/policy/openpi-pi05 && XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python serve_policy.py droid_base)
$PY gap/run_pi05.py run/pi05_zeroshot --episodes 10
$PY gap/run_pi05.py run/pi05_video --episodes 1 --record run/pi05.mp4
$PY gap/run_pi05.py run/pi05_dry --dry --episodes 1 --seconds 3   # ohne Server, testet nur die Simulationsseite
```

Der SAM-3.1-API-Key liegt in `~/.config/sam3/api_key` (oder `$MODEL_API_KEY`).

## 5. Bedenken und Einschränkungen

**Für das Paper:**

1. **Embodiment-Mismatch bei π0.5.** π0.5-DROID wurde auf Franka-Gelenken trainiert und läuft hier auf
   dem Kassow. Das Scheitern liegt wahrscheinlich zum großen Teil am fremden Roboter, nicht nur an der
   Aufgabe. Das muss im Paper so benannt werden. Ein Panda-Test in derselben Zelle wurde bewusst nicht
   gemacht, weil alles mit dem Kassow laufen soll.
2. **Intervalle.** Mit 100 Seeds: GaP v2 96,3–100 %, π0.5 0–3,7 % (Wilson, 95 %). Die früheren
   10-Episoden-Zahlen (0–28 % bzw. 72–100 %) sind damit abgelöst.
3. **Deterministische Simulation.** Bei fester Startlage und ohne zufällige Dynamik sind die GaP-Episoden
   fast identisch, die Endwerte streuen nur um Zehntelmillimeter. 10 von 10 misst hier vor allem
   Wiederholbarkeit. Die Streuung kommt höchstens von SAM 3.1 und der Rechenreihenfolge auf der GPU.
4. **Keine zufällige Dynamik.** Die RL-Methode des Kollegen variiert Latenz (70–150 ms), Reglerverstärkung,
   Reibung, Masse, Schwerpunkt und Roboterposition. Laut seiner README scheitert der gescriptete Ablauf
   genau daran. GaP wurde bisher nur in der idealen Simulation gemessen. Ein fairer Vergleich braucht
   dieselben Bedingungen.
5. **Nicht ganz gleiche Protokolle.** Der v1-Batch lief noch mit gestreuter Startlage, v2 und π0.5 mit
   fester.
6. **Was v2 an Vorwissen nutzt.** Startlage (als Anker und Punkt-Prompt), Kamerakalibrierung,
   Maße der Schachtel, Lage von Kiste und Schale sowie die Konstruktionsgeometrie des Inlays
   (`insert.xml`). Das ist am echten Aufbau verfügbar, sollte im Paper aber offen aufgeführt werden.
   Die Lage der Schachtel in der Hand wird angenommen, nicht gemessen.
7. **SAM 3.1 findet die Schachtel nicht per Text.** Bei „cardboard box“, „box“, „small box“,
   „black box“, „carton“ oder „package“ wurden nur Kiste und Schale gefunden. Die Schachtel war in der
   Schalenmaske ausgespart. Vermutete Gründe: Nur das obere Drittel ist sichtbar, die Schachtel ist dunkel
   und glänzend in einer schwarzen Schale, und „box“ ist durch die zwei großen Kisten besetzt. Belegt ist
   nur die Beobachtung, und es ist ein gerendertes Bild. **Offen:** Test mit echtem Foto, Bildausschnitt
   nur der Schale, Text + Punkt kombiniert. Derzeit wird nur der Punkt-Prompt verwendet.
8. **Eine Kamera reicht für die Tiefe nicht.** Mit nur der overview-Kamera und ohne Verdeckungsbehandlung
   lag der Fit 24 mm und 19° daneben, weil die Lage entlang des Sehstrahls kaum bestimmt ist. Mit
   korrekter Verdeckung reicht eine Ansicht (1,7 mm), die zweite Ansicht macht es robuster.

**Für den echten Aufbau (Sim2Real):**

9. **jev-Kamera.** Erledigt: Die echte Kamera wurde gedreht und am 2026-11-24 neu kalibriert, der Twin
   nutzt diese Kalibrierung, die Zusatzdrehung in der Task ist 0 (Abschnitt 1b, Punkt 5). Bei jeder neuen
   Kalibrierung `assets/scene.json` nachziehen.
10. **SAM 3.1 ist ein externer Dienst.** Kamerabilder gehen an Metas API (2,50 $ pro 1.000 Bilder, etwa
    3–4 Anfragen pro Episode). Für Bilder aus der echten Zelle sollte das freigegeben sein. Antwortzeit
    1–6 s pro Anfrage.
11. **Kassow-Connector fehlt.** Für Phase 5 müssen die `robot.*`-Werkzeuge auf die echte Kassow- und
    AG95-Ansteuerung abgebildet werden (Repo auf dem PC des Nutzers).
12. **cuRobo** läuft auf der RTX 5090 (Plan in 0,06 s, Aufwärmen 71 s), aber der Kassow hat keine
    cuRobo-Konfiguration. Ohne sie fällt der Runtime still auf den Newton-Planer zurück. Die Graphen
    brauchen keine kollisionsfreie Planung, weil die Wege frei sind. Aufwand für eine `kr1018.yml`:
    etwa 1–2 Stunden, vor allem für die Prüfung.

**Ein Fehler, der frühere Ergebnisse betrifft:**

22. **`bench.rollout(env, policy)` setzt die Umgebung auf Episode 0 zurück**, wenn man `episode_id` nicht
    angibt. Die Runner (`run_graph.py`, `batch.py`, `record_run.py`) haben das bis 2026-11-24 abends nicht
    getan. Jede GaP-Episode lief deshalb mit der Startlage von Episode 0, egal welche gewählt war.
    Betroffen: der `insert_v1`-Batch „20/20 mit gestreuter Startlage“ (`../run/batch_spread3.csv`) und
    `../run/insert_v1_eps0-4.log`. Das waren 20 bzw. 5 Läufe derselben Lage, die Streuung wurde nie
    getestet. Ebenso der erste 100-Seed-Versuch mit ±10° (`../run/seeds100/INVALID_all_episode0_*`, 10
    Episoden, alle bei 23,4°). **Nicht** betroffen: `insert_v2` 10/10 mit fester Lage (Episode 0 war dort
    die richtige Lage) und alle π0.5-Läufe (`run_pi05.py` nutzt `rollout` nicht). Behoben durch
    `rollout(..., episode_id=...)` in allen Runnern.

**Technische Stolpersteine (behoben, zur Info):**

13. `graph_as_policy` heißt als Modul `gap` bzw. `gap_core`.
14. `motion="plan"` wählt keinen Planer. cuRobo braucht `motion="curobo"`, und auch dann plant es nur bei
    `motion.plan_to_pose`.
15. Das installierte GaP kennt keine Knoten-Callbacks, `recording_stage` bleibt deshalb leer.
    `stage_hook.py` klinkt sich stattdessen in den Tracer ein (nur für Videos und Diagnose).
16. `env.render()` baut den Renderer bei jedem Kamerawechsel neu auf (3–7 s). Ein Renderer mit allen
    Kameras (`env.make_renderer`) braucht 0,08 s pro Bild.
17. Kameras müssen aus `env.cameras` kommen, nicht aus `scene.py`. Nur dort ist die Wrist-Kamera an den
    Flansch gebunden (vorher stand sie im Video still).
18. SAM-3.1-Masken sind ein Ausschnitt in Boxgröße ab (left, top), nicht das ganze Bild.
19. Die Maße der Slabs stehen in `spec.shape.half_extents`, nicht in `spec.half_extents`. Wegen dieses
    Fehlers waren die Verdecker im ersten Genauigkeitstest unwirksam. Die Zahlen oben sind die
    korrigierten.
20. `openpi-client` verlangt numpy < 2 und hat die robosim-Umgebung auf 1.26 herabgestuft. numpy 2.2.6
    wurde sofort wiederhergestellt und der Client mit `--no-deps` installiert. Er funktioniert mit
    numpy 2. Zusätzlich installiert: `meta-sam-parser`, `wrapt`.
21. Auf der GPU läuft dauerhaft der Server eines anderen Nutzers (GalaxeaVLA, 17,5 GB). π0.5 deshalb mit
    `XLA_PYTHON_CLIENT_PREALLOCATE=false` starten (etwa 8,7 GB statt 11,8 GB), sonst reicht der Speicher
    für den Renderer nicht. Die erste Anfrage nach dem Serverstart kompiliert das Modell und kann die
    Websocket-Verbindung kappen, der Runner verbindet sich dann neu.

**Aus dem 100-Seed-Lauf:**

23. **Knapper Wandabstand an Wand a.** In 82 von 100 GaP-Episoden liegt die Schachtel am Ende mit −1,5 bis
    −1,9 mm an Wand a (leicht in die Wand gedrückt, die Wand gibt nach), in den übrigen bei −1,4 bis 0 mm. Die Prüfung erlaubt −2 mm. Das ist
    systematisch, kein Zufall: Das Ziel liegt mittig, aber die Schachtel kippt beim Loslassen an die Wand.
    Für das Paper sollte man das offen nennen. Eine strengere Prüfung (z. B. 0 mm) würde viele
    GaP-Episoden durchfallen lassen. Abhilfe wäre, das Ablegeziel 1–2 mm von Wand a wegzuschieben.

24. **Finger am Vorderrand der Schale (echter Versuch 2).** Am echten Aufbau stößt der Greifer beim Greifen
    an den vorderen Rand der Schale. In der Sim passiert das nicht, obwohl die Schale kollidiert
    (`../run/probe_collisions.py`: keine Kontakte zwischen Roboter und Schale, Seeds 74, 65, 22, 4).
    Gemessen (`../run/probe_rim_clearance.py`, `../run/rim_clearance_ep74.json`, Video `../run/rim_ep74.mp4`):
    Bei Seed 74 (33°, die Schachtel ragt am wenigsten heraus) bleibt der tiefste Fingerpunkt in
    `reach`/`close` **10,3 mm über der Oberkante des Vorderrands** (rechter Finger). Die Sim hat also etwa
    1 cm Luft, die es am echten Aufbau nicht gibt. Die Ursache ist noch offen: Lage oder Höhe der Schachtel,
    Höhe des Rands, TCP/Fingerlänge oder die Bahn des echten Roboters.
    **Abgleich mit Fotos vom 2026-11-25** (`~/schalen_pics/`): Höhe des Rands (~108 mm), Dicke der Schachtel
    (~24 mm) und der kleine Überstand der Schachtel über die Vorderkante passen. Nicht wie in echt: Der
    Vorderrand ist in echt eine etwa 44 mm dicke Wand aus Schaumeinsatz und Kasten bis zur Oberkante, an deren
    Innenkante die Schachtel lehnt. In der Sim ist es eine 14 mm dünne Wand, die Schachtel berührt nur Boden
    und `foam_stopper` (Kontaktprüfung Seeds 74, 22). Der graue lose Schaum hinter der Schachtel fehlt in der Sim.
    Bei Seed 50 (23°) bleiben die Finger 25,4 mm über dem Rand (Video `../run/sim_ep50_full.mp4`).
    **Umgebaut am 2026-11-25:** `tray_end_-1` ist jetzt eine massive, 44 mm dicke Wand bis zur Oberkante
    (`FRONT_RIM_T`), die Schachtel lehnt an ihrer Innenkante (Kontakt `tray_end_-1 | fan_box`). Der Stopper
    sitzt jetzt hinter der Schachtel als grauer Schaum (Seite zum Trennsteg), auf der unteren Hälfte, mit 3 mm
    Luft. Bündig angelegt hat ihn der Kontaktabstand die Schachtel steiler drücken lassen (bei 13° bis
    senkrecht). Zelle `kassow_sort_cell_v4`, Asset `foam_stopper_block_v3`. Ruhetest
    (`../run/probe_tilt_rest_thickrim.log`): 13°–33° ruhen auf +0,4–0,5° genau, Drift ≤ 1,3 mm. GaP `insert_v2`:
    Seeds 50 und 74 erfolgreich, Fingerabstand zum Rand unverändert 25,4 mm bzw. 11,5 mm (Videos
    `../run/sim_ep50_full_thickrim.mp4`, `../run/rim_ep74_thickrim.mp4`). Der Abstand hängt also nicht am Rand,
    der echte Greifer fährt tiefer. **Die 100-Seed-Ergebnisse (Abschnitt 2) stammen noch von der alten Schale.**
    Alte Dateien: `../run/scene_before_thick_rim_2026-11-25.py`, `../run/kassow_task_before_thick_rim_2026-11-25.py`.
    **Korrigiert am 2026-11-25 (Angabe des Nutzers):** Der Rand ist nur 3/4 Zoll (19 mm) dick (`FRONT_RIM_T`),
    die Schachtel lehnt an seiner Innenkante. Der Stopper ist jetzt ein aufrechter Schaumblock auf dem Boden
    hinter der unteren Kante der Schachtel. **Seine Lage bestimmt die Neigung** (`scene.stopper_face_y`,
    `scene.tilt_for_stopper`, `kassow_task.stopper_for_tilt_mm` / `tilt_for_stopper_mm`): 45,6 mm hinter der
    Innenkante des Rands → 13°, 60,4 mm → 23°, 77,1 mm → 33°. Steiler heißt weiter heraus: Die oberste Ecke
    steht 70,9 / 66,7 / 57,9 mm über dem Rand (`../run/stopper_positions.py`, `../run/stopper_positions.jpg`).
    Die Episoden ziehen weiter die Neigung (gleiche Seeds), der Stopper wird daraus gesetzt. Die Drehung der
    Schachtel (−1,45°) ist eingerechnet (`yaw_slack`), sonst steckte eine Ecke 2,5 mm im Rand und die Schachtel
    stellte sich bei 13°–14° senkrecht. Spalt vor dem Stopper 0,5 mm (bei 2 mm rutschte sie ab 28° um 1° zurück).
    Ruhetest (`../run/probe_tilt_rest_stopper.log`): 13°–33° auf ≤ 0,3° genau, Drift ≤ 0,2 mm.
    Zelle `kassow_sort_cell_v5`, Asset `foam_stopper_block_v4`. GaP `insert_v2`: Seeds 50, 74, 22 erfolgreich
    (Videos `../run/sim_ep50_stopper.mp4`, `../run/rim_ep74_stopper.mp4`, `../run/rim_ep22_stopper.mp4`).

25. **Roboter-Modell geprüft (2026-11-25).** Kassows offizielles ROS-2-Paket (`~/ros2_description_v0.2/`) wurde
    verglichen. Der echte Roboter ist laut Nutzer **V0000** (`kr2_robot_S00V0000M1018`, Revision 170524).
    Unser Modell (`assets/kassow_kr1018/kr1018.urdf`, `assets/kr1018.xml`) ist daraus gebaut: Gelenklagen,
    Achsen, Grenzen, Momente und Massen sind identisch, die Meshes weichen im Median ≤ 0,2 mm ab. Unser
    Modell hat zusätzlich Kollisionshüllen und echte Trägheiten. Die offizielle Datei hat keine Kollisionen,
    nur Platzhalter-Trägheiten und `continuous`-Gelenke ohne die J2/J4-Grenzen. **Entscheidung: unser Modell
    bleibt.** Einziger Unterschied: Der Tool-IO-Stecker zeigt bei uns nach +y statt −y (nur Optik und Kollision
    am Stecker). V0003 (Revision 250731) hätte die Schulter 34 mm höher, ist aber nicht der echte Roboter.
    Offen für die Randkollision: Gibt es eine Adapterplatte zwischen Flansch und AG95 (Foto: Platte mit
    ArUco und Kameraring)?

26. **Echte Kinematik und Abstandshalter (2026-11-25).** Ursache der Randkollision am echten Aufbau gefunden.
    - Zwischen Flansch und AG95 sitzen **17 mm Abstandshalter + 5 mm Kamerahalter = 22 mm** (vom Nutzer
      gemessen). In der Sim saß der Greifer direkt am Flansch. Der TCP war mit 0,19 m angenommen und ist
      jetzt 0,212 m (`kin.py` `TCP_OFFSET`, `scene.py` `tcp_offset`). In `assets/kr1018.xml` sitzt der Greifer
      22 mm weiter vorn, mit einem Zylinder `ag95_spacer` als Kollisionskörper.
    - Die **Kinematik-Kalibrierung des echten Roboters** (`~/kassow_kr1018_calibrated/model.urdf`, Kassow
      kincal, RUID 3726823544) steckt jetzt in `kr1018.xml`, `kr1018_ag95.urdf` und `kassow_kr1018/kr1018.urdf`.
      Erzeugt mit `../run/apply_calibrated_kinematics.py`. Gegenüber dem Nominalmodell: TCP etwa 5 mm
      (max. 5,4 mm) und 0,7–0,85° anders, 1,7–2,2 mm tiefer. MJCF und Kalibrierung stimmen auf < 1e-8 m
      überein. Alte Dateien: `../run/before_calibrated_kinematics/`.
    - **Kollision nachgebildet:** GaP so gefahren wie am echten Roboter (Kinematik mit TCP 0,19 m, Greifer
      mit Abstandshalter, `KASSOW_TCP_M=0.19`). Bei Seed 74 (33°) fährt der rechte Finger 10,6 mm unter die
      Randoberkante und berührt den Rand (−0,4 mm). Bei Seed 50 (23°) bleiben 4 mm. Mit TCP 0,212 m bleiben
      bei 33° 11,2 mm (`../run/rim_clearance_ep74_oldTCP_as_real.json`, `_calibrated.json`, Videos
      `../run/rim_ep74_oldTCP_as_real.mp4`, `../run/rim_ep74_calibrated.mp4`).
    - **Demo-Aufbau ≠ heutige Zelle:** Die echten Demo-Gelenkwinkel greifen in der heutigen Zelle daneben.
      Das Overlay mit dem echten Overview-Bild (`../run/overlay_demo_calibrated.jpg`) zeigt: Der Arm passt,
      Kiste und Schale standen bei der Aufnahme woanders. Die Greifposen (`plan_grasp.GRASP`) bleiben deshalb
      die bisherigen, in der Sim getesteten (Schachtel-relativ). `../run/keyposes_calibrated_on_current_layout.json`
      ist nur zur Dokumentation da.
    - **Neigungsschätzung repariert:** Ob eine Wand die Schachtel verdeckt, entschied der Fit über den Abstand
      der Mittelpunkte zur Kamera. Der dünnere Rand fiel dabei um 3 mm heraus, der Fit verglich die ganze
      Schachtel mit dem sichtbaren Teil (IoU 0,57) und hing an Startwerten. Jetzt gibt es einen Tiefentest pro
      Pixel (`vision.box_depth`), die IoU liegt bei 0,96–0,99. Overview allein, 10 Seeds: 0,4–1,3° daneben
      (vorher bis 3,6°), leicht zu steil (`../run/probe_perception_calibrated.log`).
    - **Anforderung des Nutzers (2026-11-25):** Die Neigung muss nur auf **±5°** stimmen. Die Schätzung liegt
      deutlich darunter. Weiter daran zu feilen lohnt sich nicht.

27. **Echte Läufe vom 2026-11-25** (`~/real_runs_2026-11-25/`, ausgeführt mit rio, Tempo 0,5).
    - Lauf 1 (flach, Paket 12:33): **erfolgreich**, alle Bahnen auf 0,9–2,7 mm am geplanten TCP.
    - Lauf 2 (steil): rio lehnte `grasp/reach` ab, weil ein Finger nur 11 mm von der Schalenwand entfernt war
      (rios Grenze 15 mm).
    - Lauf 3 (steil, Paket 13:10): Die Wrist-Feinmessung segmentierte die leere Tasche (13,75° statt 33,5°).
      Die nächste Bahn verlangte 0,79 rad/s, und rio lehnte ab (Grenze 0,6).
    - Befund: Am echten Aufbau passen die Overview-Masken schlecht zum Modell (IoU 0,37–0,49, Sim 0,97). Die
      Schachtel ist am rechten Bildrand halb abgeschnitten. In Lauf 1 lief die Maske in die Schalenwand. Bei
      steiler Schachtel liegt das Modell im Wrist-Bild ein gutes Stück neben der echten Schachtel
      (`../run/real_replay/prompt_*.png`). Möglicherweise stand sie steiler als 33°, das ist unbestätigt.
    - Korrekturen:
      1. `refine.py` übernimmt die Wrist-Schätzung nur, wenn sie höchstens 5° von der Overview abweicht.
      2. `perception.carton_mask` beschneidet die Maske auf die sichtbare Kontur (Tiefentest).
      3. `plan_grasp.py` greift ab 23° höher an der Kante, bei 33° um 9 mm (`RAISE_M`). `plan_insert.py` rechnet
         das mit ein.
    - Nachgespielt auf den echten Bildern (`../run/real_replay/replay_perception.py`): Lauf 1 → 13,1°,
      Läufe 2 und 3 → 33,5° (Overview, die Wrist-Schätzung wird verworfen).
    - In der Sim: Seeds 74, 1 und 22 erfolgreich. Abstand Finger–Rand bei 33° jetzt **22,5 mm** (vorher 11 mm),
      bei 25° 26 mm, bei 13° 35 mm.

28. **Overview-Kamera neu kalibriert (2026-11-25, rio, `tilt_data/OVERVIEW_CHECK.md`).** Die Kamera hatte sich
    über Nacht um etwa 0,7–0,9° gedreht. Tischmarker 3 lag mit der alten Kalibrierung 11,3 px daneben,
    etwa 16 mm an der Schale. Die neue Kalibrierung (`ref/calibration/overview_20261125.json`, rms 0,28 px,
    Marker auf 1,6 px) steht jetzt in `assets/scene.json`. Nachgerechnet auf den echten Overview-Masken der
    Läufe 1–5 (`../run/real_replay/curves_newcal.py`): Die IoU steigt nur leicht (z. B. 0,69 → 0,73). Die
    Overview-Ansicht bleibt schwach (Schachtel angeschnitten, schlechte Masken). Deshalb misst die Wrist-Kamera
    jetzt von der Blickpose aus (`scripts/view_pose.py`): Sim, 6 Seeds, Neigung auf 0,0–0,5°, alle
    erfolgreich, keine Kollision mit Kiste oder Schale.

29. **Abstand zur jev-Kamera (2026-11-25, `../run/probe_jev_clearance.py`, `../run/jev_clearance.json`).**
    Gemessen wurden alle Roboterteile (Arm, Abstandshalter, Greifer, Finger, Wrist-Kamera-Gehäuse) gegen die
    Kamera mit Kopfhalter, Ausleger und Stativ, über ganze Episoden. Minimum **103,8 mm** (Seed 74, 33°) und
    124,9 mm (Seed 22, 13°), jeweils bei `insert_sg.over`, Glied 6 zum Kameragehäuse. An der Blickpose
    205,7 mm. Kabel sind nicht modelliert.

## 6. Nächste Schritte

1. **Protokoll mit dem Kollegen festlegen:** Startlage (fest), Erfolgsprüfung (`placement`), Episodenzahl,
   Zeitlimit und welche zufällige Dynamik in welchen Bereichen.
2. **Zufällige Dynamik nachbauen**, wie in `rl-sim2real` (Latenz, Reglerverstärkung, Reibung, Masse,
   Schwerpunkt, Sockel). Dann GaP v2 darunter messen. Das ist voraussichtlich der eigentlich interessante
   Vergleich.
3. ~~Mehr Episoden~~: erledigt, 100 Seeds (Abschnitt 2.0).
4. **Taktzeit** als zweite Metrik. GaP braucht etwa 48 s, mit schnelleren Bahnen wäre weniger möglich.
5. **RL-Methode auf diesen Twin bringen:** Task-Konfiguration für `src/pi/rl`. Demonstrationen kann GaP v1
   oder v2 liefern.
6. **Optional, SAM-Text-Prompt:** Test mit echtem Foto und mit Bildausschnitt der Schale.
7. **Sim2Real (Phase 5):** jev-Kamera am echten Aufbau neigen und kalibrieren, Kassow-Connector schreiben,
   dann in Stufen testen: Probelauf ohne Bewegung, langsam unter Aufsicht, volle Geschwindigkeit.

## 7. Dateien

| Datei | Inhalt |
|---|---|
| `kassow_task.py` | Task, Zelle, Rig, Sampler, `score()` |
| `kassow_tools.py` | privilegierte Werkzeuge `sim.kassow_slot_goal`, `sim.kassow_contacts` (Debug) |
| `calib.py` | Kalibrierwissen für v2 |
| `sam31.py` | SAM-3.1-API-Client (Text-, Punkt- und Box-Prompts) |
| `vision.py` | Projektion, Silhouetten-Fit, Wandfit, Fachziel |
| `stage_hook.py` | aktiver Knoten für Videos |
| `graphs/insert_v1/`, `graphs/insert_v2/` | die beiden Graphen |
| `graphs/probe*/` | Probe-Graphen (Rahmen, Beobachtung) |
| `run_graph.py`, `batch.py`, `record_run.py` | eine Episode, Batch, Video |
| `run_pi05.py` | π0.5-DROID zero-shot |
| `check_task.py` | Task-Check und Referenzroutine |
| `../run/probe_*.py` | Messskripte (Keyposes, Ruhelagen, Render-Zeiten, SAM, Fits) |
