# GaP `insert_v2` auf dem echten Kassow

Dieser Ordner lässt denselben Graphen (`gap/graphs/insert_v2`, nur RGB und SAM 3.1, kein Simulatorzustand)
auf dem echten Kassow KR1018 mit dem AG95 laufen. Der Graph bleibt unverändert. Ersetzt werden nur die sechs
`robot.*`-Befehle, die er aufruft.

| Datei | Inhalt |
|---|---|
| `backend.py` | **Die Schnittstelle, die du mit deinem Roboter-Code füllst** (`KassowBackend`, 5 Methoden) |
| `connector.py` | die sechs `robot.*`-Befehle auf dem Backend, mit Sicherheitsprüfungen |
| `run_real.py` | der Startbefehl: Trockenlauf, langsam mit Bestätigung, normal |
| `sim_backend.py` | Ersatz-Backend auf dem Twin, zum Testen ohne Hardware |

## Ablauf des Graphen (Stand 2026-11-25, 4. Version)

1. `look`: Overview-Bild, grobe Neigung.
2. `open`, dann `view_pose` + `approach`: Der Arm fährt zur **Blickpose** seitlich über der Schale (TCP etwa
   45 cm von der Schachtel, 60° von oben). Von dort sieht die Wrist-Kamera die große Fläche der Schachtel ganz.
3. `refine`: Die Neigung wird aus diesem Wrist-Bild bestimmt.
4. `plan`, `to_pregrasp`, `above`, `reach`, `close`, `pull`, `lift`, `check`: wie bisher.

**Abstand zur jev-Kamera (Sim, `run/probe_jev_clearance.py`):** Am nächsten kommt der Roboter ihr beim Anfahren
über das Fach (`insert_sg.over`): **10,4 cm** (33°) bzw. 12,5 cm (13°), mit Handgelenk (Glied 6) zum Kameragehäuse. An der Blickpose
sind es 20,6 cm. Modelliert sind Arm, Flansch, Abstandshalter, Greifer, Finger und Wrist-Kamera. Nicht modelliert
sind Kabel und Halterungsdetails. Bitte rio den Abstand zu Kamera und Ausleger mitprüfen lassen.

**Neu für rio:** Die Fahrt von Home zur Blickpose und von dort zur Vorgreifpose ist eine größere Bewegung
(bis etwa 1,7 rad an einem Gelenk). Die erste Fahrt bitte langsam und mit Bestätigung, und auf Kiste und
Kamerakabel achten.

## 1. Das Backend schreiben

Lege eine Datei an, z. B. `real/my_kassow.py`, mit einer Unterklasse von `KassowBackend`:

```python
from backend import KassowBackend

class MyKassow(KassowBackend):
    def joints(self):                     # 7 gemessene Gelenkwinkel [rad], Reihenfolge joint0..joint6
    def stream_joints(self, waypoints, hz):  # [N, 7] rad, ein Punkt alle 1/hz s, blockiert bis zur Ruhe
    def gripper_move(self, width_m, seconds):  # AG95 auf Öffnung width_m (0..0.095), blockiert
    def gripper_width(self):              # gemessene Öffnung [m]
    def image(self, camera):              # "overview" | "jev" | "wrist" -> RGB uint8 [480, 640, 3]
    def stop(self):                       # Arm anhalten (wird bei jedem Fehler aufgerufen)
```

- **Arm:** `stream_joints` bekommt eine dichte Gelenkbahn, 50 Hz mal `--speed`. Auf dem Kassow passt KORD-
  Streaming (Gelenkposition oder -geschwindigkeit, wie bei Teleop mit 100 Hz). Die Bahnen sind gerade
  TCP-Linien mit weichem Anfang und Ende.
- **Greifer:** Der Graph nutzt drei Öffnungen: **67 mm** (offen, vor dem Greifen und nach dem Ablegen),
  **7 mm** (zu, die 24 mm dicke Schachtel stoppt ihn) und **38 mm** (loslassen im Fach). AG95-Position in
  Promille = `width_m / 0.095 * 1000`. Die Kraft wählst du (leichter Karton, in der Sim hielt er mit wenig
  Kraft).
- **Kameras:** die drei RealSense-Farbströme, 640 × 480, wie kalibriert: overview `261222078043`,
  jev `262722073415` (die gedrehte Halterung vom 24.11.), wrist `112322070077`. Posen und Intrinsik kommen
  aus `assets/scene.json`. Die Wrist-Pose wird aus den gemessenen Gelenken berechnet.

## 2. Vor dem ersten Start prüfen

1. **TCP, Abstandshalter und Finger (2026-11-25).** Zwischen Flansch und AG95 sitzen 17 mm Abstandshalter
   und 5 mm Kamerahalter, und die echten Finger sind etwa 30 mm länger als das Standardmodell (eure Messung:
   9 Zoll + 3 mm offen bis 10 Zoll + 3 mm zu). Der TCP liegt damit **242 mm vor dem Flansch** (`kin.py`, `TCP_OFFSET`). Im Modell sitzt der Greifer 22 mm weiter vorn, und die Finger sind 30 mm
   länger. Mit dem alten TCP (190 bzw. 212 mm) fuhr der Greifer entsprechend zu tief. Die 242 mm setzen
   voraus, dass auch die Pads 30 mm weiter vorn sitzen. Das bestätigt die Pad-Messung aus
   `TILT_DATA_REQUEST.md`. Ändert sich der Aufbau am Flansch, musst du `TCP_OFFSET` und `assets/kr1018.xml`
   (`ag95_spacer`, Fingerverlängerung über `run/apply_finger_extension.py`) anpassen.
2. **Lage des Roboters.** `assets/scene.json` → `robot.base_pose_work_surface`. Die Lage ist kalibriert,
   bei einem Umbau muss sie neu gemessen werden.
3. **Kinematik.** Das Modell nutzt die Kinematik-Kalibrierung eures Roboters (Kassow kincal, RUID 3726823544).
   Zur Prüfung: `forward_kinematics` mit den echten Gelenken muss dieselbe Flanschpose liefern wie der
   Kassow-Controller (auf < 1 mm).
4. **SAM 3.1.** Kamerabilder gehen an Metas API (`~/.config/sam3/api_key`). Klär vorher, ob das für Bilder
   aus eurer Zelle erlaubt ist.
5. **Startlage.** Der Arm steht in der Home-Pose der Demo (`scene.json` → `robot.home_q_sort`). Die Schachtel
   lehnt in der vorderen Tasche am Rand, der Stopper liegt dahinter, das Inlay steckt in der Kiste.

## 3. In Stufen testen

```bash
cd <twin-Ordner>          # kassow_sort_steckinlay
PY=../../../../.venv/bin/python

# Stufe 1: Trockenlauf. Nichts bewegt sich. Kameras und Gelenke werden gelesen, jede Bahn wird geplant,
#          geprüft und angezeigt (Ziel-TCP, tiefster TCP, Dauer).
$PY real/run_real.py --backend my_kassow:MyKassow

# Stufe 2: langsam (30 %), jede Bewegung mit Enter bestätigen, Hand am Not-Aus
$PY real/run_real.py --backend my_kassow:MyKassow --move --speed 0.3

# Stufe 3: volles Tempo des Graphen, ohne Rückfragen
$PY real/run_real.py --backend my_kassow:MyKassow --move --speed 1 --no-confirm
```

Im Trockenlauf bewegt sich der Arm nicht. Die Wrist-Kamera sieht deshalb nicht von der Vorgreifpose aus,
die Feinmessung behält dann die Schätzung der Overview-Kamera. Das ist so gewollt.

**Sicherheitsprüfungen** (`connector.py`), bevor eine Bahn den Roboter erreicht:
- Der erste Bahnpunkt darf höchstens 0,05 rad von den gemessenen Gelenken entfernt sein.
- Alle Punkte müssen in den Gelenkgrenzen liegen.
- Kein Gelenk dreht schneller als 0,8 rad/s. Eine schnellere Bahn wird langsamer abgefahren, der Weg bleibt gleich.
- Der TCP bleibt mindestens 20 mm über der Tischplatte (`--min-tcp-z`).

Verletzt eine Bahn eine Prüfung, bricht der Lauf ab, bevor sich etwas bewegt.

**Ausgaben:** `run/perception_real/*.png` zeigt, was SAM in jedem Bild gefunden hat. Das solltest du nach
Stufe 1 ansehen. `run/real_trace/<Zeit>/` enthält jeden Knoten mit seinen Ein- und Ausgaben.

## 4. Ohne Hardware testen

```bash
$PY real/run_real.py --backend sim_backend:SimBackend --episode 50 --move --speed 1 --no-confirm
```

Das läuft über denselben Anschluss. Die Bilder kommen aus dem Twin, der Arm wird kinematisch gesetzt (ohne
Physik). Die Schachtel wird dabei nicht mitgenommen. Der Test prüft also nur Anschluss, Wahrnehmung,
Planung und Prüfungen, nicht ob das Einsetzen gelingt. Das messen die Twin-Läufe (`gap/batch.py`).

## 5. Was knapp ist (aus der Simulation)

- **Fingerabstand zum Schalenrand** beim Greifen: Ab 23° greift der Graph höher an der Kante. Geplant sind
  mindestens 22 mm (bei 33°), mehr bei flacherer Schachtel.
- **Neigung:** Die Wrist-Schätzung zählt nur, wenn sie höchstens 5° von der Overview abweicht.
- **Wand a beim Ablegen:** Die Schachtel sitzt meist 1,5–1,9 mm in Wand a (die Pappe gibt nach).
- **Keine Wiederholung:** Jeder Fehler (SAM findet nichts, IK scheitert, Griff leer) bricht den Lauf ab.
  Es gibt keinen zweiten Versuch.
