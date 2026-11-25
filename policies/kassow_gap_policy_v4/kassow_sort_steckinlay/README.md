# Kartonsortieren mit dem Kassow KR1018 und dem AG95

Der siebenachsige Kassow greift eine hochkant stehende Schachtel aus der schwarzen Schaumstoffaufnahme und setzt sie in eines von drei Fächern der grauen Kiste. Die Kiste ist um 17,1° geneigt. Ihr Einsatz besteht aus vier längs geschlitzten Kartonwänden und einem Querstreifen. Der Einsatz kann auf dem Boden rutschen, und seine Flügel können beim Einführen der Schachtel seitlich um ihre senkrechten Steckkanten schwenken. Die Finger halten die Schachtel durch Kontakt und Reibung.

## Im Browser ausprobieren

Auf dem Simulationsserver im SSH-Terminal ausführen:

```bash
cd /home/hme2lo/robosimstudio/examples/live/twins/kassow_sort_steckinlay
./starten
```

Auf dem **eigenen Rechner** ein zweites Terminal öffnen. Für `DEIN_SERVER` denselben Host wie beim normalen SSH-Login einsetzen und dieses Terminal offen lassen:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18082:127.0.0.1:8082 hme2lo@DEIN_SERVER
```

Im Browser [die Simulation öffnen](http://127.0.0.1:18082). **Reset → Run Space 1** zeigt den vollständigen Sortiervorgang. **Run Space 2** und **Run Space 3** verwenden die benachbarten Fächer auf derselben Seite des Querstreifens. Vor jedem Versuch **Reset** drücken. **Run Inlay setzen lassen** zeigt, wie sich der lose Einsatz unter der Schwerkraft setzt.

Die Seite startet pausiert. **Pause** hält die laufende Simulation an. Nach **Stop server** startet `./starten` sie wieder. Für die gewöhnliche 3D-Ansicht bleibt **View → World model** ausgeschaltet. Unter **Cameras → Live render** stehen die Sensorbilder und die zusätzliche **Gesamtansicht** bereit.

## Eine Referenzepisode ausführen und aufzeichnen

Die folgenden Befehle im Twin-Verzeichnis auf dem Server ausführen. Das lokale `./ctl` bedient dieselbe Instanz wie die Browserseite. Der folgende Lauf schreibt das Wrist-Video nach `run/fach1_wrist.mp4` und die zugehörigen Frame-Daten nach `run/fach1_wrist.json`. Für weitere Aufnahmen einen neuen Namen wählen.

```bash
./ctl reset
./ctl play "Space 1" --camera wrist --record fach1_wrist --wait
./ctl eval "placement(sim, 1)"
./ctl snapshot --camera jev --out run/fach1_jev.png
```

Für automatisierte Versuche ohne Browser oder laufenden Server gibt es einen kürzeren Weg. Der folgende Aufruf verwendet die bereits eingerichtete Python-Umgebung dieses Checkouts. Ohne `--space` prüft er alle drei Fächer. Der Exitcode ist 0, wenn alle angeforderten Ablagen bestehen.

```bash
../../../../.venv/bin/python verify.py --device cpu --space 1
```

## Einen eigenen Agenten anbinden

Für eigene Versuche mit `scene.build(...)` eine **eigene Instanz** erzeugen. Sie hat ihren eigenen Roboterzustand und kann unabhängig von der Browserseite zurückgesetzt und gesteuert werden. Die folgenden Beispiele laufen auf diesem Server im selben Twin-Verzeichnis. Einmal im SSH-Terminal die Umgebung aktivieren:

```bash
source ../../../../.venv/bin/activate
export ROBOSIMSTUDIO_RENDERER=gl MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
```

### Eine Aktion senden und die Beobachtung lesen

Der Modus `joint_position` nimmt acht Werte entgegen. Die ersten sieben sind **absolute Sollwinkel in Radiant** für `joint0` bis `joint6` in dieser Reihenfolge. Der letzte Wert steuert den AG95 von **0 = offen** bis **1 = geschlossen**. Ein Aufruf von `sim.step(action)` bewegt die Simulation um einen Regeltakt von **20 ms**. Für eine längere Bewegung den Sollwert über mehrere Takte halten oder eine Folge von Sollwerten schicken.

Dieses vollständige Beispiel dreht das erste Gelenk um 0,04 rad gegenüber dem Startwert, fährt den Greifer halb zu und liest anschließend die drei Kameras im selben Simulationszustand aus. Es speichert ein Wrist-Bild und die zugehörige Tiefenkarte im aktuellen Verzeichnis.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
from PIL import Image
from scene import scene

sim = scene.build(device="cpu", control_mode="joint_position")
try:
    sim.reset()
    arm = sim.arm("kassow")
    indices = list(arm.arm_coords)
    q_start = sim.state.joint_q.numpy()[indices].copy()
    action = sim.idle_action().copy()
    action[0] = q_start[0] + 0.04
    action[7] = 0.5
    for _ in range(25):
        obs, reward, terminated, truncated, info = sim.step(action)

    q_ist = sim.state.joint_q.numpy()[indices]
    print("Simulationszeit [s]", sim.sim_time)
    print("Gemessene Gelenkbewegung [rad]", q_ist - q_start)
    sim.sync()
    for name in ("wrist", "overview", "jev"):
        frame = sim.render(name, channels=("rgb", "depth"))
        print(name, frame["rgb"].shape, frame["depth"].shape)
        if name == "wrist":
            Image.fromarray(frame["rgb"]).save(Path("wrist_rgb.png"))
            np.save("wrist_depth_m.npy", frame["depth"])
finally:
    sim.close()
PY
```

| Kameraname | Beobachtung |
| --- | --- |
| `wrist` | Mitfahrende RealSense am Greifer. Im Bild sind die Finger, das Greifgut und beim Einsetzen die nahen Fachwände sichtbar. |
| `overview` | Feste RealSense mit schrägem Blick auf die Arbeitsfläche. |
| `jev` | Feste RealSense am Ausleger über der Kiste. |
| `Gesamtansicht` | Zusätzlicher Beobachterblick auf die ganze Zelle. |
| `phone` | Perspektive für den Vergleich mit dem Handyvideo. |

Die drei RealSense-Kameras liefern mit OpenGL **RGB** als `uint8` mit Form `(480, 640, 3)` in der Reihenfolge Rot, Grün, Blau. **Tiefe** ist `float32` mit Form `(480, 640)`, in Metern entlang der optischen Achse. Null kennzeichnet Pixel ohne gültigen Treffer. Wer ausschließlich Farbe benötigt, verwendet `sim.render("wrist")["rgb"]`. Für eine Bild-Policy alle gewünschten Kameras zwischen zwei Aufrufen von `step` lesen. So gehören Bilder und Gelenkmessung zum selben Zeitpunkt. Intrinsik und Einbaupose stehen in der [Kalibrierdatei](assets/scene.json).

### Den Greifer kartesisch bewegen

Für eine Bewegung im Raum unterstützt dieselbe Instanz den Modus `ee_pose_abs`. Die Aktion enthält Weltposition `(x, y, z)` in Metern, Orientierung als Quaternion `(qx, qy, qz, qw)` und den normierten Greiferwert. Zielpunkt ist der TCP des AG95, in dieser Szene 0,19 m entlang der lokalen Z-Achse des Flansches. Die Tischoberfläche liegt bei Welt-Z = 0,9144 m.

Diesen Ausschnitt in einer aufgebauten, zurückgesetzten Instanz `sim` ausführen. Er hebt den TCP bei gleicher Orientierung um 15 mm an. Die aktuelle Pose als Ausgangspunkt zu lesen erhält die Orientierung und die seitliche Position.

```python
sim.use_control("ee_pose_abs")
target = sim.idle_action().copy()
target[2] += 0.015
for _ in range(25):
    sim.step(target)
position_m, quat_xyzw = sim.arm("kassow").ee_pose(sim.state)
print(position_m, quat_xyzw)
```

Für die nächste gelenkbasierte Episode mit `sim.use_control("joint_position")` wieder auf Gelenksollwerte umschalten. Beide Aktionsvektoren haben acht Einträge mit unterschiedlichen Bedeutungen.

### Eine Sortierstrategie üben und bewerten

1. Ein Zielfach `space` aus `1, 2, 3` wählen und die Episode mit `sim.reset()` beginnen.
2. Bilder und Gelenkstellungen lesen. Die eigene Policy bekommt diese Beobachtung und die Fachnummer und gibt einen achtwertigen Sollvektor zurück. Diesen mit `sim.step(action)` anwenden und bis zur Freigabe oder einem selbst gewählten Zeitlimit wiederholen.
3. Nach dem Öffnen des Greifers die Schachtel zur Ruhe kommen lassen. `placement(sim, space)["success"]` ist die Fachprüfung. Sie vergleicht die acht Kartonecken mit den **aktuellen** Fachwänden und prüft Lage, Orientierung und Geschwindigkeit. Für die Diagnose liefert sie unter anderem `wall_clearance_mm`, `tilt_deg` und `speed_m_s`. Ein negativer Wandabstand bezeichnet eine rechnerische Eindringung.
4. Für das Training mit Kamerabildern die simulierte Objektpose `sim["fan_box"].pose` und die wahren Fachwände der Auswertung vorbehalten. Die mitgelieferte Referenzroutine nutzt diese Informationen für die letzte Ausrichtung. Ihr Erfolg dient als Vergleichswert für eine eigene Bild-Policy.

So lässt sich eine vollständige Referenzepisode unmittelbar in Python auswerten. Den Generator bis zum Ende durchlaufen, damit die Freigabe und das Setzen der Schachtel in die Bewertung eingehen:

```bash
python - <<'PY'
from scene import scene, replay, placement

sim = scene.build(device="cpu", control_mode="joint_position")
try:
    space = 1
    sim.reset()
    for _ in replay(sim, space):
        pass
    result = placement(sim, space)
    print(result)
    assert result["success"], result
finally:
    sim.close()
PY
```

Fach 1 nutzt die aufgezeichnete Teleoperation als Referenz. Für Fach 2 und 3 sind die Anfahrten abgeleitet. Die Szene, Routinen und Erfolgskriterien stehen in [scene.py](scene.py), die letzte kartesische Ausrichtung per inverser Kinematik in [insertion.py](insertion.py). Die [Referenztrajektorie mit Gelenkwinkeln und Greiferdaten](ref/demo/sort_traj_0000/trajectory.csv), der [Vergleich mit LeRobot-Episode 87](run/wrist_episode87.jpg) und der [Bericht zu Modellannahmen, Scharnierverhalten und Kontaktprüfungen](REPORT.md) ergänzen die Beispiele.
