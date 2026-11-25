# Kassow GaP-Policy (`insert_v2`): Schachtel in Fach 1, Stand 2026-11-25 (5. Version)

- `kassow_sort_steckinlay/` ist der Twin-Ordner für RoboSimStudio: Szene, Assets, Kalibrierung.
- `kassow_sort_steckinlay/gap/` enthält die Policy: Graph `graphs/insert_v2` (nur RGB, SAM 3.1),
  Wahrnehmung, Kalibrierungswissen und die Runner für die Simulation.
- **`kassow_sort_steckinlay/real/` ist für den echten Roboter. Dort anfangen:
  `kassow_sort_steckinlay/real/README.md`.**

## Neu in der 5. Version

- **Overview-Kamera neu kalibriert:** rios Kalibrierung vom 25.11. 14:46 (`ref/calibration/overview_20261125.json`) steht
  jetzt in `assets/scene.json`. Die Kamera hatte sich über Nacht um knapp 1° gedreht.

## Neu in der 4. Version

- **Blickpose für die Wrist-Kamera:** Nach dem Overview-Bild fährt der Arm zu einer festen Pose seitlich
  über der Schale (TCP etwa 45 cm von der Schachtel, 60° von oben, `scripts/view_pose.py`). Von dort sieht
  die Wrist-Kamera die große Fläche der Schachtel ganz. Die Neigung kommt aus diesem Bild, danach geht es
  zur Vorgreifpose. Bilder der Ansicht: `run/view_pose_0.jpg`.
  - Sim, 6 Seeds: alle erfolgreich, Neigung auf 0,0–0,5° (vorher bis 1,3°, am echten Aufbau unbrauchbar).
  - Keine Berührung mit Kiste oder Schale auf dem Weg dorthin (Seeds 13° und 33°).
  - **Für den ersten echten Lauf:** Die Fahrt zur Blickpose ist größer als bisher (bis etwa 1,7 rad an einem
    Gelenk). Bitte langsam fahren, jede Bewegung bestätigen und auf Kiste und Kabel achten.
- **Längere Finger:** Die echten Finger sind etwa 30 mm länger als das Standardmodell (eure Messung). Sie sind
  im Modell verlängert, der **TCP liegt jetzt bei 0,242 m** (vorher 0,212 m). Das setzt voraus, dass auch
  die Pads 30 mm weiter vorn sitzen. Bitte mit der Pad-Messung bestätigen (`TILT_DATA_REQUEST.md`).
- Weiterhin: Die Wrist-Schätzung wird nur übernommen, wenn sie gut zum Bild passt. SAM-Masken werden auf die
  sichtbare Kontur beschnitten. Bei flacher Schachtel greift der Graph höher. Kalibrierte Kinematik, 22 mm
  Abstandshalter.

## Kurz

1. `kassow_sort_steckinlay` nach `robosimstudio/examples/live/twins/` legen. Den SAM-3.1-Schlüssel separat in
   `~/.config/sam3/api_key` ablegen.
2. Test ohne Hardware: `real/run_real.py --backend sim_backend:SimBackend --episode 50 --move --no-confirm`.
3. Am Roboter in Stufen: Trockenlauf → langsam mit Bestätigung → volles Tempo (`real/README.md`).

Ergebnisse und offene Punkte: `gap/README.md`, Bedenken 23–29.
