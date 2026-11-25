# Kassow GaP-Policy (`insert_v2`): Schachtel in Fach 1, Stand 2026-11-25 (3. Version, nach den echten Läufen)

- `kassow_sort_steckinlay/` ist der Twin-Ordner für RoboSimStudio: Szene, Assets, Kalibrierung.
- `kassow_sort_steckinlay/gap/` enthält die Policy: Graph `graphs/insert_v2` (nur RGB, SAM 3.1),
  Wahrnehmung, Kalibrierungswissen und die Runner für die Simulation.
- **`kassow_sort_steckinlay/real/` ist für den echten Roboter. Dort anfangen:
  `kassow_sort_steckinlay/real/README.md`.**

## Kurz

1. Umgebung wie bisher (RoboSimStudio-Repo mit `uv sync --extra gap`, `meta-sam-parser`, SAM-3.1-Schlüssel in
   `~/.config/sam3/api_key`). Den Ordner `kassow_sort_steckinlay` nach
   `robosimstudio/examples/live/twins/` legen.
2. In `real/` ein eigenes Backend schreiben (`backend.py`, 5 Methoden: Gelenke lesen, Gelenkbahn
   abfahren, Greifer setzen und lesen, Kamerabild).
3. Test ohne Hardware: `real/run_real.py --backend sim_backend:SimBackend --episode 50 --move --no-confirm`.
4. Am Roboter in Stufen: Trockenlauf → langsam mit Bestätigung → volles Tempo (siehe `real/README.md`).

## Neu gegenüber `kassow_gap_package` vom 24.11.

- **Schale:** Der Vorderrand ist 3/4 Zoll (19 mm) dick, die Schachtel lehnt an seiner Innenkante. Ein
  aufrechter Schaum-Stopper hinter der unteren Kante bestimmt die Neigung (13°–33°) und damit, wie weit sie
  herausragt (`scene.py`: `stopper_face_y`, `tilt_for_stopper`). Zelle `kassow_sort_cell_v5`.
- **Kamera jev:** neu kalibriert (gedrehte Halterung). Die Zusatzdrehung in der Task ist 0. Der Hinweis
  „−10°“ im alten SETUP gilt nicht mehr.
- **Echter Roboter:** Ordner `real/` (Anschluss mit Sicherheitsprüfungen, Trockenlauf, Test-Backend).
- **Roboter wie in echt:** Die Kinematik-Kalibrierung eures Kassow (RUID 3726823544) ist eingebaut. Der AG95 sitzt
  22 mm vor dem Flansch (17 mm Abstandshalter + 5 mm Kamerahalter), der TCP liegt bei **0,212 m** statt 0,19 m.
  Die alten 0,19 m waren der Grund, warum der Greifer am echten Aufbau 22 mm zu tief fuhr und am Schalenrand
  anstieß.
- **Neigungsschätzung repariert** (Verdeckung durch die Schalenwände per Tiefentest pro Pixel): Overview
  allein 0,4–1,3° daneben statt bis 3,6°.
- **Ergebnisse und offene Punkte:** `gap/README.md`, Bedenken 23–27.

## Nach den echten Läufen vom 25.11. (3. Version)

- **Wrist-Feinmessung:** Die Wrist-Schätzung zählt nur, wenn sie höchstens 5° von der Overview abweicht. Sonst
  gilt die Overview. Das behebt den Fehler aus Lauf 3: Bei steiler Schachtel wurde die leere Tasche segmentiert.
- **SAM-Masken:** Sie werden auf die sichtbare Kontur der Schachtel beschnitten. Das behebt Lauf 1, wo die Maske
  in die Schalenwand lief.
- **Abstand zum Rand:** Ab 23° greift der Graph höher an der Kante, bei 33° um 9 mm. In der Sim bleiben bei 33°
  jetzt 22,5 mm Abstand zum Rand (vorher 11 mm, rio verlangt 15 mm).
