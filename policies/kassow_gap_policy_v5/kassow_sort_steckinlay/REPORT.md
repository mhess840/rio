# Kassow KR1018 mit losem Steckinlay

Diese Variante verwendet die Roboter-, Greifer-, Aufnahme- und Kalibrierdaten des ursprünglichen Twins. Die bisherige Szene läuft auf Port 8080. Eine auf Dateiebene verifizierte Sicherung liegt unter [kassow_sort_original.tar.gz](run/kassow_sort_original.tar.gz). Sie enthält auch die ursprünglichen Messberichte und Aufnahmen.

## Öffnen und bedienen

Auf dem Server startet `./starten` in diesem Verzeichnis den Twin auf Port 8082 mit CPU-MuJoCo und OpenGL. Auf dem eigenen Rechner `ssh -N -L 8082:127.0.0.1:8082 hme2lo@DEIN_SERVER` ausführen und im Browser `http://localhost:8082` öffnen. Der Server startet pausiert.

* **Inlay setzen lassen** setzt die Szene zurück und zeigt 1,5 simulierte Sekunden unter Schwerkraft bei ruhendem Arm.
* **Reset**, danach **Space 1**, **Space 2** oder **Space 3** spielt den jeweiligen Sortiervorgang. Vor jedem neuen Versuch zurücksetzen.
* **Cameras → Live render** zeigt die Sensorbilder. Unter **Camera → all** erscheinen zuerst **Gesamtansicht**, **jev** und **wrist**. Das RGB-Bild **Gesamtansicht** zeigt die Zelle auch unabhängig von der interaktiven 3D-Darstellung. **View → World model** ist beim Start ausgeschaltet. Durch Auswahl eines Namens lässt sich die betreffende Kamera einzeln ansehen. **Camera gizmo** zeigt die ausgewählten Sichtkegel in der 3D-Szene.

## Steckinlay

Im [Handvideo](ref/november/inlay.mp4) schwenken die freien Enden in der Draufsicht um den Querstreifen. Besonders gut sieht man das zwischen 0 und 6,4 s am zweiten rechten Flügel von hinten. Mit vier von Hand markierten Randpunkten zur perspektivischen Entzerrung beträgt die Ausrichtung seiner Oberkante gegenüber der Kistenbreite ungefähr −23° und −2°. Der Winkel ist wegen Handverdeckung, Perspektive und unterschiedlicher Höhe von Rand und Kartonkante nur näherungsweise bestimmbar. [Bildmessung](run/inlay_video_messung.json). Die unten rechts beschädigte Stelle wurde bei der Beurteilung intakter Scharniere ausgespart. [Einzelbilder](run/hochkant_ref.jpg).

Der Einsatz liegt frei auf dem um 17,1° geneigten Kistenboden. Vier längs geschlitzte Wände greifen in einen quer geschlitzten Steg. Die äußeren Abschnitte jedes Längsstreifens schwenken um durchgehende, zur Kiste senkrechte Achsen an beiden Kanten des 18 mm breiten mittleren Laschenbereichs, jeweils 9 mm neben der Kreuzungsmitte. Die mittleren Laschen bleiben im Querstreifen gefangen, mit begrenztem passivem Winkelspiel von ±4°. Die Verbindung ist eine mechanische Näherung mit Gelenken und geschlitzten Kollisionsflächen. Herausziehen, Einreißen und dauerhaftes Knicken wären eigene Materialvorgänge. Für alle vier Wände wurde intakte Wellpappe angenommen.

Die Wandhöhe beträgt 140 mm, die angenommene Dicke 3,6 mm, die Schlitzbreite 6 mm, die Teilung 75 mm und der Reibwert am Boden 0,24. Für die senkrechten Gelenke wurden 0,14 N·m/rad Steifigkeit und 0,008 N·m·s/rad Dämpfung angesetzt. Im Handvideo fehlt eine Kraftmessung. Für den separaten Schubversuch wurde die Kraft so gewählt, dass der Flügel relativ zur Kiste etwa den beobachteten Weg zurücklegt. Bei 0,365 N für 0,6 s, 240 mm neben der Achse, dreht seine Oberkante von −9,2° auf +12,9°. Im Versuch mit 0,48 N betrug der Ausschlag rund 35°, davon 21° an der Lasche. Der Vergleich trifft die Bewegungsspanne der Aufnahme. Die absolute Anfangsstellung weicht um rund 14° ab und die tatsächliche Handkraft bleibt unbekannt. Ober- und Unterkante bleiben übereinander. Diese Prüfkraft kommt ausschließlich im Prüfskript vor. [Schubversuch in halber Geschwindigkeit](run/scharnierprobe.mp4).

Der automatische Ruhetest meldet 14,3 mm Setzbewegung des losen Einsatzes in den ersten 60 Schritten. Das entspricht dem gewünschten Verhalten beim Start auf der schiefen Ebene. Beim Sortieren liest der Roboter beide Fachwände und richtet den gehaltenen Karton auf ihre Mitte aus. Alle drei Fachprüfungen bestanden. Nach dem Loslassen betrugen die Kartonneigungen 4,1°, 5,5° und 5,5° gegenüber der Kistennormalen. Die größte numerische Eindringung an einer Kartonecke war 1,1 mm. [Ablagetests](run/test_tabs.log).

## Wrist-Kamera

Das sichtbare D435i-Gehäuse wurde im Flanschsystem um 55,5 mm auf die Mittelebene zwischen den Backen versetzt. Orientierung, seitlicher Montageabstand vom Flansch, optischer Ursprung und Intrinsik der Kameras wurden beibehalten. Die zusätzliche virtuelle Perspektive **Gesamtansicht** dient der Bedienung, **phone** dem Videoreferenzvergleich. Die kalibrierten Sensoren heißen **wrist**, **overview** und **jev**.

Der Vergleich verwendet [Episode 87](ref/november/wrist.mp4) mit 640 × 480 Pixeln und 20 Bildern/s. Der automatische Handvergleich lokalisiert den sichtbaren Greifer bei 66 % der Bildbreite und 92 % der Bildhöhe, im Modell bei 68 % und 94 %. Die Silhouettenüberlappung beträgt 0,35. Im Startbild liegt der Kistenrand in der Simulation weiter rechts. Da der simulierte Roboter der Oktober-Trajektorie folgt, sind die Vergleichsbilder nach Handlungsphase gepaart. Eine exakte Extrinsik lässt sich daraus allein nicht bestimmen. [Bildpaare](run/wrist_episode87.jpg) und [Silhouettenprüfung](run/check.json).

Die Registrierung der Oktober-Vorrichtungen, der synthetisierte Zugang zu Fach 2 und 3 sowie die vereinfachten Oberflächen und Hintergründe sind im [Bericht des Ausgangsstands](../kassow_sort/REPORT.md) beschrieben. Der unmittelbar vorherige Stand des Inlay-Modells liegt unter `run/vor_hochkant/`.

Die [Kontaktprüfung](run/physics.json) für Fach 1 bestand. Mit offenen Fingern blieb die Schachtel in der Aufnahme. Mit festgehaltenem Arm setzte sie sich dort um 2,8 mm. Mit begrenzter Reibung und mit doppelter Schachtelmasse gelang die Ablage. Die simulierte Greifkraft betrug im Median 48,4 N. Ein separater Vergleich mit gemessenen Servokennlinien des Kassow liegt nicht vor.
