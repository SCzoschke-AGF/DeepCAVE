
- Configuratoin analyse: Un-/Abhängigkeit einzelner Parameter von anderen Parametern (zB wenn ich sehe PAR1 hat einen Sweet Spot, ist das vllt Konfundiert weil es immer nur zusammen mit einem bestimmten performance-relevanten Wert bei einem anderen Parameter zusammen aufgetaucht ist)


- Ab welcher Trialzahl kann man die KDE auch auf Top 10 vs Top 90 laufen lassen?

### modelinspektionsmöglichkeiten xgboost

Das lässt sich auch vollständig extrahieren XGBoost bietet dafür eine sehr praktische Schnittstelle:

booster = model.get_booster()
trees = booster.trees_to_dataframe()

Du erhältst einen DataFrame mit einer Zeile pro Knoten und unter anderem folgenden Informationen:

Tree	Node	Feature	Split	Yes	No
0	0	Alter	45	0-1	0-2
0	1	Haushaltsgröße	3	0-3	0-4
0	2	Smart-TV	–	0-5	0-6
0	3	Leaf	–	–	–

Damit könntest du sehr interessante Analysen durchführen:
- Feature Utilization: Welche Merkmale werden überhaupt verwendet?
- Split Depth: Welche Merkmale werden bevorzugt früh oder spät innerhalb eines Baumes verwendet?
- Feature Co-occurrence: Welche Merkmale treten gemeinsam innerhalb eines Baumes auf?
- Path Co-occurrence: Welche Merkmale werden entlang desselben Entscheidungspfades verwendet?
- Feature Usage over Boosting Iterations: Welche Merkmale werden in frühen und welche in späteren Bäumen verwendet?
- Split Threshold Distribution: An welchen Merkmalswerten wird bevorzugt gesplittet?

Und für deine Rashomon Set Analysis eröffnet das noch eine weitere Dimension: Zwei nahezu gleich erfolgreiche Modelle können vollkommen unterschiedliche interne Entscheidungsstrukturen besitzen, selbst wenn sie mit identischen Hyperparametern trainiert wurden.