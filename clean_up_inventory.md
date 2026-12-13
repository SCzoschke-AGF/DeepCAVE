# DeepCAVE – Inventar für die Bereinigung

## Umsetzung am 13.12.2026

Alle in den Abschnitten 1 bis 3 aufgeführten Kandidaten wurden entfernt. Die acht Plugins sind in den 15 Modulen bereits enthalten. Dazu kamen zwei Dateien, deren letzte produktive Abhängigkeiten mit der Bereinigung entfielen. Insgesamt wurden damit 17 Python-Dateien unter `deepcave/` entfernt.

- `configuration_neighborhood.py` entfällt vollständig. Der Cache-Reset in `layouts/general.py` ruft jetzt direkt `clear_normalized_trial_cache` auf.
- `coverage_forecast_views.py` entfällt zusammen mit der alten Darstellung. Die Berechnung in `evaluators/coverage_forecast.py` bleibt erhalten.
- `plugins/cost_efficiency.py` enthält weiterhin die gemeinsam genutzten Diagrammfunktionen. Die Klasse `CostEfficiency` entfällt.
- Die direkten Abhängigkeiten `gplearn`, `sympy` und `pyPDPPartitioner` entfallen. Betroffene Beispiele, Tests, CSS-Regeln und Dokumentationsseiten wurden bereinigt.
- Externe Skripte und eigene Konfigurationen, die entfernte Module oder öffentliche Methoden importieren, müssen angepasst werden. Die beiden Cache-Funktionen aus dem letzten Abschnitt bleiben verfügbar.

### Prüfung nach der Änderung

Alle 124 verbliebenen Python-Dateien unter `deepcave/` sind im statischen Importgraphen erreichbar. `git diff --check` meldete keine Fehler.

Der vollständige Testlauf ergab 1.230 bestandene, 11 fehlgeschlagene und einen übersprungenen Test. Dieselben 11 Tests scheiterten bereits vor der Bereinigung. Der vorherige Importfehler in `test_combinatorial_views.py` entfiel mit der Umstellung auf die aktuelle Abdeckungsanzeige. Durch den Wegfall der Tests für entfernte Funktionen sind die Gesamtzahlen nur eingeschränkt vergleichbar. Die Laufzeit der App wurde nicht gemessen.

## Ursprüngliche Analyse vor der Bereinigung

Stand 13.12.2026 · Commit `2033278`. Alle folgenden Angaben und Empfehlungen beziehen sich auf diesen Stand.

Die beiden privaten Funktionen und die Konstante in Abschnitt 1 haben keine erkennbaren Nutzer. Für eine Bereinigung mit möglichst geringem Risiko würde ich dort anfangen. Der größte Teil der nicht erreichbaren Module entfällt auf acht deaktivierte Plugins samt Abhängigkeiten. Deren Entfernung hätte Folgen für Tests und teilweise für die Python-API.

Für die drei ersten Kandidaten ist keine Änderung an den ausgeführten Analysen, Dash-Callbacks oder Cache-Zugriffen zu erwarten. **Identische Performance ist nicht nachgewiesen.** Auch das Entfernen ungenutzter Definitionen aus geladenen Modulen kann Importzeit und Speicherverbrauch geringfügig verändern. Es gab keinen Vorher-nachher-Benchmark.

## 1. Kleine Änderungen mit geringem Risiko

Alle Pfade in den Tabellen sind relativ zu `deepcave/`. Die Zeilen beziehen sich auf den oben genannten Commit.

| Fundstelle | Beleg und Umfang |
|---|---|
| `plugins/hyperparameter/hpo_planning.py:2122–2146` | `_control_matches_selection` vergleicht Reglerwerte mit der Auswahl. Nur die Definition gefunden, keine Callback-Registrierung. Die gemeinsam genutzte Funktion `_selection_metrics` behalten. |
| `plugins/hyperparameter/near_optimal_configurations.py:1716–1745` | `_trial_table` baut eine nicht eingebundene Dash-Tabelle. Der lokale Import `dash_table` und `TRIAL_TABLE_ID` in Zeile 78 werden nur dafür gebraucht. Auch die ID `near-optimal-trials` hat keine weiteren Treffer. Die Trial-Daten bleiben für Diagramme und die Auswahl ab Zeile 1407 erforderlich. Die gleichnamige Konstante in `configuration_neighborhood.py` gehört zu einer anderen Tabelle. |
| `plugins/hyperparameter/search_space_state.py:28` | Weder `PLANNED_SEARCH_SPACE_INTENT_TYPE` noch der Wert `planned-search-space-intent` tauchen andernorts auf. Nur die Konstante streichen. |

Nach einer Entfernung gezielt `test_hpo_planning.py`, `test_near_optimal_configurations.py` und `test_search_space_state.py` unter `tests/test_plugins/` ausführen.

## 2. Ganze Module außerhalb der Standard-App

Von 141 Python-Dateien unter `deepcave/` liegen **15 Dateien mit 5.624 Zeilen** außerhalb des statischen Importgraphen der App. Die Zahl enthält Kommentare, Leerzeilen und Paketdateien. Sie ist keine Schätzung für einen Geschwindigkeitsgewinn.

**Einzelkandidat** – `utils/docs.py:28` enthält den RST-Konverter `rst_to_md`. Im Repository findet sich weder ein Import des Moduls noch ein Aufruf. Die 87 Zeilen können aus Sicht der App entfallen. Vorher klären, ob externe Python-Nutzer die Funktion verwenden.

**Acht Plugins mit 14 Dateien einschließlich ihrer Abhängigkeiten** – Keines ist in [Config.PLUGINS](deepcave/config.py#L109) registriert. [test_global_objective.py](tests/test_plugins/test_global_objective.py#L4) importiert alle acht direkt. Ein isoliertes Löschen würde die Tests bereits beim Import unterbrechen. Für alle acht gibt es außerdem Seiten unter `docs/plugins/`.

| Plugin-Datei unter `plugins/` | Abhängigkeiten und weitere Nutzer |
|---|---|
| `budget/budget_correlation.py` | Einziges Plugin im Paket. Bei vollständiger Entfernung auch `plugins/budget/__init__.py` prüfen. |
| `hyperparameter/ablation_paths.py` | Einziger Plugin-Nutzer von `evaluators/ablation.py` und `evaluators/mo_ablation.py`. Beispiel `examples/api/ablation_paths.py` und Evaluator-Test `test_ablation.py`. |
| `hyperparameter/configuration_cube.py` | Kein weiterer produktiver Import gefunden. |
| `hyperparameter/parallel_coordinates.py` | Wird in `examples/api/parallel_coordinates.py` genutzt. |
| `hyperparameter/pdp.py` | Auch von `symbolic_explanations.py` importiert. Beispiel `examples/api/pdp.py` und Test `test_pdp.py`. |
| `hyperparameter/symbolic_explanations.py` | Einziger Importeur von `utils/symbolic_regression.py`. |
| `objective/pareto_front.py` | Kein weiterer produktiver Import gefunden. Die Pareto-Berechnungen in `utils/performance_cost.py` bleiben aktiv. |
| `summary/footprint.py` | Einziger Importeur von `evaluators/footprint.py`. Danach wären auch `sample_border_config` und `sample_random_config` in `utils/configspace.py` zu prüfen. |

**Gemeinsame Abhängigkeit** – `evaluators/epm/random_forest_surrogate.py` erst zusammen mit Ablation, PDP und Symbolic Explanations betrachten. Auch `test_random_forest_surrogate.py` und `test_ablation.py` importieren das Modul. Die übrigen Forest-Module bleiben in Gebrauch.

## 3. Ungenutzte Teile geladener Module

### Keine Aufrufer im Repository gefunden

Diese Namen sind öffentlich importierbar. Eine Entfernung kann externe Skripte oder eigene Plugins betreffen. Die umgebenden Module werden weiterhin geladen.

| Fundstelle | Kandidat und Abgrenzung |
|---|---|
| `utils/layout.py:68` | `render_table` enthält nur `pass`. `create_table` und der Pandas-Import bleiben erforderlich. |
| `utils/compression.py:38` | `JSON_DEFAULT_SEPARATORS` steht noch in der Modulbeschreibung. Beide Serialisierungspfade verwenden `JSON_DENSE_SEPARATORS`. |
| `plugins/hyperparameter/combinatorial_views.py:219–372` | `combinatorial_explanations` ist der einzige Nutzer von `forecast_details` aus `coverage_forecast_views.py:59`. Beide gemeinsam prüfen. Die aktiven Funktionen `combinatorial_view` und `combinatorial_resolution_detail` behalten. |
| `utils/styled_plotty.py:137,361` | `get_discrete_heatmap` und `get_hyperparameter_ticks_from_values`. Die ähnlich benannte Funktion `get_hyperparameter_ticks` bleibt in Gebrauch. |
| `utils/analysis_layout.py:120`, `utils/sensitivity.py:821`, `utils/util.py:166` | `add_colorbar_label`, `folds_figure` und `custom_round`. |
| `runs/__init__.py:369,1265`, `runs/handler.py:314` | `get_objective_name`, `encode_configs` und `get_selected_run_names` gehören zur Run-Schnittstelle. Nur bei bewusster API-Bereinigung entfernen. |
| `runs/exceptions.py:32` | `NotValidRunError` wird noch in den Docstrings von `runs/handler.py:470,518` genannt. Kein Auslösen oder Abfangen gefunden. |

### Nur aus Tests oder Smoke-Skripten referenziert

Diese Auswahl hat keine erkennbaren Aufrufer in der Standard-App. Vor einer Entfernung klären, welche getesteten Funktionen weiter unterstützt werden sollen.

| Datei | Kandidaten | Gegenprobe |
|---|---|---|
| `plugins/cost_efficiency.py:321` | Klasse `CostEfficiency` | `test_cost_efficiency.py`, `test_global_objective.py`, `test_run_overview.py`. Die Diagrammfunktionen nutzt `plugins/summary/run_overview.py:14` direkt. |
| `plugins/hyperparameter/configuration_neighborhood.py:652` | Klasse `ConfigurationNeighborhood` | `test_configuration_neighborhood.py`. Die App ruft über `layouts/general.py:680–694` weiterhin `clear_configuration_neighborhood_cache` auf. Dieser Aufruf leert den gemeinsamen Cache normalisierter Trials. |
| `plugins/hyperparameter/coverage_views.py` | `_overview`, `univariate_preview_figure`, `_univariate`, `_discrepancy_details`, `_baseline_details` | `test_search_space_coverage.py`. Die aktive Ansicht verwendet unter anderem `_univariate_overview`. |
| `plugins/hyperparameter/coverage_forecast_views.py` | `forecast_cell` und dessen Helfer `trial_count` | `test_search_space_coverage.py`. Erst nach Klärung von `forecast_details` aus der vorigen Tabelle ist die ganze Datei ein Kandidat. |
| `plugins/hyperparameter/near_optimal_configurations.py` | `_constraints_table`, `_cluster_detail` | `test_near_optimal_configurations.py` |
| `plugins/hyperparameter/hpo_planning.py` | `_updated_selection`, `_updated_top_trial_visibility` | `test_hpo_planning.py` |
| `plugins/hyperparameter/search_space_state.py` | `apply_planning_intent` | `test_search_space_state.py` |
| `utils/sensitivity.py` | `seed_distribution_figure`, `seed_mean_figure`, `seed_profile_figure` | `test_sensitivity_analysis.py` |
| `evaluators/performance_coverage.py` | `analyze_performance_distances`, `threshold_statistics` | `test_performance_coverage.py` |
| `evaluators/candidate_selection.py` | `select_hybrid_candidates` | `test_candidate_hybrid.py` |

## Prüfgrundlage und Grenzen

- Die Analyse folgt dem CLI-Einstieg in `setup.py`, den Startzielen in `deepcave/start.sh` (Server, Worker und Browseröffnung), der Paketinitialisierung und den Konfigurationen in `configs/`. Docker startet mit `configs/docker.py`. Lokal, Server und Docker erben dieselbe Liste mit 14 Plugins und acht Konvertern. Auch selten genutzte Konverter bleiben registriert.
- Die statische Python-Analyse berücksichtigt auch lokale und bedingte Imports. Definitionen wurden mit Namens- und Attributzugriffen, Tests und Beispielen abgeglichen. Für die ersten Kandidaten wurden zusätzlich Texttreffer und Komponenten-IDs geprüft. JavaScript und CSS können über Dash automatisch geladen werden. Fehlende Python-Imports rechtfertigen dort keine Löschung.
- Eigene Konfigurationen außerhalb des Repos, dynamisch gebildete Namen und externe API-Aufrufe bleiben offen. Cache-Funktionen wie `clear_rashomon_distance_cache` und `clear_near_optimal_importance_cache` sind trotz fehlender direkter Aufrufer aus der Löschempfehlung ausgenommen. Die zugehörigen Caches sind aktiv.
- Für eine spätere Performance-Prüfung mit derselben Optuna-Studie, identischen Einstellungen und gleicher Worker-Zahl jeweils vor und nach der Änderung Startzeit, Speicherbedarf und Callback-Laufzeiten bei kaltem und warmem Cache vergleichen. Gleiche Ergebnisdaten und unveränderte Cache-Nutzung separat prüfen.
