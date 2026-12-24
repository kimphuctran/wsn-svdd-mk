# SVDD met Mahalanobiskern

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Draadloze sensornetwerken · Evaluatie van archiefgegevens met Python

Bronvermelding

[Anomaly detection in wireless sensor networks via support vector data description with Mahalanobis kernels and discriminative adjustment](https://ieeexplore.ieee.org/abstract/document/8108030). 2017 4th NAFOSTED Conference on Information and Computer Science, pp. 7-12. IEEE, 2017.

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

De Python-implementatie gebruikt een gaussische kern na whitening met een geregulariseerde covariantiematrix. Bij deze kern met constante diagonaal levert het genormaliseerde duale probleem van de eenklasse-SVM de SVDD-gewichten. De gekwadrateerde afstand in de kenmerkruimte wordt expliciet berekend. Een heuristiek op basis van afstanden in normale gegevens bepaalt de kernbreedte. De oorspronkelijke discriminatieve MATLAB-correctie is niet exact gereconstrueerd.

Per sensor bepaalt een apart blok van 20% de drempel via een eindigesteekproefkwantiel, zonder gebruik van testlabels. De analyse gebruikt 3.000 trainingswaarnemingen, 16.438 kalibratiewaarnemingen en 13.955 gelabelde testwaarnemingen.

Nieuwe uitvoering met Python. De klassen in de gearchiveerde testgegevens zijn opvallend goed te scheiden. De toekomstige prestaties van de sensoren zijn daarmee niet vastgesteld. Mogelijke overlap tussen de historische trainings- en teststeekproeven is niet onafhankelijk gecontroleerd.

Steunvectoren van het opgeslagen model en gelabelde testwaarnemingen. Deze weergave reconstrueert de oorspronkelijke MATLAB-classificator niet.

## Resultaten reproduceren

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Python-resultaten](python/results/summary.json) · [ROC-curve en precisie-sensitiviteitscurve](python/results/benchmark.png) · [MATLAB-archief](docs/images/saved-model-inspection.png)
