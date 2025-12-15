### Instalation
```bash
uv sync
```

### Usage
```bash
source .venv/bin/activate
```
#### Preprocess
```bash
python src/l13_iris/preprocess.py
```

#### Train
Saves model to models/model.pkl
```bash
python src/l13_iris/train.py
```

#### Evaluate
Saves metrics to data/processed/evaluation/
```bash
python src/l13_iris/evaluate.py
```