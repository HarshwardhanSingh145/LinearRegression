# Linear Regression Agent

Step-by-step interactive **Linear Regression** assistant for JupyterLab/Python, plus a Streamlit ML pipeline dashboard.

## Install on Any Computer

```bash
pip install git+https://github.com/HarshwardhanSingh145/LinearRegression.git
```

## Calling Code

```python
from regression_agent import launch

agent = launch('sample_data.csv')  # Replace with your CSV file path
```

### Shortcuts

- `agent.next()` — Print the next step's code
- `agent.of()` — Overfitting diagnosis & Ridge/Lasso fix
- `agent.uf()` — Underfitting diagnosis & Polynomial Features fix
- `agent.fe()` — Automated Feature Engineering (`AutoFeatureEngineer`)

## Run the Streamlit App

```bash
streamlit run app.py
```

## Run Tests

```bash
pytest -v
```
