# AskNews Topic Lab

Application Streamlit pour générer des sujets de forecasting à partir d’AskNews et d’OpenRouter, avec déduplication, filtrage par similarité, clustering et export CSV.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

## Fonctionnalités

- Recherche AskNews → sujets de base.
- Expansion par LLM via OpenRouter (modèles au choix).
- Déduplication et filtrage par similarité contre des sujets précédents.
- Clustering et sélection diversifiée.
- Randomisation optionnelle (Faker) et export CSV.

## Variables d’environnement

- `ASKNEWS_API_KEY`
- `OPENROUTER_API_KEY`

## Structure

- `app.py` : point d’entrée Streamlit + configuration UI.
- `pipeline.py` : logique principale.
- `pipeline_helpers.py` : helpers du pipeline.
- `asknews.py` : appels AskNews + topics seeds.
- `openrouter_client.py` : génération LLM.
- `previous_topics.py` : ingestion et similarité.
- `clustering.py` : clustering + sélection + randomisation.
- `utils.py` : helpers communs + export CSV.
