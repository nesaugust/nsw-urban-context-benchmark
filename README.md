# NSW Urban Context Benchmark

Tests whether language models can use weather, events, holidays, incidents and transport alerts to reason about activity in 24 NSW locations.

[Live app](https://nsw-urban-context-benchmark-a5ptesxhez9yypeycc4nzu.streamlit.app/) · Python, pandas, Streamlit, OpenAI and Groq APIs

![App](dashboard.png)

*Team capstone project, UNSW Sydney. **My contribution:** I led weather data preparation, developed the features for unusual conditions, and helped merge point-of-interest data.*

## 1. The problem

Traffic counts show *that* a street was quiet, not *why*. Rain, a public holiday or a train disruption can look the same in the numbers.

**Question:** when a language model is given this context, can it reason correctly about what is happening?

## 2. The data

| Layer | Source |
|---|---|
| Weather | Open-Meteo, NASA POWER, Bureau of Meteorology via Meteostat |
| Calendar | NSW public holidays and school terms |
| Events | Ticketmaster, plus a hand-built list of major events |
| Incidents | Transport for NSW crash data (2020–2024) and live hazards |
| Public transport | Transport for NSW service alerts |
| Activity | City of Sydney pedestrian counts, OpenStreetMap places, Massive-STEPS check-ins |

The 24 locations range from Sydney CBD and Parramatta to Broken Hill and Perisher. Columns are described in the [data dictionary](docs/data_dictionary.md).

## 3. Data cleaning

`scripts/02_clean_and_align_with_poi.py`:

1. Finds the real header row in each weather export and standardises column names.
2. Assigns each event, crash and hazard to its nearest study location.
3. Builds one row per location per hour from 2022 to 2026 (1,051,776 rows).
4. Joins every layer onto that table.
5. Adds features such as rain category, hot and cold days, weekends and peak hours.

The full table is too large for GitHub, so the repository includes a 48,000-row sample.

## 4. Data validation

`validate_benchmark.py` checks that all seven tasks are present, sizes match the summary, IDs are unique, multiple-choice items have four options and an answer from A to D, and the sample has one row per location and hour. All structural checks pass.

It also reports three **known issues** in the published benchmark files:

| Issue | Extent | Effect |
|---|---|---|
| Missing temperature was stored as 0 °C | All 880 items in tasks 1, 2, 4 and 6 | Every hour is described as "cold (0 °C)" |
| Tied regions still have one "correct" answer | 12 of 100 items in task 3 | Those answers are arbitrary |
| Answers are unbalanced | 71% of task 1 has the same answer | Always choosing it scores 71% |

The first issue needs the tasks to be rebuilt from the full table. Until then, treat scores on those tasks as provisional.

## 5. Benchmark design

| Task | Items | What the model does |
|---|---:|---|
| 1. Traffic prediction | 300 | Is activity higher, lower or normal? |
| 2. Anomaly classification | 300 | What most likely caused the change? |
| 3. Region sensitivity | 100 | Which region reacts more to this weather? |
| 4. Scenario cards | 80 | Reusable situations such as a rainy peak hour |
| 5. Contrastive examples | 200 | Similar conditions, different cause |
| 6. Place and mobility reasoning | 200 | What do nearby places suggest? |
| 7. Next place prediction | 200 | Where will this person go next? |

**Reference answers for tasks 1, 2 and 6 come from written rules, not observed outcomes**, and task 3 uses estimated sensitivity scores. For example, heavy rain lowers the activity score and a nearby event raises it. The benchmark therefore measures agreement with those rules, not real-world forecasting accuracy.

## 6. The final product

- The benchmark: seven tasks as JSON and CSV in `data/benchmark/`.
- A Streamlit app to browse the items, ask a question about a place and date, and compare a rule-based method with OpenAI and Groq models.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
python validate_benchmark.py
python -m pytest            # needs: pip install pytest
```

The rule-based mode needs no API key. To rebuild from source, set `TICKETMASTER_API_KEY` and `TFNSW_API_KEY` as environment variables, then run the numbered files in `scripts/` in order.

GitHub Actions repeats the validation and tests on every push, and fails if an API key is written into the code.

```text
scripts/                  01 download, 02 clean and align, 03 build tasks
data/benchmark/           the seven tasks
data/cleaned/             cleaned layers and the sample table
docs/data_dictionary.md   column descriptions
app.py                    Streamlit app
validate_benchmark.py     structural checks and known issues
tests/                    benchmark, security and app tests
```

**Repository author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)

Source data belongs to its providers and is subject to their licences.
