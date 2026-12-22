# Library Upgrade Guide — December 2026

> **Who this is for:** anyone running tutorial code, a course notebook or an old project written in 2023–2025 against today's library releases. Each row is a change that breaks or silently alters older code, with the fix.
>
> **Sourcing:** taken from each project's official release notes and migration guides, read in December 2026. The notebooks in this hub's Data Scientist and ML Engineer tracks were re-run against the versions marked ✅ below; rows marked 📄 come from release notes only.

---

## Current Versions

| Library | Version | Needs Python | Notebooks re-run here? |
|---------|---------|--------------|------------------------|
| pandas | 3.1 | ≥ 3.11 | ✅ 3.1.2 |
| NumPy | 2.5 | ≥ 3.12 | ✅ 2.5.5 |
| scikit-learn | 1.10 | ≥ 3.11 | ✅ 1.10.0 |
| Matplotlib / seaborn | 3.11 / 0.13 | — | ✅ |
| XGBoost / LightGBM | 3.5 / 4.7 | ≥ 3.10 (XGBoost) | ✅ |
| Polars | 2.2 | — | ✅ |
| PyTorch | 2.16 | ≥ 3.11 | 📄 run on 2.11 (CPU) |
| Transformers | 5.x | ≥ 3.10 | ✅ 5.3 (API signatures checked; no GPU training run) |
| MLflow | 3.x | — | ✅ 3.10 |
| Airflow | 3.x | — | 📄 |
| Evidently | 0.7 | — | 📄 see note below |

**Practical minimum: Python 3.12.** It is the oldest version every library above supports.

---

## pandas 3

pandas 3.0 (January 2026) is the biggest behavioural change in a decade. Most old code still runs; the dangerous cases are the ones that run and give a different answer.

| Change | Old code | New code |
|--------|----------|----------|
| **Copy-on-Write is always on.** Chained assignment no longer modifies the original | `df[df.a > 1]['b'] = 0` | `df.loc[df.a > 1, 'b'] = 0` |
| **Strings are a real dtype** (`str`), not `object` | `df.dtypes == object` to find text columns | `df.select_dtypes(include='str')` or `pd.api.types.is_string_dtype(...)` |
| String columns are no longer NumPy `object` arrays underneath | `s.values.reshape(-1, 1)` on a text column | `s.to_frame()` or `s.to_numpy().reshape(-1, 1)` |
| **Datetimes default to microseconds**, not nanoseconds | `ts.astype('int64') // 10**9` for Unix seconds | `ts.dt.as_unit('s').astype('int64')` |
| Frequency aliases removed | `'M'`, `'Q'`, `'Y'`, `'H'`, `'T'` | `'ME'`, `'QE'`, `'YE'`, `'h'`, `'min'` |
| `fillna(method=...)` removed | `df.fillna(method='ffill')` | `df.ffill()` |
| `applymap` removed | `df.applymap(f)` | `df.map(f)` |
| `append` removed (since 2.0) | `df.append(row, ignore_index=True)` | `pd.concat([df, row_df], ignore_index=True)` |
| `groupby().apply()` no longer passes the grouping columns | function reads `g['key']` | select it explicitly, or use `g.name` |
| `groupby` on categoricals defaults to `observed=True` | empty categories appeared in output | pass `observed=False` if you need them |
| Integer keys on a Series are always labels | `s[0]` for "first element" | `s.iloc[0]` |
| `read_csv` arguments removed | `delim_whitespace=True`, `date_parser=` | `sep=r'\s+'`, `date_format=` |
| `inplace=True` deprecated (3.1) on `drop`, `rename`, `reset_index`, `set_index`, `dropna`, `sort_values` | `df.dropna(inplace=True)` | `df = df.dropna()` |

**New and worth adopting:** column expressions.

```python
# Before
df = df.assign(total=lambda d: d["price"] * d["qty"])

# pandas 3
df = df.assign(total=pd.col("price") * pd.col("qty"))
```

The `mode.copy_on_write` option now does nothing — delete any line that sets it.

## NumPy 2

| Change | Old | New |
|--------|-----|-----|
| Aliases removed (2.0) | `np.float_`, `np.NaN`, `np.Inf`, `np.product`, `np.round_` | `np.float64`, `np.nan`, `np.inf`, `np.prod`, `np.round` |
| Removed in 2.4 | `np.trapz`, `np.in1d` | `np.trapezoid`, `np.isin` |
| Removed in 2.5 | `np.row_stack` | `np.vstack` |
| Renamed arguments (2.4) | `np.percentile(x, 50, interpolation='linear')` | `method='linear'` |
| Copy semantics | `np.array(x, copy=False)` | `np.asarray(x)` |
| Scalar promotion (NEP 50) | `np.float32(3) + 3.0` was `float64` | now `float32` |
| Arrays are not scalars (2.4) | `float(np.array([1.0]))` | `float(arr[0])` or `arr.item()` |

Run `ruff check --select NPY201 --fix` to fix most of these automatically.

## scikit-learn 1.10

| Old | New |
|-----|-----|
| `OneHotEncoder(sparse=False)` | `OneHotEncoder(sparse_output=False)` |
| `BaggingClassifier(base_estimator=...)` | `estimator=...` |
| `mean_squared_error(y, p, squared=False)` | `root_mean_squared_error(y, p)` |
| `make_scorer(f, needs_proba=True)` | `make_scorer(f, response_method='predict_proba')` |
| `cross_val_score(..., fit_params=...)` | `params=...` |
| `TSNE(n_iter=1000)` | `TSNE(max_iter=1000)` |
| `AdaBoostClassifier(algorithm='SAMME.R')` | drop the argument |
| `LogisticRegression(multi_class='ovr')` | drop it, or wrap in `OneVsRestClassifier` |
| `LogisticRegression(penalty='l1')` / `penalty=None` | `l1_ratio=1` / `C=np.inf` |
| `LogisticRegression(n_jobs=-1)` | drop the argument |
| `CalibratedClassifierCV(model, cv='prefit')` | `CalibratedClassifierCV(FrozenEstimator(model))` |
| `SVC(probability=True)` *(deprecated in 1.9)* | `CalibratedClassifierCV(SVC(), ensemble=False)` |
| `from sklearn.experimental import enable_iterative_imputer` | no longer needed |

**Coming next:** 1.10 deprecates `LogisticRegression(C=...)` in favour of `alpha = 1 / C`, and `solver='liblinear'`. Both still work, with a warning.

**New and worth adopting**

- `TunedThresholdClassifierCV` and `FixedThresholdClassifier` — choose a decision threshold properly instead of assuming 0.5.
- `FrozenEstimator` — use an already-fitted model inside a pipeline or calibrator without refitting it.
- Native categorical features: `HistGradientBoostingClassifier(categorical_features='from_dtype')`, and from 1.10 in decision trees and random forests too.
- `set_output(transform='polars')` — transformers that return Polars DataFrames.
- `CalibratedClassifierCV(method='temperature')` — temperature scaling for multiclass models.

## Matplotlib and seaborn

| Old | New |
|-----|-----|
| `matplotlib.cm.get_cmap('viridis')` | `matplotlib.colormaps['viridis']` |
| `sns.barplot(..., ci='sd')` / `ci=None` | `errorbar='sd'` / `errorbar=None` |
| `sns.barplot(x=..., y=..., palette='Blues')` | add `hue=<the x variable>, legend=False` |
| `sns.violinplot(scale=..., bw=...)` | `density_norm=...`, `bw_method=...` |

## XGBoost and LightGBM

Early stopping moved out of `fit()` in both libraries.

```python
# XGBoost (2.1 and later): constructor arguments
model = xgb.XGBClassifier(n_estimators=1000, early_stopping_rounds=50, eval_metric="auc")
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# LightGBM (4.0 and later): callbacks
model = lgb.LGBMClassifier(n_estimators=1000)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
)
```

## PyTorch 2.16

| Change | Old | New |
|--------|-----|-----|
| `torch.load` defaults to `weights_only=True` (2.6) | loading a full pickled model | save and load a `state_dict`; pass `weights_only=False` only for files you trust |
| Mixed precision namespace | `torch.cuda.amp.autocast()`, `torch.cuda.amp.GradScaler()` | `torch.amp.autocast("cuda")`, `torch.amp.GradScaler("cuda")` |
| **TorchScript removed (2.16)** | `torch.jit.script`, `torch.jit.trace` | `torch.compile` for speed, `torch.export` for deployment |
| Conda packages discontinued (2.6) | `conda install pytorch` | `pip install torch` |

## Hugging Face: Transformers 5, Datasets 4, TRL

Transformers 5 (January 2026) is PyTorch-only: TensorFlow and Flax support was removed.

| Old | New |
|-----|-----|
| `TrainingArguments(evaluation_strategy='epoch')` | `eval_strategy='epoch'` |
| `TrainingArguments(warmup_ratio=0.1)` | `warmup_steps=0.1` (Transformers 5 only — 4.x reads this as a step count) |
| `TrainingArguments(group_by_length=True)` | `train_sampling_strategy='group_by_length'` |
| `Trainer(tokenizer=tok)` | `Trainer(processing_class=tok)` |
| `from_pretrained(..., load_in_4bit=True)` | `quantization_config=BitsAndBytesConfig(load_in_4bit=True)` |
| `use_auth_token=...` | `token=...` |
| `tokenizer.encode_plus(text)` | `tokenizer(text)` |
| `pipeline('summarization')`, `'translation'`, `'question-answering'` | `pipeline('text-generation')` with a chat model |
| `AutoModelWithLMHead` | `AutoModelForCausalLM` / `AutoModelForSeq2SeqLM` |
| `load_dataset(name, trust_remote_code=True)` | script-based datasets are gone — use Parquet-backed Hub repositories |
| `SFTTrainer(tokenizer=..., max_seq_length=..., dataset_text_field=...)` | `SFTTrainer(model, args=SFTConfig(max_length=..., dataset_text_field=...), processing_class=tok)` |

Two quieter changes: `from_pretrained` now loads in the checkpoint's own dtype (`dtype='auto'`) rather than float32, and `Trainer` no longer reports to experiment trackers unless you set `report_to`.

## MLflow 3

| Old | New |
|-----|-----|
| `mlflow.sklearn.log_model(model, artifact_path='model')` | `mlflow.sklearn.log_model(model, name='model')` |
| Registry **stages** (deprecated): `transition_model_version_stage(name, v, 'Production')` | Registry **aliases**: `client.set_registered_model_alias(name, 'champion', v)` |
| `mlflow.pyfunc.load_model('models:/name/Production')` | `mlflow.pyfunc.load_model('models:/name@champion')` |
| MLflow Recipes | removed |
| LLM evaluation with `mlflow.evaluate` | `mlflow.genai.evaluate(data=..., predict_fn=..., scorers=[...])` |

> **Packaging note (checked 22 Dec 2026):** MLflow 3.10.1 still declares `pandas<3` in its requirements, so `pip` will not resolve it together with pandas 3 in one step. The tracking and registry notebooks here did run with both installed, but for anything you depend on, give MLflow its own environment or keep `pandas<3` there.

## FastAPI and Pydantic v2

| Old | New |
|-----|-----|
| `model.dict()`, `model.json()` | `model.model_dump()`, `model.model_dump_json()` |
| `@validator('field')` | `@field_validator('field')` with `@classmethod` |
| `class Config: orm_mode = True` | `model_config = ConfigDict(from_attributes=True)` |
| `Field(..., min_items=1)` | `Field(..., min_length=1)` |
| `@app.on_event('startup')` | a `lifespan` async context manager passed to `FastAPI(lifespan=...)` |

## Airflow 3

| Old | New |
|-----|-----|
| `from airflow import DAG`, `from airflow.decorators import task` | `from airflow.sdk import DAG, dag, task` |
| `DAG(schedule_interval='@daily')` | `DAG(schedule='@daily')` |
| `context['execution_date']` | `context['logical_date']` |
| `from airflow.operators.python import PythonOperator` | `from airflow.providers.standard.operators.python import PythonOperator` |
| SubDAGs | TaskGroups |
| `Dataset` | `Asset` |

`catchup` now defaults to `False`, and tasks can no longer query the metadata database directly. Lint with `ruff check --select AIR301,AIR302`.

## Evidently 0.7+

The reporting API was redesigned; older tutorials need a rewrite rather than a rename.

```python
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataSummaryPreset

definition = DataDefinition(numerical_columns=["age", "income"], categorical_columns=["segment"])
report = Report([DataDriftPreset(), DataSummaryPreset()])
result = report.run(
    Dataset.from_pandas(current_df, data_definition=definition),
    Dataset.from_pandas(reference_df, data_definition=definition),
)
result.save_html("drift_report.html")
```

Note the argument order (current first, then reference) and that `run()` returns the result object. **Compatibility warning (checked 22 Dec 2026):** Evidently 0.7.23, the latest release, fails to import alongside pandas 3.1 — keep monitoring code in its own environment with `pandas<3` until that is fixed. `ColumnMapping` became `DataDefinition`, and test suites were merged into `Report`.

## Polars

Since 1.0: `df.pivot(on=..., index=..., values=...)` (the `columns=` argument was renamed to `on`), and `replace_strict` when a replacement changes the dtype.

---

## A Safe Upgrade Routine

1. Create a fresh environment — never upgrade in place.
2. Run your code with warnings visible: `python -W default your_script.py`. Deprecation warnings name the replacement.
3. Fix errors first, then `FutureWarning`s, then compare **outputs** against the old environment. pandas 3's string and datetime changes can alter results without raising.
4. Let tools do the mechanical part: `ruff check --select NPY201,AIR301,AIR302,PD --fix`.
5. Pin what you tested in `requirements.txt`.

---

*Back to: [Python for DS](python_for_ds.md) | [Stack Watch](../../11_Recent_Topics/stack_watch.md) | [Main README](../../README.md)*
