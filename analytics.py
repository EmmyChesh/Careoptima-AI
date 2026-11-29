"""CareOptima AI model and data functions (independent of Streamlit)."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "SourceData"
MODELS = ROOT / "model"

def load_assets():
    c = pd.read_csv(DATA / "country.csv")
    h = pd.read_csv(DATA / "health_system.csv")
    d = pd.read_csv(DATA / "date.csv")
    f = pd.read_csv(DATA / "fact_health_performance.csv")
    w = pd.read_csv(DATA / "workforce.csv")
    pred = pd.read_csv(MODELS / "predictions_country.csv")
    region = pd.read_csv(MODELS / "predictions_region.csv")
    metrics = pd.read_csv(MODELS / "model_metrics.csv")
    importance = pd.read_csv(MODELS / "feature_importance.csv")
    metadata = json.loads((MODELS / "model_summary.json").read_text())
    bundle = joblib.load(MODELS / "careoptima_forecaster.joblib")
    assert len(f) == 5936 and len(h) == 212 and len(pred) == 160
    assert bundle["features"] == metadata["features"]
    f = f.merge(d[["date_id", "year", "quarter", "year_quarter", "pandemic_phase"]], on="date_id", validate="many_to_one")
    f = f.merge(h[["system_id", "population_thousands", "system_name"]], on="system_id", validate="many_to_one")
    f = f.merge(c[["country_id", "country_name", "income_group", "who_region"]], on="country_id", validate="many_to_one")
    w = w.merge(h[["system_id", "population_thousands"]], on="system_id", validate="many_to_one")
    return dict(country=c, health=h, dates=d, performance=f, workforce=w,
                predictions=pred, region_predictions=region, metrics=metrics,
                importance=importance, metadata=metadata, bundle=bundle)

def weighted(df, metrics, groups):
    x = df[groups+metrics+["population_thousands"]].copy()
    x[metrics] = x[metrics].mul(x.population_thousands, axis=0)
    agg = x.groupby(groups, observed=True)[metrics+["population_thousands"]].sum()
    agg[metrics] = agg[metrics].div(agg.population_thousands, axis=0)
    return agg[metrics].reset_index()

PERF = ["elective_wait_weeks", "icu_occupancy_pct", "ed_4hr_pct", "beds_per_1000",
        "health_spend_per_capita_usd", "avg_length_of_stay_days", "readmission_30d_pct"]

def country_annual(assets):
    a = weighted(assets["performance"], PERF, ["country_id", "country_name", "income_group", "year"])
    a["strain"] = 100*(a.icu_occupancy_pct/100 + 1-a.ed_4hr_pct/100 + (a.elective_wait_weeks/26).clip(upper=1))/3
    return a

def forecast_features(assets):
    # Identical feature preparation to train.py for the latest eligible origin.
    f = assets["performance"].sort_values(["system_id","date_id"]).reset_index(drop=True).copy()
    y = "elective_wait_weeks"
    g = f.groupby("system_id",sort=False)
    f["wait_lag1"] = g[y].shift(1)
    f["wait_lag2"] = g[y].shift(2)
    f["wait_change"] = f[y]-f["wait_lag1"]
    f["wait_mean3"] = g[y].transform(lambda s:s.rolling(3,min_periods=3).mean())
    f["target_date_id"] = f.date_id+1
    f["target_quarter"] = (f.target_date_id-1)%4+1
    f["quarter_sin"] = np.sin(2*np.pi*f.target_quarter/4)
    f["quarter_cos"] = np.cos(2*np.pi*f.target_quarter/4)
    wf = ["doctors_per_1000","nurses_per_1000","vacancy_rate_pct","burnout_index","international_recruit_pct"]
    w = assets["workforce"].rename(columns={"date_id":"workforce_date_id"})
    f = pd.merge_asof(f.sort_values("date_id"), w[["system_id","workforce_date_id"]+wf].sort_values("workforce_date_id"),
                      left_on="date_id",right_on="workforce_date_id",by="system_id",direction="backward",allow_exact_matches=False)
    features = assets["bundle"]["features"]
    eligible = f.dropna(subset=features).copy()
    assert (eligible.workforce_date_id < eligible.date_id).all()
    latest = eligible.loc[eligible.date_id.eq(28)].copy().sort_values("system_id")
    assert len(latest)==212
    # Historical ranges from origin rows whose targets were observed (through origin 2024 Q3).
    observed=eligible.loc[eligible.date_id.lt(28)]
    bounds = {k:(float(observed[k].min()),float(observed[k].max())) for k in features}
    return latest, bounds

def scenario(assets, source, changes):
    """Run the exact saved estimator on selected region rows. Input changes are exploratory."""
    x = source.copy()
    features = assets["bundle"]["features"]
    base = assets["bundle"]["estimator"].predict(source[features])
    for k,pct in changes.items():
        x[k] = x[k]*(1+pct/100)
        if k in ("icu_occupancy_pct","ed_4hr_pct","vacancy_rate_pct","burnout_index"):
            x[k] = x[k].clip(0,100)
        else:
            x[k] = x[k].clip(lower=0)
    # Recompute derived predictors coherently if origin waiting time was adjusted.
    x["wait_change"]=x.elective_wait_weeks-x.wait_lag1
    x["wait_mean3"]=(x.elective_wait_weeks+x.wait_lag1+x.wait_lag2)/3
    pred = assets["bundle"]["estimator"].predict(x[features])
    result=source[["country_id","country_name","system_id","system_name","population_thousands"]].copy()
    result["origin_wait"]=source.elective_wait_weeks
    result["base_projection"]=base
    result["scenario_projection"]=pred
    result["change"]=pred-base
    return result,x

def avg_region(df, col):
    return float(np.average(df[col],weights=df.population_thousands))

def capacity(admissions, baseline_los, avoidable_days, reuse_pct):
    if not (admissions >= 0 and baseline_los > 0 and 0<=avoidable_days<baseline_los and 0<=reuse_pct<=100):
        raise ValueError("Invalid capacity assumptions")
    baseline = admissions*baseline_los
    improved = admissions*(baseline_los-avoidable_days)
    freed = baseline-improved
    return {"baseline_bed_days":baseline,"improved_bed_days":improved,"released":freed,
            "additional_admissions":int(np.floor(freed*reuse_pct/100/(baseline_los-avoidable_days))),
            "reduction_pct":100*freed/baseline if baseline else 0,
            "usable_bed_days":freed*reuse_pct/100}
