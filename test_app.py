"""Smoke test the application with Streamlit's AppTest."""
import numpy as np
from streamlit.testing.v1 import AppTest
from analytics import load_assets, forecast_features, scenario, capacity, country_annual
a=load_assets(); latest,_=forecast_features(a); res,_=scenario(a,latest,{})
expected=a["region_predictions"].query("record_type=='Forecast 2025 Q1'").sort_values("system_id")
assert np.allclose(res.sort_values("system_id").scenario_projection,expected.predicted_wait,atol=1e-6)
assert a["performance"].shape[0]==5936
assert capacity(1000,7,.5,100)["additional_admissions"]==76
assert round(country_annual(a).query("year==2024").elective_wait_weeks.mean(),2)==12.16
at=AppTest.from_file("app.py",default_timeout=60).run()
def check(page):
    assert not at.exception,[(e.value,e.stack_trace) for e in at.exception]
    assert len(at.get("plotly_chart"))>=1, page
    print(page,"OK",len(at.get("plotly_chart")),"charts",flush=True)
check("Command Center")
at.selectbox(key="income").select("Low income").run();check("Income filter")
at.selectbox(key="country_filter").select("Ethiopia").run();check("Country filter")
at.radio(key="page").set_value("AI Forecast").run();check("AI Forecast")
at.radio(key="page").set_value("Scenario Lab").run();check("Scenario Lab")
at.slider(key="pct_elective_wait_weeks").set_value(20).run();check("Scenario slider")
at.selectbox(key="scenario_country").select("Brazil").run();check("Scenario country")
at.button(key="reset_scenario").click().run();check("Scenario reset")
at.radio(key="page").set_value("SDG 12 Impact").run();check("SDG 12 Impact")
at.number_input(key="los").set_value(1.0).run();check("Capacity boundary")
at.radio(key="page").set_value("Model Validation").run();check("Model Validation")
print("All page and interaction tests passed.",flush=True)
