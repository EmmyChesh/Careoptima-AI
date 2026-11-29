"""CareOptima AI — professional Streamlit application."""
from pathlib import Path
from html import escape
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from analytics import load_assets, country_annual, forecast_features, scenario, avg_region, capacity

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CareOptima AI | Healthcare Intelligence", page_icon="✚", layout="wide", initial_sidebar_state="expanded")
st.markdown("<style>"+(ROOT/"assets/style.css").read_text()+"</style>", unsafe_allow_html=True)
MINT="#3CDDC2"; VIOLET="#B69AFE"; GOLD="#FFC06B"; CORAL="#FF8B91"; BLUE="#70B7FF"; GREEN="#70E9BA"; MUTED="#A4B4CD"; GRID="#2A3A55"; PANEL="#17223A"; PALETTE=[MINT,VIOLET,GOLD,BLUE,CORAL,GREEN]

@st.cache_resource(show_spinner="Loading CareOptima AI data and model…")
def assets():
    a=load_assets()
    a["annual"]=country_annual(a)
    a["latest"],a["bounds"]=forecast_features(a)
    return a

try:
    A=assets()
except Exception as exc:
    st.error("The application could not load the supplied data and trained model. Keep SourceData and model beside app.py, and install the pinned requirements.")
    st.exception(exc)
    st.stop()

def html(s): st.markdown(s,unsafe_allow_html=True)
def hero(kicker,title,description,tags):
    html(f'<div class="hero"><div class="eyebrow">{escape(kicker)}</div><h1>{escape(title)}</h1><p>{escape(description)}</p><div class="hero-tags">'+''.join(f'<span class="tag {"tag-accent" if i==0 else ""}">{escape(t)}</span>' for i,t in enumerate(tags))+'</div></div>')
def section(label): html(f'<div class="section-title">{escape(label)}</div>')
def panel(title,subtitle=""):
    html(f'<div class="panel-title">{escape(title)}</div><div class="panel-sub">{escape(subtitle)}</div>')
def kpi(label,value,note,color=MINT):
    tint={MINT:"#18383F",VIOLET:"#312A4B",GOLD:"#3A3034",CORAL:"#39283D",BLUE:"#1C3150",GREEN:"#193A39"}.get(color,"#22354B")
    html(f'<div class="kpi" style="--accent:{color};--tint:{tint};--edge:#33445D"><div class="kpi-label">{escape(str(label))}</div><div class="kpi-value">{escape(str(value))}</div><div class="kpi-note">{escape(str(note))}</div></div>')
def kpis(items):
    for col,args in zip(st.columns(len(items)),items):
        with col:kpi(*args)
def notice(s): html('<div class="notice">'+escape(s)+'</div>')
def style(fig,height=300,legend=True):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
       font=dict(family="Arial, sans-serif",size=12,color=MUTED),margin=dict(l=15,r=16,t=12,b=18),
       hoverlabel=dict(bgcolor="#263854",font_color="#F5F7FD"),showlegend=legend,
       legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="left",x=0,font=dict(size=11)),
       xaxis=dict(showgrid=False,zeroline=False,tickfont=dict(color=MUTED)),yaxis=dict(gridcolor=GRID,zeroline=False,tickfont=dict(color=MUTED)))
    return fig
def chart(fig,key,height=300,legend=True):
    st.plotly_chart(style(fig,height,legend),width="stretch",config={"displaylogo":False,"displayModeBar":False},key=key)
def line(xs,ys,name,color,fill_area=False,dash=None):
    return go.Scatter(x=xs,y=ys,mode="lines+markers",name=name,line=dict(color=color,width=3,dash=dash or "solid"),
       marker=dict(size=6,color=color),fill="tozeroy" if fill_area else None,fillcolor="rgba(60,221,194,.13)" if fill_area else None,
       connectgaps=False,hovertemplate="%{x}<br>%{y:.2f}<extra>"+name+"</extra>")
def horiz(labels,values,color,fmt=".1f",name="Value"):
    return go.Bar(y=labels,x=values,orientation="h",marker_color=color,text=[format(v,fmt) for v in values],
        textposition="outside",cliponaxis=False,textfont=dict(color="#F5F7FD",size=11),name=name,
        hovertemplate="%{y}<br>%{x:.2f}<extra>"+name+"</extra>")
def csv_download(df,label,key,filename):
    st.download_button(label,df.to_csv(index=False).encode("utf-8"),file_name=filename,mime="text/csv",key=key)
def scope_label(income,country): return country if country!="All countries" else income if income!="All income groups" else "Global overview"
def selected_ids(income,country):
    c=A["country"]
    if income!="All income groups":c=c[c.income_group.eq(income)]
    if country!="All countries":c=c[c.country_name.eq(country)]
    return c.country_id.tolist()

with st.sidebar:
    html('<div class="brand"><div class="brand-mark">✚</div><div><div class="brand-name">CAREOPTIMA AI</div><div class="brand-sub">Health intelligence</div></div></div>')
    html('<div class="side-label">Workspace</div>')
    page=st.radio("Navigation",["Command Center","AI Forecast","Scenario Lab","SDG 12 Impact","Model Validation"],label_visibility="collapsed",key="page")
    st.divider()
    if page in ["Command Center","AI Forecast"]:
        html('<div class="side-label">Analysis scope</div>')
        income=st.selectbox("Income group",["All income groups"]+sorted(A["country"].income_group.unique()),key="income")
        available=A["country"] if income=="All income groups" else A["country"][A["country"].income_group.eq(income)]
        names=["All countries"]+sorted(available.country_name.unique())
        if st.session_state.get("country_filter") not in names:st.session_state["country_filter"]="All countries"
        country=st.selectbox("Country",names,key="country_filter")
    else:income="All income groups";country="All countries"
    html('<div class="side-label" style="margin-top:1rem">Data status</div><span class="pill">●  Synthetic proof of concept</span>')
    st.markdown("**2018–2024** · Historical data")
    st.caption("32 countries · 212 fictional regions. Q1 2025 is a historical forward projection, not a current forecast.")
    st.divider()
    html('<div class="small">Random Forest regression<br>SDG 12 · Health track<br>CareOptima AI / Predictive Intelligence</div>')

ids=selected_ids(income,country)
annual=A["annual"][A["annual"].country_id.isin(ids)].copy()
scoped=scope_label(income,country)
pred=A["predictions"][A["predictions"].country_id.isin(ids)].copy()
latest=annual[annual.year.eq(2024)]
base=annual[annual.year.eq(2019)]

if page=="Command Center":
    hero("01 / HEALTHCARE PERFORMANCE","Global healthcare command center",
         "Explore capacity, pandemic recovery and the efficiency of healthcare resource use. Identify systems where service pressure persists.",
         ["SDG 12 · Responsible consumption","2018–2024 historical analysis",scoped])
    waits=annual.groupby("year").elective_wait_weeks.mean(); rec=annual.pivot(index="country_id",columns="year",values="elective_wait_weeks")
    recovered=int((rec[2024]<=1.05*rec[2019]).sum());gap=(waits[2024]/waits[2019]-1)*100
    regions=A["health"][A["health"].country_id.isin(ids)].system_id.nunique()
    section("Performance at a glance")
    kpis([
       ("Countries in scope",len(ids),f"{regions} fictional healthcare regions",BLUE),
       ("2024 elective wait",f"{waits[2024]:.2f} wk",f"{gap:+.1f}% vs 2019",GOLD),
       ("Recovered countries",f"{recovered}/{len(ids)}","Within 5% of 2019 waiting time",MINT),
       ("Health spending 2024",f"${latest.health_spend_per_capita_usd.mean():,.0f}","Nominal USD per capita",VIOLET)])
    left,right=st.columns([1.55,1])
    with left:
        with st.container(border=True):
            panel("Elective waiting time", "Annual country-weighted average • weeks")
            fig=go.Figure(line(waits.index,waits.values,"Elective wait",MINT,True))
            fig.add_hline(y=waits[2019],line_dash="dot",line_color=GOLD,annotation_text="2019 baseline",annotation_font_color=GOLD)
            fig.update_yaxes(rangemode="tozero")
            chart(fig,"overview_wait",320,False)
    with right:
        with st.container(border=True):
            panel("Recovery status", "2024 relative to 2019")
            nr=len(ids)-recovered
            fig=go.Figure(go.Pie(labels=["Recovered","Not fully recovered"],values=[recovered,nr],hole=.70,
                       marker=dict(colors=[MINT,CORAL],line=dict(color=PANEL,width=3)),sort=False,textinfo="percent",hovertemplate="%{label}: %{value}<extra></extra>"))
            fig.add_annotation(text=f"<b>{recovered}/{len(ids)}</b><br><span style='font-size:11px'>Recovered</span>",x=.5,y=.5,showarrow=False,font=dict(size=21,color="#F5F7FD"))
            chart(fig,"overview_recovery",320)
    section("Resource pressure and performance")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            panel("2024 capacity strain ranking", "Exploratory index · 0–100; higher indicates more pressure")
            z=latest.nlargest(8,"strain").sort_values("strain")
            f=go.Figure(horiz(z.country_name,z.strain,CORAL,name="Capacity strain"))
            f.update_xaxes(range=[0,100],showgrid=True,gridcolor=GRID)
            chart(f,"overview_strain",345,False)
    with c2:
        with st.container(border=True):
            panel("Spending and elective waiting", "Synthetic country-level comparison · 2024")
            f=go.Figure()
            for i,(g,sub) in enumerate(latest.groupby("income_group")):
                f.add_trace(go.Scatter(x=sub.health_spend_per_capita_usd,y=sub.elective_wait_weeks,mode="markers",name=g,
                    marker=dict(size=12,color=PALETTE[i%len(PALETTE)],opacity=.85,line=dict(width=.8,color="#F3F6FC")),
                    customdata=sub.country_name,hovertemplate="%{customdata}<br>$%{x:,.0f} / person<br>%{y:.2f} weeks<extra></extra>"))
            f.update_xaxes(title="Health spend per capita (USD)",type="log")
            f.update_yaxes(title="Elective wait (weeks)")
            chart(f,"overview_spending",345,True)
    notice("Decision lens: prioritise backlogs and capacity bottlenecks, evaluate staffing alongside service quality, and collect inventory, waste and energy data before claiming environmental savings.")
    with st.expander("View current scope data and methodology"):
        show=latest[["country_name","elective_wait_weeks","icu_occupancy_pct","ed_4hr_pct","health_spend_per_capita_usd","beds_per_1000","strain"]].sort_values("strain",ascending=False)
        st.dataframe(show.round(2),hide_index=True,width="stretch")
        csv_download(show,"Download 2024 analysis CSV","overview_export","careoptima_2024_analysis.csv")
        st.caption("Regional observations are population-weighted within countries; countries are equally weighted. Strain = 100 × mean(ICU occupancy fraction, fraction missing the ED four-hour target, waiting weeks / 26 capped at 1). This is not a validated risk score.")

elif page=="AI Forecast":
    hero("02 / MACHINE LEARNING","Predictive intelligence",
         "See next-quarter projections generated by the trained Random Forest and compare them with the 2024 out-of-time backtest.",
         ["Random Forest regression","Historical projection · 2025 Q1",scoped])
    test=pred[pred.record_type.eq("Backtest 2024")];future=pred[pred.record_type.eq("Forecast 2025 Q1")]
    mae=test.absolute_error.mean();bm=test.baseline_absolute_error.mean();gain=100*(1-mae/bm) if bm>0 else np.nan
    kpis([("Q1 2025 projected wait",f"{future.predicted_wait.mean():.2f} wk","Mean of population-weighted countries",VIOLET),
          ("2024 model MAE",f"{mae:.3f} wk","Held-out country-quarter error",MINT),
          ("Persistence MAE",f"{bm:.3f} wk","Previous-quarter benchmark",GOLD),
          ("Relative MAE reduction",f"{gain:+.1f}%" if np.isfinite(gain) else "N/A","Positive = lower model error",BLUE if gain>=0 else CORAL)])
    left,right=st.columns([1.5,1])
    with left:
        with st.container(border=True):
            panel("Actual versus predicted waiting time","Backtest 2024 · forecast 2025 Q1")
            t=pred.groupby("period")[["actual_wait","predicted_wait","baseline_wait"]].mean()
            fig=go.Figure([line(t.index,t.actual_wait,"Observed (synthetic)",MINT),line(t.index,t.predicted_wait,"Random Forest",VIOLET),line(t.index,t.baseline_wait,"Persistence",GOLD,dash="dot")])
            fig.add_vrect(x0="2024 Q4",x1="2025 Q1",fillcolor="rgba(182,154,254,.08)",line_width=0,layer="below")
            fig.update_yaxes(title="Waiting weeks")
            chart(fig,"forecast_trend",355)
    with right:
        with st.container(border=True):
            panel("Highest projected waiting time","Country ranking · 2025 Q1")
            z=future.nlargest(7,"predicted_wait").sort_values("predicted_wait")
            fig=go.Figure(horiz(z.country_name,z.predicted_wait,VIOLET,name="Prediction"))
            fig.update_xaxes(range=[0,max(1,z.predicted_wait.max()*1.25)])
            chart(fig,"forecast_rank",355,False)
    section("Country forecast detail")
    show=future[["country_name","baseline_wait","predicted_wait","forecast_change"]].sort_values("predicted_wait",ascending=False).rename(columns={"country_name":"Country","baseline_wait":"2024 Q4 observed","predicted_wait":"2025 Q1 prediction","forecast_change":"Change vs Q4"})
    left,right=st.columns([1.35,1])
    with left:
        with st.container(border=True):
            panel("Forecast table","Weeks · sorted by model prediction")
            st.dataframe(show.round(2),hide_index=True,width="stretch",height=335)
            csv_download(future,"Download forecast CSV","forecast_export","careoptima_2025Q1_forecast.csv")
    with right:
        with st.container(border=True):
            panel("Forecast vs prior-quarter baseline","Each point is a selected country")
            x=future.baseline_wait;y=future.predicted_wait;lo=min(x.min(),y.min())-1;hi=max(x.max(),y.max())+1
            f=go.Figure([go.Scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="No change",line=dict(color=GOLD,dash="dash")),go.Scatter(x=x,y=y,mode="markers",name="Country",marker=dict(size=11,color=VIOLET),customdata=future.country_name,hovertemplate="%{customdata}<br>Prior %{x:.2f}<br>Prediction %{y:.2f}<extra></extra>")])
            f.update_xaxes(title="2024 Q4 observed (weeks)");f.update_yaxes(title="2025 Q1 prediction (weeks)")
            chart(f,"forecast_scatter",335)
    notice("Historical, synthetic forecast only. No post-2024 observations were supplied. Forecasts are not clinical decisions, and the model does not establish causes.")

elif page=="Scenario Lab":
    hero("03 / INTERACTIVE INFERENCE","Scenario lab",
        "Explore how hypothetical modifications to the latest observed inputs change the saved model's next-quarter prediction. The trained estimator runs on every scenario.",
        ["Live model inference","Q4 2024 origin","Exploratory • non-causal"])
    controls,results=st.columns([1,1.45])
    with controls:
        with st.container(border=True):
            panel("Define a scenario","Country and optional fictional region")
            cname=st.selectbox("Country",sorted(A["country"].country_name.unique()),index=sorted(A["country"].country_name.unique()).index("Nigeria"),key="scenario_country")
            cand=A["latest"][A["latest"].country_name.eq(cname)]
            systems=["All regions"]+sorted(cand.system_name.unique())
            if st.session_state.get("scenario_region") not in systems:st.session_state["scenario_region"]="All regions"
            reg=st.selectbox("Healthcare region",systems,key="scenario_region")
            source=cand if reg=="All regions" else cand[cand.system_name.eq(reg)]
            st.caption("Percentage adjustments relative to the original inputs; 0% reproduces the base model forecast.")
            controls_spec=[("Current elective wait","elective_wait_weeks",-20,20),
                           ("ICU occupancy","icu_occupancy_pct",-20,20),
                           ("Beds per 1,000 people","beds_per_1000",-20,20),
                           ("Health spending per capita","health_spend_per_capita_usd",-20,20),
                           ("Staff vacancy rate","vacancy_rate_pct",-20,20),
                           ("Staff burnout index","burnout_index",-20,20)]
            def reset_scenario():
                for _,f,_,_ in controls_spec:st.session_state["pct_"+f]=0
            st.button("Reset changes",on_click=reset_scenario,key="reset_scenario")
            changes={f:st.slider(label+" (%)",low,high,0,5,key="pct_"+f) for label,f,low,high in controls_spec}
    output, adjusted=scenario(A,source,changes)
    current=avg_region(output,"origin_wait");base_pred=avg_region(output,"base_projection");scenario_pred=avg_region(output,"scenario_projection");diff=scenario_pred-base_pred
    with results:
        with st.container(border=True):
            panel("Scenario results",f"{cname} · {reg} · population-weighted")
            kpis([("Q4 observed",f"{current:.2f} wk","Synthetic data",BLUE),("Base prediction",f"{base_pred:.2f} wk","No adjustments",VIOLET),("Scenario prediction",f"{scenario_pred:.2f} wk",f"{diff:+.2f} weeks vs base",MINT if diff<=0 else CORAL)])
            f=go.Figure(go.Bar(x=["Q4 observed","Base model","Scenario model"],y=[current,base_pred,scenario_pred],marker_color=[BLUE,VIOLET,MINT if diff<=0 else CORAL],text=[f"{x:.2f}" for x in [current,base_pred,scenario_pred]],textposition="outside"))
            f.update_yaxes(title="Waiting time (weeks)",range=[0,max(current,base_pred,scenario_pred)*1.22])
            chart(f,"scenario_compare",285,False)
            changed=[]
            for label,col,_,_ in controls_spec:
                lo,hi=A["bounds"][col];val=avg_region(adjusted,col);before=avg_region(source,col)
                outside=int(((adjusted[col]<lo)|(adjusted[col]>hi)).sum())
                changed.append({"Input":label,"Original":before,"Adjusted":val,"Out-of-range regions":outside})
            changed_df=pd.DataFrame(changed)
            st.dataframe(changed_df.round(2),hide_index=True,width="stretch")
            if changed_df["Out-of-range regions"].sum()>0:st.warning("Some inputs fall outside historical training-origin ranges. Treat this scenario with additional caution.")
            notice("The model is associational, not causal. A change in a predictor does not establish that the intervention will change waiting times. This is a scenario exploration, not a treatment or staffing decision.")
    with st.expander("Inspect region predictions and export scenario"):
        st.dataframe(output[["system_name","origin_wait","base_projection","scenario_projection","change"]].round(3),hide_index=True,width="stretch")
        csv_download(output,"Download scenario result","scenario_download","careoptima_scenario.csv")

elif page=="SDG 12 Impact":
    hero("04 / RESPONSIBLE RESOURCE USE","SDG 12 capacity simulator",
         "Estimate potential bed-days released under an explicitly hypothetical improvement in avoidable length of stay, with quality safeguards and measurable impact indicators.",
         ["12.2 · Resource efficiency","12.5 · Waste prevention","12.7 · Sustainable procurement"])
    left,right=st.columns([1,1.5])
    with left:
        with st.container(border=True):
            panel("Capacity assumptions","Illustrative values • not measured savings")
            admissions=st.number_input("Annual admissions",min_value=1,max_value=50000,value=1000,step=100,key="admissions")
            los=st.number_input("Baseline average stay (days)",min_value=1.0,max_value=30.0,value=7.0,step=.5,key="los")
            max_days=min(3.0,float(los)-.25)
            if st.session_state.get("avoidable",.5)>max_days:st.session_state["avoidable"]=max_days
            avoid=st.slider("Clinically avoidable days per admission",0.0,max_days,min(.5,max_days),.05,key="avoidable")
            reuse=st.slider("Share of released bed-days reusable (%)",0,100,100,5,key="reuse")
            st.caption("Any reduction must come from clinically appropriate operational improvements; necessary care must not be shortened.")
    vals=capacity(admissions,los,avoid,reuse)
    with right:
        with st.container(border=True):
            panel("Illustrative potential impact","Conditional on safe, feasible reuse and demand")
            kpis([("Bed-days released",f"{vals['released']:,.0f}","Same original patient volume",MINT),
                  ("Additional admissions",f"{vals['additional_admissions']:,}",f"{reuse}% reuse assumption",VIOLET),
                  ("Bed-days reduction",f"{vals['reduction_pct']:.1f}%","For the original admissions",GOLD)])
            f=go.Figure(go.Bar(x=["Baseline bed-days","Improved bed-days","Reusable bed-days"],y=[vals["baseline_bed_days"],vals["improved_bed_days"],vals["usable_bed_days"]],marker_color=[BLUE,VIOLET,MINT],text=[f"{vals[x]:,.0f}" for x in ["baseline_bed_days","improved_bed_days","usable_bed_days"]],textposition="outside"))
            f.update_yaxes(range=[0,max(1,vals["baseline_bed_days"]*1.22)],title="Bed-days")
            chart(f,"impact_beddays",290,False)
            st.caption(f"Formula: admissions × avoidable days = released bed-days; floor(reusable bed-days ÷ {los-avoid:.2f} improved stay) = potential additional admissions.")
    section("Impact measurement framework")
    frame=pd.DataFrame([
       ["12.2","Resource efficiency","Waiting time, bed density, length of stay; track outcomes","Operational proxies available"],
       ["12.5","Waste prevention","Expired medicine units/value, waste kg per admission","New data required"],
       ["12.7","Sustainable procurement","Stock-out days, purchase quantities, supplier sustainability","New data required"],
       ["Quality safeguards","Patient safety","Readmission, mortality, workload and case mix","Partial data available"]
    ],columns=["Target","Focus","Proposed measure","Evidence status"])
    st.dataframe(frame,hide_index=True,width="stretch",height=235)
    notice("Scenario results are arithmetic estimates, not operational outcomes. CareOptima AI does not quantify realised waste, carbon or financial savings because the necessary clinical activity, stock, energy and waste records were not supplied.")
    st.caption("Target reference: United Nations SDG 12 — https://sdgs.un.org/goals/goal12")
    csv_download(pd.DataFrame([{"annual_admissions":admissions,"baseline_los":los,"avoidable_days":avoid,"reusable_pct":reuse,**vals}]),"Download scenario assumptions and results","impact_export","careoptima_capacity_scenario.csv")

elif page=="Model Validation":
    hero("05 / MODEL GOVERNANCE","Model evaluation and transparency",
         "Compare the selected model with alternative estimators and the persistence baseline, using chronological validation and a held-out test set.",
         ["Random Forest · 23 features","2023 validation","2024 untouched test"])
    metrics=A["metrics"];test=metrics[metrics.split.eq("Test 2024")].set_index("model")
    model=test.loc["Random forest"];baseline=test.loc["Persistence baseline"]
    kpis([("Test R²",f"{model.country_R2:.3f}","128 country-quarter observations",MINT),
          ("Country MAE",f"{model.country_MAE:.3f} wk","32 countries × 4 quarters",BLUE),
          ("Country RMSE",f"{model.country_RMSE:.3f} wk","Held-out test error",VIOLET),
          ("MAE reduction",f"{100*(1-model.country_MAE/baseline.country_MAE):.1f}%","Versus persistence baseline",GOLD)])
    left,right=st.columns([1.2,1])
    with left:
        with st.container(border=True):
            panel("2023 validation leaderboard","Model selection based on country-quarter MAE · lower is better")
            z=metrics[metrics.split.eq("Validation 2023")].sort_values("country_MAE",ascending=False)
            f=go.Figure(horiz(z.model,z.country_MAE,[MINT if n=="Random forest" else GOLD if n=="Persistence baseline" else VIOLET for n in z.model],fmt=".3f",name="MAE"))
            f.update_xaxes(range=[0,z.country_MAE.max()*1.20])
            chart(f,"validation_rank",320,False)
    with right:
        with st.container(border=True):
            panel("2024 model vs persistence","Country and regional mean absolute error")
            f=go.Figure([go.Bar(x=["Country-quarter","Region-quarter"],y=[baseline.country_MAE,baseline.MAE],name="Persistence",marker_color=GOLD),go.Bar(x=["Country-quarter","Region-quarter"],y=[model.country_MAE,model.MAE],name="Random Forest",marker_color=MINT)])
            f.update_layout(barmode="group");f.update_yaxes(title="MAE (weeks)",rangemode="tozero")
            chart(f,"test_compare",320)
    section("Feature diagnostics and evaluation design")
    left,right=st.columns([1.2,1])
    with left:
        with st.container(border=True):
            panel("Permutation importance","Increase in validation MAE when feature is shuffled")
            z=A["importance"].nlargest(8,"importance_MAE_increase").sort_values("importance_MAE_increase")
            names=z.feature.str.replace("_"," ").str.title()
            f=go.Figure(horiz(names,z.importance_MAE_increase,VIOLET,fmt=".3f",name="MAE increase"))
            f.update_xaxes(range=[0,z.importance_MAE_increase.max()*1.27])
            chart(f,"importance",330,False)
    with right:
        with st.container(border=True):
            panel("Chronological split","Predict the following quarter without future-outcome leakage")
            st.write("**Training** — 2019 Q2–2022 Q4 · 3,180 rows")
            st.write("**Validation** — 2023 · 848 rows")
            st.write("**Test** — 2024 · 848 rows")
            st.write("**Forward projection** — Q1 2025 · 212 regions")
            st.caption("Workforce surveys are lagged strictly before forecast origin. The final estimator is refit through Q4 2024 after evaluation. Past waiting time dominates the prediction.")
            notice("All observations are synthetic; the measured improvement is modest. Real-world validation and quality safeguards are required.")
    with st.expander("Full model metrics and reproducible files"):
        st.dataframe(metrics.round(4),hide_index=True,width="stretch")
        csv_download(metrics,"Download model metrics","metrics_export","careoptima_model_metrics.csv")
        st.download_button("Download training notebook",(ROOT/"CareOptima AI - Machine Learning.ipynb").read_bytes(),file_name="CareOptima AI - Machine Learning.ipynb",mime="application/x-ipynb+json",key="notebook_export")
        st.download_button("Download model training Python code",(ROOT/"train.py").read_bytes(),file_name="train.py",mime="text/plain",key="script_export")

html('<div class="footnote">CAREOPTIMA AI &nbsp; / &nbsp; HEALTH TRACK &nbsp; • &nbsp; SDG 12 &nbsp; • &nbsp; SYNTHETIC DATA PROOF OF CONCEPT &nbsp; / &nbsp; 2018–2024</div>')
