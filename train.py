"""CareOptima AI: reproducible one-quarter-ahead forecasting on synthetic data."""
from pathlib import Path
import argparse, json, platform
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=P/'SourceData')
parser.add_argument('--output',type=Path,default=P/'results')
args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
def read(name):return pd.read_csv(args.data/name)
f=read('fact_health_performance.csv'); c=read('country.csv');d=read('date.csv');h=read('health_system.csv');w=read('workforce.csv')
assert len(f)==5936 and len(w)==1484 and f[['system_id','date_id']].duplicated().sum()==0
assert w[['system_id','date_id']].duplicated().sum()==0
f=f.merge(d[['date_id','year','quarter']],on='date_id',validate='many_to_one').merge(h[['system_id','population_thousands']],on='system_id',validate='many_to_one').merge(c[['country_id','country_name','income_group']],on='country_id',validate='many_to_one')
f=f.sort_values(['system_id','date_id']).reset_index(drop=True)
g=f.groupby('system_id',sort=False)
y='elective_wait_weeks'
f['wait_lag1']=g[y].shift(1);f['wait_lag2']=g[y].shift(2)
f['wait_change']=f[y]-f['wait_lag1']
f['wait_mean3']=g[y].transform(lambda s:s.rolling(3,min_periods=3).mean())
f['target']=g[y].shift(-1);f['target_date_id']=f.date_id+1
f['target_year']=2018+(f.target_date_id-1)//4;f['target_quarter']=(f.target_date_id-1)%4+1
f['quarter_sin']=np.sin(2*np.pi*f.target_quarter/4);f['quarter_cos']=np.cos(2*np.pi*f.target_quarter/4)
wf=['doctors_per_1000','nurses_per_1000','vacancy_rate_pct','burnout_index','international_recruit_pct']
w=w.rename(columns={'date_id':'workforce_date_id'})
# Annual surveys are only allowed from quarters strictly earlier than the forecast origin.
f=pd.merge_asof(f.sort_values('date_id'),w[['system_id','workforce_date_id']+wf].sort_values('workforce_date_id'),left_on='date_id',right_on='workforce_date_id',by='system_id',direction='backward',allow_exact_matches=False)
features=[y,'wait_lag1','wait_lag2','wait_change','wait_mean3','icu_occupancy_pct','ed_4hr_pct','beds_per_1000','health_spend_per_capita_usd','avg_length_of_stay_days','readmission_30d_pct','respiratory_illness_pct','cardiovascular_prevalence_pct','diabetes_prevalence_pct','cancer_incidence_per_100k','excess_mortality_per_100k','quarter_sin','quarter_cos']+wf
f=f.dropna(subset=features).copy()
assert (f.workforce_date_id<f.date_id).all()
assert (f.target_date_id==f.date_id+1).all()
train=f[(f.target_year<=2022)&f.target.notna()].copy();val=f[(f.target_year==2023)&f.target.notna()].copy();test=f[(f.target_year==2024)&f.target.notna()].copy();future=f[f.target_year==2025].copy()
assert len(test)==848 and len(future)==212 and future.target.isna().all()
assert train.target_date_id.max()<val.target_date_id.min()<test.target_date_id.min()
models={
 'Ridge regression':make_pipeline(StandardScaler(),Ridge(alpha=30)),
 'Random forest':RandomForestRegressor(n_estimators=250,max_depth=12,min_samples_leaf=4,n_jobs=-1,random_state=42),
 'Extra trees':ExtraTreesRegressor(n_estimators=250,max_depth=12,min_samples_leaf=4,n_jobs=-1,random_state=42),
 'Gradient boosting':HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,learning_rate=.06,l2_regularization=2,random_state=42)
}
def metrics(actual,pred):
 return {'MAE':float(mean_absolute_error(actual,pred)),'RMSE':float(np.sqrt(mean_squared_error(actual,pred))),'R2':float(r2_score(actual,pred))}
def aggregate(rows, pred):
 t=rows[['country_id','country_name','income_group','target_date_id','target_year','target_quarter','population_thousands','target',y]].copy()
 t['predicted_wait']=pred;t['baseline_wait']=t[y];t['actual_wait']=t.target
 for col in ['predicted_wait','baseline_wait','actual_wait']:t[col]*=t.population_thousands
 g=t.groupby(['country_id','country_name','income_group','target_date_id','target_year','target_quarter'],as_index=False)[['population_thousands','predicted_wait','baseline_wait','actual_wait']].sum(min_count=1)
 for col in ['predicted_wait','baseline_wait','actual_wait']:g[col]/=g.population_thousands
 return g
def score(rows,pred,name,split):
 m=metrics(rows.target,pred);c=aggregate(rows,pred)
 cm=metrics(c.actual_wait,c.predicted_wait)
 return {'model':name,'split':split,'region_rows':len(rows),**m,**{'country_'+k:v for k,v in cm.items()}}
scores=[score(val,val[y],'Persistence baseline','Validation 2023')]
for name,model in models.items():
 model.fit(train[features],train.target);pred=model.predict(val[features]);scores.append(score(val,pred,name,'Validation 2023'))
# Select only using validation performance at country-quarter grain; test is untouched.
best=min([s for s in scores if s['model']!='Persistence baseline'],key=lambda x:x['country_MAE'])['model']
fit=clone(models[best]);refit=pd.concat([train,val]);fit.fit(refit[features],refit.target)
tp=fit.predict(test[features])
scores.extend([score(test,test[y],'Persistence baseline','Test 2024'),score(test,tp,best,'Test 2024')])
# After test evaluation, refit on all known outcomes through 2024 Q4 for a real forward projection.
final=clone(models[best]);known=pd.concat([train,val,test]);final.fit(known[features],known.target);fp=final.predict(future[features])
# If persistence is better on validation, use it for planning (while retaining ML evaluation explicitly).
deployment='Persistence baseline' if scores[0]['country_MAE']<=min(s['country_MAE'] for s in scores[1:5]) else best
country_test=aggregate(test,tp);country_future=aggregate(future,fp)
country_test['record_type']='Backtest 2024';country_future['record_type']='Forecast 2025 Q1'
predictions=pd.concat([country_test,country_future],ignore_index=True);predictions['period']=predictions.target_year.astype(str)+' Q'+predictions.target_quarter.astype(str)
predictions['selected_forecast']=predictions['baseline_wait'] if deployment=='Persistence baseline' else predictions['predicted_wait']
predictions['absolute_error']=(predictions.actual_wait-predictions.predicted_wait).abs()
predictions['baseline_absolute_error']=(predictions.actual_wait-predictions.baseline_wait).abs()
predictions['forecast_change']=predictions.predicted_wait-predictions.baseline_wait
predictions=predictions[['country_id','country_name','income_group','period','target_date_id','record_type','actual_wait','predicted_wait','baseline_wait','selected_forecast','absolute_error','baseline_absolute_error','forecast_change']]
predictions.to_csv(out/'predictions_country.csv',index=False,float_format='%.6f')
region=pd.concat([test.assign(predicted_wait=tp,record_type='Backtest 2024'),future.assign(predicted_wait=fp,record_type='Forecast 2025 Q1')])
region[['system_id','country_id','date_id','target_date_id','target_year','target_quarter','record_type','target',y,'predicted_wait','workforce_date_id']].rename(columns={'date_id':'origin_date_id','target':'actual_wait',y:'baseline_wait'}).to_csv(out/'predictions_region.csv',index=False,float_format='%.6f')
pd.DataFrame(scores).to_csv(out/'model_metrics.csv',index=False,float_format='%.6f')
from sklearn.inspection import permutation_importance
# Validation-only importance from original pre-refit estimator: diagnostic, not causal.
imp=permutation_importance(models[best],val[features],val.target,scoring='neg_mean_absolute_error',n_repeats=5,random_state=42,n_jobs=1)
pd.DataFrame({'feature':features,'importance_MAE_increase':imp.importances_mean}).sort_values('importance_MAE_increase',ascending=False).to_csv(out/'feature_importance.csv',index=False,float_format='%.6f')
joblib.dump({'estimator':final,'features':features,'model_name':best,'trained_through':'2024 Q4','deployment':deployment},out/'careoptima_forecaster.joblib',compress=3)
meta={'selected_ml_model':best,'deployment_recommendation':deployment,'train_rows':len(train),'validation_rows':len(val),'test_rows':len(test),'forecast_rows':len(future),'train_target_start':f"{train.target_year.min()} Q{train.loc[train.target_date_id.idxmin(),'target_quarter'] if train.index.is_unique else train.target_quarter.min()}",'train_target_end':'2022 Q4','validation':'2023 Q1–Q4','test':'2024 Q1–Q4','forecast':'2025 Q1','features':features,'versions':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__},'model_scores':scores}
(out/'model_summary.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))
print('FINAL FORECAST MEAN',country_future.predicted_wait.mean(),'BASELINE',country_future.baseline_wait.mean())
print(country_future[['country_name','predicted_wait','baseline_wait']].sort_values('predicted_wait',ascending=False).head(10).to_string(index=False))
