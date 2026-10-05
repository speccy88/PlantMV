"""Audit read-only de la filiation du compteur et des agrégations disponibles."""
from pathlib import Path
import json
import hashlib
import re
import pandas as pd
import openpyxl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MV = ROOT / "model" / "MV_Model"

def workbook_probe(path):
    w = openpyxl.load_workbook(path, read_only=True, data_only=False)
    result = {"path": str(path.relative_to(ROOT)), "sheets": []}
    for s in w:
        info = {"name": s.title, "rows": s.max_row, "cols": s.max_column, "matches": [], "formula_count":0}
        for row in s.iter_rows():
            for c in row:
                if c.data_type == "f":
                    info["formula_count"] += 1
                if isinstance(c.value,str) and re.search(r"jiw.tot.9000|MW INST CONSOMME|[EeÉé]lectric|MWH|[Tt]urbin|Hydro|[Ff]actur|[EeÉé]nergie|[Aa]chat", c.value):
                    lo=max(c.column-1,1); hi=min(c.column+4,s.max_column)
                    info["matches"].append({"cell":c.coordinate,"value":c.value,"row_neighbours":[s.cell(c.row,k).value for k in range(lo,hi+1)]})
        result["sheets"].append(info)
    w.close()
    return result

probes = [workbook_probe(MV / "workbook" / name) for name in ["DataParc.xlsx", "KPI Environnement 2025.xlsx"]]
(OUT / "workbook_metadata.json").write_text(json.dumps(probes,ensure_ascii=False,indent=2,default=str),encoding="utf-8")

raw=pd.read_excel(MV/"workbook"/"DataParc.xlsx",header=[0,1])
dt=pd.to_datetime(raw.iloc[:,0],errors="coerce")
target=next(c for c in raw.columns if "jiw-tot-9000" in str(c))
y=pd.to_numeric(raw[target],errors="coerce")
valid=pd.DataFrame({"date":dt,"dataparc_mw":y}).dropna(subset=["date"])
summary={"dataparc":{"columns":raw.shape[1],"n":len(valid),"date_start":str(valid.date.min()),"date_end":str(valid.date.max()),"duplicates":int(valid.date.duplicated().sum()),"missing_y":int(valid.dataparc_mw.isna().sum()),"target_headers":target,"source_excel_column":"BD","sum_assuming_24h":float(valid.dataparc_mw.sum()*24)}}
monthly=[]
daily_comparison=[]
for name,rel in [("v6","v6_hourly/y_hourly_cache/dlb_pi_jiw_tot_9000.csv"),("v16","v16_2024_2025/pi_hourly_cache/dlb_pi_jiw_tot_9000.csv")]:
    d=pd.read_csv(MV/"outputs"/rel)
    d["timestamp"]=pd.to_datetime(d.timestamp,utc=True)
    d["value"]=pd.to_numeric(d.value,errors="coerce")
    d["good_clean"]=d.good.astype(str).str.lower().eq("true") if "good" in d else True
    d["valid_value"]=d.value.where(d.good_clean)
    local=d.timestamp.dt.tz_convert("America/Toronto")
    d["local_date"]=local.dt.date
    d["fixed_date"]=(d.timestamp-pd.Timedelta(hours=5)).dt.date
    d["local_month"]=local.dt.strftime("%Y-%m")
    s={"path":rel,"columns":d.columns.tolist(),"n":len(d),"start":str(d.timestamp.min()),"end":str(d.timestamp.max()),"duplicates":int(d.timestamp.duplicated().sum()),"n_invalid_numeric":int(d.value.isna().sum()),"n_not_good":int((~d.good_clean).sum()),"n_zero":int(d.value.eq(0).sum()),"n_negative":int(d.value.lt(0).sum()),"min":float(d.value.min()),"max":float(d.value.max()),"valid_value_sum_MWh_if_hour_average":float(d.valid_value.sum()),"date_disagreements_fixed_minus5_vs_Toronto":int(d.local_date.ne(d.fixed_date).sum()),"interval_counts_seconds":d.timestamp.diff().dt.total_seconds().value_counts().to_dict()}
    bad=d[d.valid_value.isna() | ~d.good_clean]
    bad.to_csv(OUT/f"{name}_target_invalid.csv",index=False)
    daily=d.groupby("local_date").agg(n_observed=("timestamp","size"),n_valid=("valid_value","count"),mean_mw=("valid_value","mean"),partial_energy_mwh=("valid_value","sum"))
    fixed=d.groupby("fixed_date").agg(n_observed=("timestamp","size"),n_valid=("valid_value","count"),mean_mw=("valid_value","mean"),partial_energy_mwh=("valid_value","sum"))
    s["local_daily_hour_counts"]={str(k):int(v) for k,v in daily.n_observed.value_counts().items()}
    s["days_lt24valid"]=int(daily.n_valid.lt(24).sum())
    for date,row in daily.iterrows():
        t0=pd.Timestamp(date).tz_localize("America/Toronto")
        t1=(pd.Timestamp(date)+pd.Timedelta(days=1)).tz_localize("America/Toronto")
        daily.loc[date,"expected_hours"]=(t1-t0).total_seconds()/3600
    daily["complete_day"]=daily.n_valid.eq(daily.expected_hours)
    daily["energy_mwh_complete_only"]=daily.partial_energy_mwh.where(daily.complete_day)
    daily.to_csv(OUT/f"{name}_target_daily_Toronto.csv")
    daily_comparison.append(valid.assign(date=valid.date.dt.date).merge(daily,left_on="date",right_index=True,how="left").assign(cache=name,convention="Toronto"))
    daily_comparison.append(valid.assign(date=valid.date.dt.date).merge(fixed,left_on="date",right_index=True,how="left").assign(cache=name,convention="UTC_minus5_fixed"))
    m=d.groupby("local_month").agg(n_rows=("timestamp","size"),n_valid=("valid_value","count"),partial_mwh=("valid_value","sum"))
    m["source"]=name
    monthly.append(m.reset_index())
    summary[name]=s
pd.concat(monthly).to_csv(OUT/"target_monthly_partial_sum.csv",index=False)
comparison=pd.concat(daily_comparison)
comparison["difference_mw"]=comparison.mean_mw-comparison.dataparc_mw
comparison.to_csv(OUT/"dataparc_vs_hourly_daily.csv",index=False)
summary["daily_agreement"]={str(key):{"n":int(len(g.dropna(subset=["difference_mw"]))),"mean_abs_difference_mw":float(g.difference_mw.abs().mean()),"max_abs_difference_mw":float(g.difference_mw.abs().max()),"correlation":float(g[["dataparc_mw","mean_mw"]].corr().iloc[0,1])} for key,g in comparison.groupby(["cache","convention"])}
(OUT/"target_source_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2,default=str))

# Reconciliation indépendante contre le classeur KPI, sans modifier ses formules.
kpi_path=MV/"workbook"/"KPI Environnement 2025.xlsx"
kpi_val=openpyxl.load_workbook(kpi_path,read_only=True,data_only=True)
kpi_for=openpyxl.load_workbook(kpi_path,read_only=True,data_only=False)
kp=[]
for row in range(1,30):
    kp.append({"row":row,**{f"{col}_{kind}":book["Rapport"][f"{col}{row}"].value for col in ["A","B","D","N","O","P"] for kind,book in [("value",kpi_val),("formula",kpi_for)]},"P_number_format":kpi_for["Rapport"][f"P{row}"].number_format})
(OUT/"kpi_energy_values_formulas.json").write_text(json.dumps(kp,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
reconciliation=pd.concat(monthly)
reconciliation=reconciliation[(reconciliation.source=="v6") & reconciliation.local_month.str.startswith("2025")].copy()
reconciliation["kpi_electricity_mwh"]=[kpi_val["Rapport"][f"D{r}"].value for r in range(3,15)]
reconciliation["difference_mwh"]=reconciliation.partial_mwh-reconciliation.kpi_electricity_mwh
reconciliation["difference_pct"]=100*reconciliation.difference_mwh/reconciliation.kpi_electricity_mwh
reconciliation.to_csv(OUT/"reconciliation_kpi_2025.csv",index=False)
for book in [kpi_val,kpi_for]:
    book.close()

input_paths=[MV/"workbook"/"DataParc.xlsx",kpi_path,MV/"outputs"/"v6_hourly"/"y_hourly_cache"/"dlb_pi_jiw_tot_9000.csv",MV/"outputs"/"v16_2024_2025"/"pi_hourly_cache"/"dlb_pi_jiw_tot_9000.csv"]
(OUT/"sources_sha256.json").write_text(json.dumps([{ "path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in input_paths],indent=2),encoding="utf-8")
a=pd.read_csv(input_paths[2]);b=pd.read_csv(input_paths[3])
overlap=a.merge(b,on="timestamp",suffixes=("_v6","_v16"),validate="one_to_one")
delta=pd.to_numeric(overlap.value_v6,errors="coerce")-pd.to_numeric(overlap.value_v16,errors="coerce")
overlap_result={"n_overlap":len(overlap),"max_absolute_difference":float(delta.abs().max()),"n_not_exact_equal":int(delta.ne(0).sum()),"v16_questionable":int(b.questionable.astype(str).str.lower().eq("true").sum()),"v16_substituted":int(b.substituted.astype(str).str.lower().eq("true").sum())}
(OUT/"cache_overlap.json").write_text(json.dumps(overlap_result,indent=2),encoding="utf-8")
