"""Rejoue les calculs livrés avec le Python courant. Installer requirements.txt avant."""
from pathlib import Path
import sys,subprocess,os,json,hashlib
HERE=Path(__file__).resolve().parent
env=os.environ.copy()
env['PYTHONUTF8']='1'
if (HERE/'runtime_packages').exists(): env['PYTHONPATH']=str(HERE/'runtime_packages')
steps=['table_horaire/construire_table_2025.py','audit_historique/reproduire_historique.py',
       'modeliser.py','diagnostics_finalistes.py','table_horaire/weekly/comparer_hebdomadaire.py','audit_historique/qa_moteur.py']
def main():
    manifest=HERE.parent/'MANIFEST_PAQUET.json'
    if manifest.exists():
        entries=json.loads(manifest.read_text(encoding='utf-8'))['files']
        missing=[]
        for e in entries:
            if not e['path'].startswith('model/'):continue
            path=HERE.parent/e['path']
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=e['sha256']:missing.append(e['path'])
        if missing:raise RuntimeError(f'Sources absentes ou modifiées: {missing}')
    logs=HERE/'rejeu_logs';logs.mkdir(exist_ok=True)
    for i,step in enumerate(steps):
        print(f'{i+1}/{len(steps)} {step}',flush=True)
        r=subprocess.run([sys.executable,str(HERE/step)],cwd=HERE.parent,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (logs/f'{i+1}_{Path(step).stem}.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
        if r.returncode:raise RuntimeError(f'Échec {step}, voir log')
    print('Calculs et QA terminés. Le rapport HTML livré reste un instantané vérifié de cette exécution.')
if __name__=='__main__':main()
