"""Four-GPU pool control over `lab-ssh` (replaces the old paramiko-based lab_control.py transport).

The remote snippets are the ones in experiments/scheduling_matrix_20261117/lab_control.py (start / launch / status /
stop_owned), unchanged except for:
  * root is /home/lhy/scheduling-matrix-20261117 on every host;
  * `--offload {none,lru,arc}` appends vLLM 0.30 native CPU KV offloading (OffloadingConnector) to the otherwise
    identical b8 engine argv: --kv-offloading-size GiB, --kv-offloading-backend native, and the CPU-tier
    eviction policy through kv_connector_extra_config.

Usage:
  python pool_ctl.py start  --hosts asus03,asus02 [--offload lru --offload-gib 150]
  python pool_ctl.py helpers --hosts asus03,asus02          # gpu_watch.py + forwarder_fc.py on each host
  python pool_ctl.py launch --host asus03 --label online-c9 --manifest plans/online-C-b9.json [--keep-engines]
  python pool_ctl.py status --hosts asus03,asus02
  python pool_ctl.py stop   --hosts asus03,asus02           # SIGTERM only to exact owned pids
"""
from __future__ import annotations

import argparse
import json
import subprocess

ROOT = '/home/lhy/scheduling-matrix-20261117'
PYTHON = '/home/lhy/triage/.venv/bin/python'
MODEL = '/home/lhy/triage/models/llama-3.1-8b'


def remote(host: str, code: str, timeout: int = 120) -> dict:
    script = f"{PYTHON} - <<'PYEOF'\n{code}\nPYEOF\n"
    out = subprocess.run(['lab-ssh', 'exec', host, '-', '-t', str(timeout)], input=script, text=True,
                         capture_output=True, timeout=timeout + 60)
    if out.returncode != 0:
        raise RuntimeError(f'{host}: {out.stderr[-1500:]}')
    return json.loads(out.stdout.strip().splitlines()[-1])


def engine_extra(offload: str, gib: int) -> list[str]:
    if offload == 'none':
        return []
    cfg = {'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
           'kv_connector_extra_config': {'eviction_policy': offload}}
    return ['--kv-offloading-size', str(gib), '--kv-offloading-backend', 'native',
            '--kv-transfer-config', json.dumps(cfg, separators=(',', ':'))]


START = r'''import os,pwd,pathlib,subprocess,json,socket,datetime
assert pwd.getpwuid(os.getuid()).pw_name=='lhy'
root=pathlib.Path(ROOT)
for name in ['logs','src','data','plans','results','telemetry','online-src']: (root/name).mkdir(parents=True,exist_ok=True)
run=lambda a:subprocess.check_output(a,text=True,timeout=20).strip()
gpu_rows=[x.split(',') for x in run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']).splitlines()]
gpu_map={int(x[0]):x[1].strip() for x in gpu_rows}
if run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']).strip(): raise RuntimeError('Existing GPU compute process: start refused')
if any(float(x[2])>512 or float(x[3])>5 for x in gpu_rows): raise RuntimeError('GPUs are not idle')
state=root/'engines.json'
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
if state.exists():(root/'logs'/('engine-identities-before-'+stamp+'.json')).write_bytes(state.read_bytes())
records=[]
for gpu in (0,1):
 port=29740+gpu
 with socket.socket() as s:s.bind(('0.0.0.0',port))
 env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'VLLM_USE_FLASHINFER_SAMPLER':'0','VLLM_SERVER_DEV_MODE':'1','VLLM_NO_USAGE_STATS':'1','HF_HUB_DISABLE_TELEMETRY':'1','DO_NOT_TRACK':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
 triage=pathlib.Path(PYTHON).parents[2]
 env['CPATH']=str(triage/'pyinc/python3.10')+':'+str(triage/'pyinc')
 argv=[PYTHON,str(pathlib.Path(PYTHON).with_name('vllm')),'serve',MODEL,'--served-model-name','llama','--host','127.0.0.1','--port',str(port),'--dtype','bfloat16','--tensor-parallel-size','1','--gpu-memory-utilization','0.8','--max-model-len','65536','--max-num-seqs','64','--max-num-batched-tokens','8192','--block-size','16','--num-gpu-blocks-override','8192','--enable-prefix-caching','--enable-prompt-tokens-details','--enforce-eager','--seed','17']+EXTRA
 log_path=root/'logs'/('engine-'+str(gpu)+'-'+stamp+'.log')
 with log_path.open('xb') as log:
  proc=subprocess.Popen(argv,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 stat=(pathlib.Path('/proc')/str(proc.pid)/'stat').read_text().rsplit(')',1)[1].split()
 records.append({'host':HOST,'gpu':gpu,'uuid':gpu_map[gpu],'pid':proc.pid,'start_ticks':stat[19],'argv':argv,'port':port,'log':str(log_path),'started_utc':stamp,'model':MODEL,'kv_blocks':8192,'block_size':16,'offload':OFFLOAD})
state.write_text(json.dumps(records,indent=2));print(json.dumps(records))
'''

LAUNCH = r'''import pathlib,subprocess,os,json,datetime
r=pathlib.Path(ROOT);identity=r/(LABEL+'-driver.json')
if identity.exists():
 d=json.loads(identity.read_text());p=pathlib.Path('/proc')/str(d['pid'])
 if p.exists() and (p/'stat').read_text().rsplit(')',1)[1].split()[19]==d['start_ticks']:raise RuntimeError('Driver already running')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
log_path=r/'logs'/(LABEL+'-'+stamp+'.log')
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'})
with log_path.open('xb') as log:p=subprocess.Popen(ARGV,cwd=r,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
ticks=(pathlib.Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
d={'pid':p.pid,'start_ticks':ticks,'argv':ARGV,'log':str(log_path),'started_utc':stamp}
identity.write_text(json.dumps(d,indent=2));print(json.dumps(d))
'''

STATUS = r'''import os,pathlib,json,urllib.request,subprocess
root=pathlib.Path(ROOT);rows=[]
for e in json.loads((root/'engines.json').read_text()) if (root/'engines.json').exists() else []:
 p=pathlib.Path('/proc')/str(e['pid']);live=False
 try:live=(p/'stat').read_text().rsplit(')',1)[1].split()[19]==e['start_ticks']
 except FileNotFoundError:pass
 health=False
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+str(e['port'])+'/health',timeout=3) as r:health=r.status==200
 except Exception:pass
 rows.append({'gpu':e['gpu'],'pid':e['pid'],'live':live,'healthy':health,'offload':e.get('offload'),'log_tail':'' if health else pathlib.Path(e['log']).read_text(errors='replace')[-600:]})
drivers=[]
for q in root.glob('*-driver.json'):
 d=json.loads(q.read_text());p=pathlib.Path('/proc')/str(d['pid'])
 try:alive=(p/'stat').read_text().rsplit(')',1)[1].split()[19]==d['start_ticks']
 except FileNotFoundError:alive=False
 drivers.append({'name':q.name,'live':alive,'pid':d['pid'],'log':d['log'],'log_tail':pathlib.Path(d['log']).read_text(errors='replace')[-700:] if alive else ''})
print(json.dumps({'host':HOST,'engines':rows,'drivers':drivers,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()}))
'''

STOP = r'''import os,pathlib,json,signal
r=pathlib.Path(ROOT);sent=[]
records=json.loads((r/'engines.json').read_text()) if (r/'engines.json').exists() else []
records += [json.loads(p.read_text()) for p in r.glob('*-driver.json')]
for e in records:
 p=pathlib.Path('/proc')/str(e['pid'])
 try:
  if (p/'stat').read_text().rsplit(')',1)[1].split()[19]!=e['start_ticks']:continue
  if (p/'cmdline').read_bytes().decode().split(chr(0))[:-1]!=e['argv']:raise RuntimeError('Command identity mismatch')
  os.kill(e['pid'],signal.SIGTERM);sent.append(e['pid'])
 except FileNotFoundError:pass
print(json.dumps({'signalled_exact_owned_pids':sent}))
'''


def fill(code: str, **kw) -> str:
    for k, v in kw.items():
        code = code.replace(k, repr(v))
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['start', 'helpers', 'launch', 'status', 'stop'])
    ap.add_argument('--hosts', default='')
    ap.add_argument('--host', default='')
    ap.add_argument('--offload', choices=['none', 'lru', 'arc'], default='none')
    ap.add_argument('--offload-gib', type=int, default=150)
    ap.add_argument('--label', default='')
    ap.add_argument('--manifest', default='')
    ap.add_argument('--keep-engines', action='store_true')
    a = ap.parse_args()
    hosts = [h for h in a.hosts.split(',') if h]
    if a.action == 'start':
        for h in hosts:
            code = fill(START, ROOT=ROOT, PYTHON=PYTHON, MODEL=MODEL, HOST=h, OFFLOAD=a.offload)
            code = code.replace('+EXTRA', '+' + repr(engine_extra(a.offload, a.offload_gib)))
            print(json.dumps({'started': h, 'engines': [e['pid'] for e in remote(h, code)]}), flush=True)
    elif a.action == 'helpers':
        for h in hosts:
            for script, label in [('../online-src/gpu_watch.py', 'monitor'), ('../online-src/forwarder_fc.py', 'forwarder')]:
                argv = [PYTHON, ROOT + '/src/' + script]
                print(json.dumps({h: remote(h, fill(LAUNCH, ROOT=ROOT, LABEL=label, ARGV=argv))}), flush=True)
    elif a.action == 'launch':
        argv = [PYTHON, ROOT + '/online-src/online_driver.py', '--manifest', ROOT + '/' + a.manifest]
        if a.keep_engines:
            argv.append('--keep-engines')
        print(json.dumps(remote(a.host, fill(LAUNCH, ROOT=ROOT, LABEL=a.label, ARGV=argv))))
    elif a.action == 'status':
        for h in hosts:
            print(json.dumps(remote(h, fill(STATUS, ROOT=ROOT, HOST=h)), ensure_ascii=False))
    elif a.action == 'stop':
        for h in hosts:
            print(json.dumps({h: remote(h, fill(STOP, ROOT=ROOT))}))


if __name__ == '__main__':
    main()
