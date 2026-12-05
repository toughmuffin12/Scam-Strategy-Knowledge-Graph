from __future__ import annotations
import sys,json,hashlib,pathlib,datetime,os,argparse
ROOT=pathlib.Path(__file__).resolve().parents[2]; EXP=pathlib.Path(__file__).resolve().parent; OUT=ROOT/'outputs/pilot_A_process_aware_joint_release'
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments/01_model_architecture_comparison'))
from sskg_construction.pipeline import run_stage1
from model_adapters import make_client
from uncapped_usage import UncappedUsageLedger
def j(p):return json.loads(p.read_text(encoding='utf-8'))
def w(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser(description='Process-aware Joint extraction; paid execution requires a fresh explicit approval file.')
 parser.add_argument('--dry-run',action='store_true');parser.add_argument('--execute',action='store_true');parser.add_argument('--approval',type=pathlib.Path)
 args=parser.parse_args()
 cfg_path=EXP/'EXPERIMENT_CONFIGURATION.json';cfg=j(cfg_path); frozen=j(ROOT/'experiments/01_model_architecture_comparison/frozen_manifest.json')
 if cfg['frozen_inputs']['report_ids']!=frozen['report_ids']:raise RuntimeError('report_manifest_mismatch')
 if not args.execute:
  print(json.dumps({'status':'dry_run','api_requests':0,'reports':len(frozen['report_ids']),'model':cfg['B']['model_id'],'prompt_sha256':cfg['B']['prompt_sha256'],'requires_fresh_approval':True},indent=2));return
 if not args.approval or not args.approval.is_file():raise RuntimeError('fresh_approval_file_required')
 approval=j(args.approval)
 if approval.get('approved') is not True or approval.get('configuration_sha256')!=h(cfg_path):raise RuntimeError('fresh_approval_or_configuration_hash_mismatch')
 if not os.environ.get('OPENAI_API_KEY'):raise RuntimeError('credentials_missing_no_request_sent')
 source_value=os.environ.get('SSKG_PILOT_A_SOURCE_ROOT')
 if not source_value:raise RuntimeError('SSKG_PILOT_A_SOURCE_ROOT_required')
 source_root=pathlib.Path(source_value)
 records=[]
 for rid in frozen['report_ids']:
  p=source_root/rid/'input/narrative.txt'; text=p.read_text(encoding='utf-8',newline='') if False else p.read_bytes().decode('utf-8')
  digest=hashlib.sha256(text.encode('utf-8')).hexdigest()
  if digest!=cfg['execution_manifest_narrative_hashes'][rid]:raise RuntimeError('narrative_hash_mismatch:'+rid)
  records.append((rid,text,digest))
 overlay=EXP/'runtime_overlay'; prompt=overlay/'prompts/joint_extraction.txt'; schema=overlay/'schemas/joint_output.schema.json'
 if h(prompt)!=cfg['B']['prompt_sha256'] or h(schema)!=h(ROOT/'schemas/joint_output.schema.json'):raise RuntimeError('prompt_or_schema_hash_mismatch')
 OUT.mkdir(parents=True,exist_ok=True); probe=OUT/'.write_probe';probe.write_text('ok',encoding='ascii');assert probe.read_text(encoding='ascii')=='ok';probe.unlink()
 m={'model_key':'gpt_6_luna','api_model_id':'gpt-6-luna','label':'GPT-6 Luna','reasoning_capable':True,'reasoning_effort':'medium','max_output_tokens_documented':128000,'standard_prices_usd_per_million_tokens':{'input':0.1,'cached_input':0.01,'cache_write_30m':0.125,'output':0.5}}
 p=m['standard_prices_usd_per_million_tokens']; ledger=UncappedUsageLedger(p['input'],p['output'],OUT/'usage_state.json',cached_input_usd_per_million=p['cached_input'],cache_write_30m_usd_per_million=p['cache_write_30m'])
 gen=j(ROOT/'experiments/01_model_architecture_comparison/comparison_config.json')['generation']; client=make_client(m,gen,ledger,'default')
 w(OUT/'execution_manifest.json',{'status':'running','report_ids':[x[0] for x in records],'approved_uncapped':True,'model':'gpt-6-luna','reasoning_effort':'medium','prompt_sha256':h(prompt),'schema_sha256':h(schema),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'max_attempts_per_call':2,'output_length_limit':'none'})
 results=[]
 for i,(rid,text,digest) in enumerate(records,1):
  graph=run_stage1(rid,text,client,overlay,OUT/'gpt_6_luna','joint')
  results.append({'report_id':rid,'status':graph.get('status'),'nodes':len(graph.get('nodes',[])),'edges':len(graph.get('edges',[])),'unresolved':len(graph.get('unresolved',[])),'narrative_sha256':digest})
  w(OUT/'progress.json',{'completed':i,'total':10,'results':results,'usage':ledger.snapshot(),'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 final={'status':'completed','results':results,'usage':ledger.snapshot(),'prompt_sha256':h(prompt),'schema_sha256':h(schema),'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'output_length_limit':'none'};w(OUT/'execution_manifest.json',final);print(json.dumps(final,indent=2))
if __name__=='__main__':main()
