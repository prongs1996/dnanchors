"""Matched read sampling only. Ground-truth assignments never enter decoding."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,mmap,random
import numpy as np

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def provenance(directory):
 directory=Path(directory);plan=directory/'pools/matching_plan.json'
 manifests={}
 for sub in ('audit','pools'):
  p=directory/sub/'SHA256.json';entries=json.loads(p.read_text())
  for name,expected in entries.items():
   if digest(directory/sub/name)!=expected:raise ValueError(f'Matched source changed: {sub}/{name}')
  manifests[sub]=digest(p)
 report=json.loads(plan.read_text())
 return {'protocol':report['protocol'],'matching_plan_sha256':digest(plan),'asset_manifest_hashes':manifests,'mean_error_percent':report['actual_error_percent'],'substitution_percent':report['substitution_percent'],'insertion_percent':report['insertion_percent'],'deletion_percent':report['deletion_percent'],'target_definition':report['target_definition'],'ground_truth_scope':'sampling and post-decoding evaluation only','physical_encoder_validation_sha256':digest(directory/'encoder_validation/validation.json')}

@lru_cache(maxsize=8)
def pool(directory,group,piece):
 root=Path(directory)
 data=np.load(root/'pools'/f'{group}_piece_{piece:02d}.npz')
 rows=data['rows'];lookup={int(k):(int(start),int(count)) for k,start,count in zip(data['keys'],data['starts'],data['counts'])}
 audit=np.load(root/'audit'/f'{group}.npy',mmap_mode='r')
 info=json.loads((root/'audit'/f'{group}.json').read_text())
 return rows,lookup,audit,info

@lru_cache(maxsize=2)
def plan(directory):return json.loads((Path(directory)/'pools/matching_plan.json').read_text())

def sample(directory,codec,variant,piece,pieces,seed,cap):
 directory=str(Path(directory).resolve());p=plan(directory)
 if pieces not in (1,10):raise ValueError('Matched design supports full pool or original 10 FASTQ pieces')
 if cap!=p['reads_per_search']:raise ValueError('Matched protocol fixes max-reads=20400; create a new quota plan to change it')
 group=f'{codec}_{variant}';selected_piece=piece if pieces==10 else 0
 rows,lookup,audit,info=pool(directory,group,selected_piece)
 schedule=[s*65536+i*256+d for s,i,d,n in p['quotas'] for _ in range(n)]
 random.Random(seed).shuffle(schedule);schedule=np.asarray(schedule,dtype=np.int64)
 # Independent uniform record draws, with identical error-stratum order in
 # all four groups. Same group/seed yields identical reads for the ablation.
 draw_seed=int.from_bytes(hashlib.sha256(f'{group}/{selected_piece}/{seed}'.encode()).digest()[:8],'little')
 rng=np.random.default_rng(draw_seed);chosen=np.empty(cap,dtype=np.int64)
 for key in np.unique(schedule):
  pos=np.flatnonzero(schedule==key);start,count=lookup[int(key)]
  if len(pos)>count:raise ValueError('Insufficient finite-population support')
  chosen[pos]=rows[start+rng.choice(count,size=len(pos),replace=False)]
 selected=audit[chosen]
 assert len(np.unique(chosen))==cap
 assert np.array_equal(selected['s'].astype(np.int64)*65536+selected['i'].astype(np.int64)*256+selected['d'],schedule)
 reads=[]
 with open(info['source']['path'],'rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
  for row in selected:
   mm.seek(int(row['offset']));ordinal,read=mm.readline().rstrip(b'\n').split(b'\t')
   if int(ordinal)!=row['ordinal']:raise ValueError('TSV offset provenance mismatch')
   reads.append(read.decode('ascii'))
 N=info['source']['records'];start=N*(piece-1)//pieces;end=N*piece//pieces
 assert np.all((selected['ordinal']>start)&(selected['ordinal']<=end))
 sid=np.stack([selected['s'],selected['i'],selected['d']],axis=1).astype(np.int64)
 prefix=np.cumsum(sid,axis=0)
 return reads,{'index_sha256':info['source']['sha256'],'piece_start_zero_based':start,'piece_end_exclusive':end,'available_reads':len(rows),'original_record_ordinals_in_sample_order':selected['ordinal'].tolist(),'matched_annotation_rows_in_sample_order':chosen.tolist(),'matching_plan_sha256':digest(Path(directory)/'pools/matching_plan.json'),'error_stratum_sequence_sha256':hashlib.sha256(schedule.tobytes()).hexdigest(),'sample_seed':seed,'record_draw_seed':draw_seed,'error_totals_sid':sid.sum(axis=0).tolist(),'error_rates_percent_sid':(sid.mean(axis=0)*100/176).tolist(),'error_totals_sid_at_tested_counts':{str(n):prefix[n-1].tolist() for n in range(255,cap+1,255)},'reference_abundance_counts_for_evaluation_only':np.bincount(selected['ref'],minlength=255).tolist(),'missing_reference_ids_in_sample':np.flatnonzero(np.bincount(selected['ref'],minlength=255)==0).tolist(),'index_error_percent':float(selected['index_edits'].sum()*100/(cap*4)),'middle_region_error_percent':float(selected['middle_edits'].sum()*100/(cap*8))}
