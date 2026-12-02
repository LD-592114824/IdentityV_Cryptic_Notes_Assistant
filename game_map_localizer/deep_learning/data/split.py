from __future__ import annotations
import argparse,csv,random
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42);args=p.parse_args(); rows=list(csv.DictReader(args.manifest.open(encoding='utf-8'))); rows=[r for r in rows if r.get('status')=='completed']; rng=random.Random(args.seed); rng.shuffle(rows); buckets=[[] for _ in range(5)]
 for i,row in enumerate(rows): buckets[i%5].append(row)
 args.output.parent.mkdir(parents=True,exist_ok=True)
 with args.output.open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['sample_id','fold','group_id']);
  for fold,bucket in enumerate(buckets):
   for row in bucket:w.writerow([row['sample_id'],fold,row.get('group_id','')])
if __name__=='__main__':main()
