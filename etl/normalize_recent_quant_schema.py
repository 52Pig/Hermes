"""Normalize recent quant_data i lists to the legacy object schema."""
from __future__ import annotations
import argparse,json,os,tempfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(r'D:\tool\dataset\quant_data'));p.add_argument('--from-date',default='20260101');args=p.parse_args(); changed=0
 for path in sorted(args.root.glob('hs_quant_base_*.json')):
  if path.stem[-8:]<args.from_date: continue
  fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd);tmp=Path(name)
  try:
   with path.open(encoding='utf-8-sig') as src, tmp.open('w',encoding='utf-8',newline='\n') as tmpf:
    for line in src:
     obj=json.loads(line)
     for code,value in obj.items():
      meta=value.get('i')
      if isinstance(meta,list) and len(meta)>=6:
       value['i']={'name':value.get('name',''),'industry_name':meta[2],'total_mv':meta[0]*100000000,'circ_mv':meta[1]*100000000,'xt_bk':[meta[3]] if meta[3] else [],'pe_ttm':meta[4],'pb_mrq':meta[5],'schema_version':2,'metadata_source':'tdxquant/eastmoney'}
     tmpf.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
   os.replace(tmp,path);changed+=1
  finally: tmp.unlink(missing_ok=True)
 print('normalized_files',changed)
if __name__=='__main__':main()
