"""Atomic experiment files, append-only logs, and checkpoint rollback."""
from pathlib import Path
import json,os
import torch
from .config import plain

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)

def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as file:
        for row in rows:file.write(json.dumps(plain(row),ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,path)

def append_jsonl(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as file:
        file.write(json.dumps(plain(row),ensure_ascii=False,allow_nan=False)+'\n')

def checkpoint(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as file:
        torch.save(value,file);file.flush();os.fsync(file.fileno())
    os.replace(temporary,path)

def read_checkpoint(path):
    # Only load checkpoints produced by this user's local training runs.
    return torch.load(Path(path),map_location='cpu',weights_only=False)

def rollback_log(path,interaction):
    path=Path(path)
    if not path.exists():return
    rows=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if row.get('interaction',0)<=interaction:rows.append(row)
    write_jsonl(path,rows)
