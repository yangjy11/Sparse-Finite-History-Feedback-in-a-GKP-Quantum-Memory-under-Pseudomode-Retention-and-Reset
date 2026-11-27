"""Atomic, numeric-only cycle checkpoints. No pickle and no branch pruning."""
import io,json,zipfile,os,hashlib
from pathlib import Path
import numpy as np

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def save_checkpoint(engine,folder,identity,step,states,rows,weights,control_sum,max_action,instrument_nodes,max_states):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    # Keep the previous committed generation until the new one is fully committed.
    name=f'cycle_{step:03d}.zip';target=folder/name;tmp=folder/(name+'.tmp')
    metadata=dict(identity=identity,step=step,rows=rows,weights=weights,control_sum=control_sum,
        max_action=max_action,instrument_nodes=instrument_nodes,max_states=max_states,
        snapshots=engine.snapshots,branches=[])
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for i,(key,(state,signs,previous)) in enumerate(states.items()):
            metadata['branches'].append(dict(signs=list(signs),previous=list(previous),key_signs=list(key[0]),key_bytes=key[1].hex()))
            with z.open(f'state_{i}.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,state.detach().cpu().numpy(),allow_pickle=False)
        z.writestr('metadata.json',json.dumps(metadata,allow_nan=False))
    os.replace(tmp,target)
    manifest=dict(file=name,sha256=digest(target),identity=identity,step=step)
    marker=folder/'LATEST.json';old=json.loads(marker.read_text()) if marker.exists() else None
    pending=folder/'LATEST.json.tmp';pending.write_text(json.dumps(manifest),encoding='utf-8');os.replace(pending,marker)
    # Only delete the previously verified, explicitly named generation in this directory.
    if old and old['file']!=name:
        stale=(folder/old['file']).resolve()
        if stale.parent==folder.resolve() and stale.name.startswith('cycle_') and stale.suffix=='.zip':stale.unlink(missing_ok=True)

def load_checkpoint(engine,folder,identity):
    marker=Path(folder)/'LATEST.json'
    if not marker.exists():return None
    manifest=json.loads(marker.read_text());path=(Path(folder)/manifest['file']).resolve()
    if path.parent!=Path(folder).resolve() or manifest['identity']!=identity:raise ValueError('checkpoint contract mismatch')
    if digest(path)!=manifest['sha256']:raise ValueError('checkpoint checksum mismatch')
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('metadata.json'))
        if meta['identity']!=identity or meta['step']!=manifest['step']:raise ValueError('checkpoint identity mismatch')
        states={}
        for i,entry in enumerate(meta['branches']):
            with z.open(f'state_{i}.npy') as f:array=np.lib.format.read_array(f,allow_pickle=False)
            expected=2*engine.config.N*engine.config.pseudomode_fock_dim
            if array.shape!=(expected,expected) or array.dtype!=np.complex128 or not np.isfinite(array).all():raise ValueError('invalid checkpoint state')
            key=(tuple(entry['key_signs']),bytes.fromhex(entry['key_bytes']))
            states[key]=(engine.torch.as_tensor(array,device=engine.device),tuple(entry['signs']),tuple(entry['previous']))
        engine.snapshots=meta['snapshots'];engine.step=meta['step']
        engine.rows_seen=list(meta['rows'])
        meta['states']=states
        return meta
