"""Compare actual shipped bytecode/configs; ignore filenames and line numbers."""
import dis
import hashlib
import json
import marshal
from pathlib import Path
import types
import difflib
from PyInstaller.archive.readers import CArchiveReader
import yaml

ROOT=Path(__file__).resolve().parents[1]
OLD=Path('D:/Program Files/IdentityVTreasureAssistant')
NEW=Path('D:/IVH/软件发布/第五人格摸金助手_2.0.0_正式发布/application')
OUT=ROOT/'reports/misfortune_release_audit_20261108'


def normalized(c):
    if isinstance(c,types.CodeType):
        return (c.co_code.hex(),tuple(normalized(x) for x in c.co_consts),c.co_names,
                c.co_varnames,c.co_freevars,c.co_cellvars,c.co_argcount,
                c.co_posonlyargcount,c.co_kwonlyargcount,c.co_flags,c.co_exceptiontable.hex())
    if isinstance(c,(tuple,frozenset)):
        return tuple(normalized(x) for x in c)
    return repr(c)


def flatten_code(code,prefix=''):
    result={}
    for child in code.co_consts:
        if isinstance(child,types.CodeType):
            name=prefix+child.co_name
            result[name]=child
            result.update(flatten_code(child,name+'.'))
    return result


def module_codes(path):
    archive=CArchiveReader(str(path))
    pyz=archive.open_embedded_archive('PYZ.pyz')
    result={k:pyz.extract(k) for k in pyz.toc if k.startswith('src.')}
    for key,entry in archive.toc.items():
        if key=='localize_frame': result[key]=marshal.loads(archive.extract(key))
    return result


def diff_dict(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        result=[]
        for key in sorted(a.keys()|b.keys()):
            name=prefix+'.'+key if prefix else key
            if key not in a:result.append(dict(key=name,old='<missing>',new=b[key]))
            elif key not in b:result.append(dict(key=name,old=a[key],new='<missing>'))
            else:result.extend(diff_dict(a[key],b[key],name))
        return result
    return [] if a==b else [dict(key=prefix,old=a,new=b)]


def instructions(code):
    # Offsets and source line shifts are omitted for review readability.
    return [i.opname+' '+(('<code '+i.argval.co_name+'>') if isinstance(i.argval,types.CodeType) else i.argrepr)
            for i in dis.get_instructions(code)]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report={}
    for group,relative in [('main','GameMapIdentifier.exe'),('worker','game_map_localizer/GameMapLocalizer.exe')]:
        a,b=module_codes(OLD/relative),module_codes(NEW/relative)
        result={'added_modules':sorted(b.keys()-a.keys()),'removed_modules':sorted(a.keys()-b.keys()),'changed':{},'identical':[]}
        for name in sorted(a.keys()&b.keys()):
            if normalized(a[name])==normalized(b[name]):
                result['identical'].append(name);continue
            aa,bb=flatten_code(a[name]),flatten_code(b[name])
            changed=[n for n in aa.keys()&bb.keys() if normalized(aa[n])!=normalized(bb[n])]
            leaf=[n for n in changed if instructions(aa[n])!=instructions(bb[n])
                  or (aa[n].co_argcount,aa[n].co_kwonlyargcount)!=(bb[n].co_argcount,bb[n].co_kwonlyargcount)]
            result['changed'][name]=dict(changed_functions=sorted(leaf),
                added_functions=sorted(bb.keys()-aa.keys()),removed_functions=sorted(aa.keys()-bb.keys()))
            directory=OUT/group/name
            directory.mkdir(parents=True,exist_ok=True)
            for n in leaf:
                diff='\n'.join(difflib.unified_diff(instructions(aa[n]),instructions(bb[n]),fromfile='1.0.13',tofile='2.0.0',n=5))
                (directory/(n.replace('<','_').replace('>','_')+'.diff')).write_text(diff,encoding='utf-8')
        report[group]=result
    configs={}
    for p in (OLD/'config').glob('*.json'):
        target=NEW/'config'/p.name
        if not target.exists():continue
        aa=json.loads(p.read_text(encoding='utf-8-sig'));bb=json.loads(target.read_text(encoding='utf-8-sig'))
        changes=diff_dict(aa,bb)
        if changes:configs[p.name]=changes
    report['configs']=configs
    report['localizer_yaml']=diff_dict(yaml.safe_load((OLD/'game_map_localizer/config.yaml').read_text(encoding='utf-8-sig')),
                                     yaml.safe_load((NEW/'game_map_localizer/config.yaml').read_text(encoding='utf-8-sig')))
    (OUT/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{m:v['changed_functions'] for m,v in report[k]['changed'].items()} for k in ['main','worker']},ensure_ascii=False,indent=2))
    print('Changed config files:',list(configs))
    print('YAML changes:',len(report['localizer_yaml']))


if __name__=='__main__':main()
