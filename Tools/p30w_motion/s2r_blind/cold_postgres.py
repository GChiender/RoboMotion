"""Local ephemeral PostgreSQL 18 instance. No TCP sockets, current OS user, private Unix socket."""
from pathlib import Path
from contextlib import contextmanager
import os, sys, subprocess, gzip, json, hashlib, re, tempfile, pwd
from .cold_restore import RUN,CAP,check,hashed,emit

ORDER={'runs':('id',1),'imu':('send_ns',107231),'joints':('send_ns',268062),'events':('stream,ts_ns,ordinal',10602)}
TYPES={'integer','bigint','boolean','text','jsonb','text[]','integer[]','double precision[]','timestamp with time zone'}
PIN='867556659f9dd07f9c8899a94a08f80713076644a22a10d5c72264d486486807'

def definition(columns):
    result=[]
    for key,typ in columns:
        check(re.fullmatch('[a-z][a-z_0-9]*',key) and typ in TYPES,'bad column')
        result.append('"'+key+'" '+typ)
    return ','.join(result)

@contextmanager
def cluster(tmp):
    import psycopg
    pg=Path.home()/'.local/share/robodog-store/pg/usr'
    binary=pg/'lib/postgresql/18/bin'
    with tempfile.TemporaryDirectory(dir=tmp) as d,tempfile.TemporaryDirectory(dir='/tmp') as short:
        folder=Path(d).resolve()
        data=folder/'db'
        env=dict(LANG='C',LC_ALL='C',PATH='/bin:/usr/bin',HOME=d,
            LD_LIBRARY_PATH=str(pg/'lib/x86_64-linux-gnu'))
        def run(*args):
            subprocess.run([binary/args[0],*args[1:]],check=True,env=env,stdout=subprocess.DEVNULL)
        run('initdb','--no-sync','--locale=C','--encoding=UTF8','--auth-local=peer',
            '--auth-host=reject','-D',data)
        def ctl(*args):
            run('pg_ctl','-D',data,'-w',*args)
        ctl('start','-l',folder/'log','-o',
            '-c listen_addresses= -k '+short+' -c shared_buffers=32MB -c max_connections=8 -c max_parallel_workers=0 -c jit=off')
        try:
            with psycopg.connect(host=short,dbname='postgres',port=5432,user=pwd.getpwuid(os.getuid()).pw_name,
                                  passfile=str(folder/'noauth'),connect_timeout=4) as cx:
                check(cx.execute("SELECT current_setting('listen_addresses'),current_setting('data_directory')").fetchone()==('',str(data)),'not private')
                yield cx
        finally:
            ctl('stop','-m','fast')

def restore(folder,tmp):
    root=folder/'备份/索引/PostgreSQL'
    schema=root/'schema.json'
    check(hashed(schema)==PIN,'invalid schema')
    meta=json.loads(schema.read_text())
    check(meta['capture_id']==CAP and meta['run_id']==RUN and meta['tables'].keys()==ORDER.keys(),'record identity')
    check(meta['sha256']==hashed(root.parent/'全场母源.npz'),'wrong telemetry')
    rows=[]
    with cluster(tmp) as cx, cx.cursor() as cursor:
        version=cx.execute("SHOW server_version").fetchone()[0]
        print('isolated',version,flush=True)
        cursor.execute("SET TIME ZONE 'UTC'")
        cursor.execute("SET extra_float_digits=3")
        for table,(order,n) in ORDER.items():
            info=meta['tables'][table]
            data=root/(table+'.copy.txt.gz')
            check(hashed(data)==info['sha256'] and info['rows']==n,'copy mismatch')
            cursor.execute(f'CREATE TABLE {table} ({definition(info["columns"])})')
            with gzip.open(data,'rb') as stream, cursor.copy(f'COPY {table} FROM STDIN') as cp:
                for chunk in iter(lambda:stream.read(1024*1024),b''):
                    cp.write(chunk)
            key='id' if table=='runs' else 'run_id'
            cursor.execute(f'SELECT count(*),count(*) FILTER(WHERE {key} IS DISTINCT FROM %s) FROM {table}',(RUN,))
            check(cursor.fetchone()==(n,0),'wrong run')
            cx.commit()
            out=hashlib.sha256()
            with cursor.copy(f'COPY (SELECT * FROM {table} ORDER BY {order}) TO STDOUT') as cp:
                for chunk in cp:
                    out.update(chunk)
            check(out.hexdigest()==info['plain_sha256'],'COPY round-trip failed')
            rows.append(dict(table_name=table,rows=n,sha256=out.hexdigest(),plain_equal=1,version=version))
            print('plain verified',table,n,flush=True)
        cursor.execute('SELECT count(*) FROM joints WHERE cardinality(q)=16 AND cardinality(dq)=16 AND cardinality(tau)=16')
        check(cursor.fetchone()==(268062,),'joint width')
    emit(folder/'数据表.csv',rows)

if __name__=='__main__':
    os.umask(0o077)
    restore(Path(sys.argv[1]),Path(sys.argv[1]).parent)
