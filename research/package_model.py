"""Create a local, source-only Mac decoder bundle plus the selected checkpoint.
The training and test data, notebook, other weights, local paths, and compiled binaries are excluded.
"""
from pathlib import Path
import shutil,os,stat,argparse,hashlib,json,zipfile,subprocess,sys
from reference import load_run,phases,np
from corpus import HERE,filehash
from sample import Model

def build(src,dest):
    c,w,cfg=load_run(src)
    del w
    dest.mkdir(exist_ok=False,parents=True)
    for name in ['sample.py','config.py','inference.hpp','predict.cpp','history.hpp','adaptive.hpp','stream.cpp','build_predict.sh']:
        shutil.copy2(HERE/name,dest/name)
    # Only the standalone build is supported in this bundle.
    p=dest/'stream.cpp'
    src_code=p.read_text()
    header=src_code[:src_code.index('namespace live {')]
    assert 'BYTE_STANDALONE' in header
    p.write_text('#include "inference.hpp"\n'+src_code[len(header):])
    model=dest/'model';model.mkdir()
    for k in ['complete.json','run.json']:shutil.copy2(src/k,model/k)
    # Copy rather than link public bundle contents back to the experiment.
    shutil.copyfile(src/'weights.safetensors',model/'weights.safetensors')
    np.save(model/'rotation.npy',phases(c,3457).numpy(),allow_pickle=False)
    (dest/'requirements.txt').write_text('numpy>=1.26\nsafetensors>=0.4\n')
    note=f"""# {cfg['network']} の推論用モデル

英語・日本語・Python コードを学習した、次の 1 バイトを予測する小型モデル。学習済み重みは {c.count():,} 個。seed {cfg['seed']}。入力は UTF-8 などの生バイトで、257 番目の候補が文書の終端。会話形式の指示に合わせる学習はしていません。

## Apple Silicon Mac での使用

Python 3.11 以降、Xcode Command Line Tools、NumPy と safetensors が必要です。このフォルダで一度ビルドしてください。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash build_predict.sh
.venv/bin/python sample.py model --prompt 'def square(x)' --bytes 80
.venv/bin/python sample.py model --prompt '日本の首都は' --temperature 0 --bytes 60
.venv/bin/python sample.py model --score README.md
.venv/bin/python sample.py model --score README.md --post
.venv/bin/python sample.py model --score README.md --adaptive
```

初回の依存関係を用意した後はオフラインで動きます。生成結果は JSON で表示します。生成バイトが UTF-8 の途中で切れた場合、表示上は置換文字が入り、正確な値は hex に残ります。生成したコードを実行する機能はありません。

## 条件

- 通常は学習済みの本体だけを使います。--post は現在の窓に現れた並びや予測誤差を使って補正します。--adaptive はさらに、直前までの出力の偏りを記録する小さい出力層を使います。両方の追加状態はモデル起動時点と窓の更新時点で破棄します。
- 3,456 バイトの窓が埋まると直前 864 バイトを再入力し、その部分の損失を重複して集計しません。--score は指定した 1 ファイル全体の BPB を測ります。研究用の「未出 BPB」には別途、訓練データとの一致位置の指定が必要です。
- 訓練由来の辞書、検証データ、外部サービスを必要としません。rotation.npy は再計算できる位置符号です。学習済みのテンソルは weights.safetensors のみです。
- 学習元は enwik8、日本語 Wikipedia 20231101、Python 3.13 標準ライブラリです。小型の研究用試作で、生成の正しさや特定環境での速度は保証しません。
"""
    (dest/'README.md').write_text(note)
    files=[p for p in sorted(dest.rglob('*')) if p.is_file()]
    def rel(p):return str(p.relative_to(dest))
    names=set(map(rel,files))
    assert len(names)==14 and all(not p.is_symlink() for p in files)
    for p in files:
        if p.suffix not in ('.npy','.safetensors'):
            assert '/Users/' not in p.read_text() and 'private_key' not in p.read_text().lower()
    hashes=dest/'SHA256SUMS'
    hashes.write_text(''.join(filehash(p)+'  '+rel(p)+'\n' for p in files))
    subprocess.run(['bash','build_predict.sh'],cwd=dest,check=True)
    x=json.loads(subprocess.check_output([sys.executable,'-B','sample.py','model','--prompt','def f(x):','--bytes','40','--temperature','0'],cwd=dest))
    assert x['n_bytes']==len(bytes.fromhex(x['hex']))
    for k,flag in enumerate([[],['--post'],['--adaptive']]):
        result=json.loads(subprocess.check_output([sys.executable,'-B','sample.py','model','--score','README.md',*flag],cwd=dest))
        y=Model(src).score((dest/'README.md').read_bytes(),k).mean()
        assert abs(result['bpb']-y)<1.e-5
        print('smoke',result)
    z=dest.with_suffix('.zip')
    assert not z.exists()
    files.append(hashes)
    with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_STORED) as pack:
        for f in files:pack.write(f,dest.name+'/'+rel(f))
    with zipfile.ZipFile(z) as pack:
        assert pack.testzip() is None
        assert set(pack.namelist())=={dest.name+'/'+rel(f) for f in files}
    print('pack',z,z.stat().st_size,filehash(z))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    build(a.run,a.out)
