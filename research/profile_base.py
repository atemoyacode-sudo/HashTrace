"""Context sensitivity and per-position loss from archived baseline results (no new model)."""
from corpus import *
def summary():
    tr,dev,docs=data_splits()
    seen=np.load(MASK)
    M=~seen['seen']
    S=M&seen['no17']
    raw=np.concatenate([get_numpy(d) for d in docs])
    kind=np.repeat([d['category'] for d in docs],np.diff(seen['base']))
    y=[];z=[];t=[]
    for seed in [7,17,27]:
        b,pos=byte1(seed)
        y.append(b)
        z.append(np.load(ROOT/f'byte_memory/tm300/s{seed}/TM/val_bits.npy').astype(float))
        t.append([np.load(ROOT/f'byte_memory/gap_30m/Byte1_s{seed}_ctx{k}.npz')['loss'].astype(float) for k in [27,108,432]])
    y=np.mean(y,0);z=np.mean(z,0);t=np.mean(t,0)
    n=len(y)
    space=(raw<=32)
    wrd=((raw>=65)&(raw<=90))|((raw>=97)&(raw<=122))|(raw==95)
    first=wrd&~np.roll(wrd,1)
    first[seen['base'][:-1]]=wrd[seen['base'][:-1]]
    continuation=(raw>=128)&(raw<192)
    groups={'英字の先頭':first,'英字の途中':wrd&~first,'空白・制御文字':space,'非 ASCII の先頭':raw>=192,
            'UTF-8 継続バイト':continuation,'ASCII その他':~space&~wrd&(raw<128)}
    assert np.all(sum(g.astype(int) for g in groups.values())==1)
    rows=['# 既存モデルの損失と文脈への依存','',
       'seed 7・17・27 の保存済み損失の平均。64 バイト一致を除く。Byte1 の k は直前 k〜2k バイトに切り詰めた実験。文書頭ではさらに短い。位置区分は事後集計専用。英字は A〜Z、a〜z と下線。','',
       '|部分|数|Byte1|TM300|差への寄与|Byte1 27|108|432|','|---|---:|---:|---:|---:|---:|---:|---:|']
    def add(k,i):
        val=[len(y[i]),y[i].mean(),z[i].mean(),(z[i]-y[i]).sum()/(z[M]-y[M]).sum(),*[a[i].mean() for a in t]]
        rows.append(f'|{k}|{val[0]}|{val[1]:.5f}|{val[2]:.5f}|{val[3]:.1%}|'+ '|'.join(f'{a:.5f}' for a in val[4:])+'|')
    add('64 B 未出',M)
    add('かつ 17 B 未出',S)
    for c in CATS:add(c,(kind==c)&M)
    for k,i in groups.items():add(k,i&M)
    rows+=['','区間別の内訳は同じ母集団の別々の分け方。列の差への寄与は TM300 と Byte1 の 64 バイト未出全体の損失差を分母に計算。先頭で前文書を参照しないよう、英字の開始位置は文書ごとにリセットする。']
    print('\n'.join(rows))
    (HERE/'context.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':summary()
