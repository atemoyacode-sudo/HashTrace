// A window-local posterior over normalized forecasts. All state updates use past bytes only.
#pragma once
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <array>
#include <stdexcept>
namespace hist {
constexpr int V=257, N=3456, E=8, G=10;
using Row=std::array<float,V>;
static inline void normalize(float *x) {
    float s=0.f;
    for(int j=0;j<V;j++)s+=x[j];
    float inv=1.f/s;
    for(int j=0;j<V;j++)x[j]*=inv;
}
struct State {
    // Only 64 previous matches are examined; both the outcomes and the forecasts are held.
    std::vector<Row> p;
    std::vector<int> head,link;
    std::array<unsigned char,N> seq{};
    Row cum{},obs{};
    std::array<Row,E> f{};
    std::array<std::array<double,E>,G> weights{};
    int n=0,tag=-1,bigram=0;
    State():p(N),head(65536,-1),link(N,-1){
        for(auto& a:weights)a={.45,.095,.06,.095,.08,.08,.08,.06};
    }
    void predict(const float *logits,float *out) {
        if(tag!=-1)throw std::logic_error("not observed");
        float m=*std::max_element(logits,logits+V);
        for(int j=0;j<V;j++){
            float v=logits[j]-m;
            f[0][j]=v; f[1][j]=v*1.075f; f[2][j]=v*.925f;
        }
        constexpr int batch=3*V;
        vvexpf(f[0].data(),f[0].data(),&batch);
        for(int k=0;k<3;k++)normalize(f[k].data());
        const float *base=f[0].data();
        int cnt=0,best=0,ties=0;
        Row past{},events{},copy{},last{};
        if(n>=2)for(int prev=head[bigram];prev>=0&&cnt<64;prev=link[prev]){
            int len=2;
            while(len<32&&len<prev&&seq[n-len-1]==seq[prev-len-1])++len;
            ++cnt;
            int j=seq[prev];
            if(cnt<=16){
                for(int k=0;k<V;k++)past[k]+=p[prev][k];
                events[j]+=1.f;
            }
            if(len>best){
                best=len;ties=0;
                copy.fill(0.f);last.fill(0.f);
                last[j]=1.f;
            }
            if(len==best){++ties;copy[j]+=1.f;}
        }
        float a=*std::max_element(base,base+V);
        int region=best<2?0:best<3?1:best<5?2:best<9?3:4;
        tag=2*region+(a>=.75f);
        float g[2*V];
        for(int j=0;j<V;j++){
            g[j]=(.65f+obs[j])/(.65f+cum[j]);
            g[j+V]=(.25f+events[j])/(.25f+past[j]);
        }
        constexpr int dim=2*V;
        vvlogf(g,g,&dim);
        for(int j=0;j<V;j++){
            f[3][j]=.55f*g[j]+.65f*g[j+V];
            f[4][j]=.25f*g[j]+1.5f*g[j+V];
        }
        vvexpf(f[3].data(),f[3].data(),&dim);
        for(int j=0;j<V;j++){
            f[3][j]*=base[j];
            f[4][j]*=base[j];
        }
        normalize(f[3].data());normalize(f[4].data());
        float rate=best<2?0.f:best<3?.08f:best<5?.20f:best<9?.50f:.86f;
        float factor=rate/std::max(1,ties);
        for(int j=0;j<V;j++){
            f[5][j]=base[j]*(1.f-rate)+factor*copy[j];
            f[6][j]=f[3][j]*(1.f-.44f*rate)+.44f*factor*copy[j];
            f[7][j]=base[j]*(1.f-rate)+rate*last[j];
        }
        // Each component is normalized. One set of Bayesian weights per prefix-defined bucket.
        for(int k=0;k<E;k++){
            float v=float(weights[tag][k]);
            for(int j=0;j<V;j++)out[j]=(k?out[j]:0.f)+v*f[k][j];
        }
        normalize(out);
    }
    void observe(int y){
        if(tag<0||y<0||y>=256||n>=N)throw std::logic_error("input");
        auto &w=weights[tag];
        double sum=0;
        for(int j=0;j<E;j++){w[j]*=f[j][y];sum+=w[j];}
        for(auto& v:w)v/=sum;
        tag=-1;
        p[n]=f[0];
        for(int k=0;k<V;k++)cum[k]+=p[n][k];
        obs[y]+=1.f;
        if(n>=2){link[n]=head[bigram]; head[bigram]=n;}
        seq[n++]=(unsigned char)y;
        bigram=((bigram<<8)|y)&65535;
    }
};
}
