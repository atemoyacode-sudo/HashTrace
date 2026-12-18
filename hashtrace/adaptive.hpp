// Experimental temporary softmax correction. One prediction precedes each observation.
#pragma once
#include <Accelerate/Accelerate.h>
#include "history.hpp"
namespace adapt {
using namespace hist;
constexpr int K=6;
struct Context {
    hist::State base;
    Row raw{},u{},mean{},err{},delta{};
    std::vector<Row> kernel,previous,rival;
    std::array<std::array<double,K>,G> weight{};
    std::array<Row,K> pred{};
    int last=256,top=256;
    Context():kernel(V),previous(V),rival(V){
        for(auto& a:weight)a={.52,.10,.12,.09,.09,.08};
    }
    void predict(const float*scores,float*out){
        base.predict(scores,pred[0].data());
        raw=base.f[0];
        top=int(std::max_element(raw.begin(),raw.end())-raw.begin());
        float mag=.20f;
        for(int j=0;j<V;j++){
            u[j]=std::sqrt(raw[j])-mean[j];
            mag+=u[j]*u[j];
        }
        const float scale=1/std::sqrt(mag);
        for(auto& a:u)a*=scale;
        cblas_sgemv(CblasRowMajor,CblasNoTrans,V,V,1.f,kernel.data()->data(),V,u.data(),1,0.f,delta.data(),1);
        const Row& h=previous[last];
        const Row& t=rival[top];
        for(int j=0;j<V;j++){
            const float a=std::clamp(delta[j],-5.f,5.f);
            const float b=std::clamp(h[j]+t[j],-5.f,5.f);
            pred[1][j]=.48f*(a+b);
            pred[2][j]=a+b;
            pred[3][j]=1.85f*(a+b);
            pred[4][j]=a;
            pred[5][j]=a+b;
        }
        constexpr int count=V*(K-1);
        vvexpf(pred[1].data(),pred[1].data(),&count);
        for(int i=1;i<K;i++){
            for(int j=0;j<V;j++)pred[i][j]*=(i==5?raw[j]:pred[0][j]);
            normalize(pred[i].data());
        }
        for(int j=0;j<V;j++){
            float q=0;
            for(int i=0;i<K;i++)q+=float(weight[base.tag][i])*pred[i][j];
            out[j]=q;
        }
        normalize(out);
    }
    void observe(int y){
        if(y<0||y>=256||base.tag<0)throw std::logic_error("missing prediction");
        auto& q=weight[base.tag];
        double total=0.;
        for(int i=0;i<K;i++){q[i]*=pred[i][y];total+=q[i];}
        for(auto& v:q)v/=total;
        // Loss gradient wrt additive logits of candidate 2. Use only observed outcomes.
        auto& h=previous[last];auto& t=rival[top];
        const float step=1.f/std::min(128,base.n+1);
        for(int j=0;j<V;j++){
            mean[j]+=step*(std::sqrt(raw[j])-mean[j]);
            const float d=(j==y)-pred[2][j];
            err[j]=d;
            h[j]=.995f*h[j]+.41f*d;
            t[j]=.995f*t[j]+.28f*d;
        }
        cblas_sger(CblasRowMajor,V,V,.67f,err.data(),1,u.data(),1,kernel.data()->data(),V);
        if((base.n+1)%128==0)cblas_sscal(V*V,.94f,kernel.data()->data(),1);
        base.observe(y);last=y;
    }
};
}
