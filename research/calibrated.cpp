#include "stream.cpp"
#include "history.hpp"
#ifdef WINDOW_ADAPT
#include "adaptive.hpp"
using Forecast=adapt::Context;
#else
using Forecast=hist::State;
#endif
// Shared adapter for both the reference and the candidate. The next-byte distribution
// is produced before observe(x). No external data or retained state across windows.
struct Pair {
    std::vector<live::Live> trial;
    std::vector<stream::Decoder> base;
    Forecast posterior;
    float pred[hist::V];
    Pair(const live::Live*p):trial{*p}{posterior.predict(trial[0].logits,pred);}
    Pair(const stream::Decoder*p):base{*p}{posterior.predict(base[0].logits,pred);}
    int used() const {
#ifdef WINDOW_ADAPT
        return posterior.base.n;
#else
        return posterior.n;
#endif
    }
    void step(int y){
        posterior.observe(y);
        if(!trial.empty()){
            trial[0].step(y);posterior.predict(trial[0].logits,pred);
        } else {
            auto &m=base[0];
            ++m.t;
            m.score(y);posterior.predict(m.logits,pred);
        }
    }
};
extern "C" {
Pair *mix_base(stream::Decoder*p){try{return new Pair(p);}catch(...){return nullptr;}}
Pair *mix_trial(live::Live*p){try{return new Pair(p);}catch(...){return nullptr;}}
Pair *mix_clone(Pair *p){try{return new Pair(*p);}catch(...){return nullptr;}}
void mix_free(Pair *p){delete p;}
int mix_run(Pair *p,const uint8_t*raw,int n,float *out){
    if(!p||!raw||n<1||p->used()+n>stream::limit)return -1;
    int s=0;
    for(int i=0;i<n;i++){
        if(out)memcpy(out+i*257,p->pred,sizeof(p->pred));
        s+=int(std::max_element(p->pred,p->pred+257)-p->pred);
        p->step(raw[i]);
    }
    return s;
}
long mix_size(){
    long n=sizeof(Forecast)+sizeof(float)*(hist::N+1)*hist::V+sizeof(int)*(65536+hist::N);
#ifdef WINDOW_ADAPT
    n+=3*hist::V*sizeof(hist::Row);
#endif
    return n;
}
}
