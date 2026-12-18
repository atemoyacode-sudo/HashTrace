// Streaming C API. Predict is read-only and does not require a supplied target.
#define BYTE_STANDALONE
#include "stream.cpp"
#include "adaptive.hpp"
#include <memory>
struct Reader {
    live::Live model;
    unique_ptr<hist::State> calibrator;
    unique_ptr<adapt::Context> online;
    float prob[257];
    Reader(const int *cfg,P weights,int size,int mode):model(cfg,{weights,size}){
        if(mode==1)calibrator=make_unique<hist::State>();
        else if(mode==2)online=make_unique<adapt::Context>();
        else if(mode!=0)throw std::invalid_argument("mode");
        predict();
    }
    void predict(){
        if(online)online->predict(model.logits,prob);
        else if(calibrator)calibrator->predict(model.logits,prob);
        else{
            memcpy(prob,model.logits,sizeof(prob));
            soft(prob,257);
        }
    }
    void push(uint8_t x){
        if(online)online->observe(x);
        else if(calibrator)calibrator->observe(x);
        model.step(x);
        predict();
    }
};
extern "C" {
Reader *reader_new(const int*c,P w,int n,int adaptive){
    try{return new Reader(c,w,n,adaptive);}catch(...){return nullptr;}
}
void reader_free(Reader*r){delete r;}
int reader_next(const Reader*r,float *out){
    if(!r||!out||r->model.t>=stream::limit)return -1;
    memcpy(out,r->prob,sizeof(r->prob));
    return r->model.t;
}
int reader_accept(Reader*r,const uint8_t*x,int n,double*bits){
    if(!r||!x||n<0||n>stream::limit-r->model.t)return -1;
    try{
        for(int j=0;j<n;j++){
            if(bits)bits[j]=-log2(double(r->prob[x[j]]));
            r->push(x[j]);
        }
    }catch(...){return -1;}
    return r->model.t;
}
}
