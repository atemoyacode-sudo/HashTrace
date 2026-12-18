// The subset of the shared FP32 inference primitives used by this model.
// This header removes the dependency on the full Byte1/RM benchmark for end users.
#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>
using namespace std;
using P=const float*;
struct Params {
    P p;
    int n;
    P take(int length) {
        if(length<0 || length>n)throw invalid_argument("weight count");
        P begin=p;
        p+=length;
        n-=length;
        return begin;
    }
};
static inline void mv(int rows,int cols,P matrix,P x,float*y,float beta=0.f){
    cblas_sgemv(CblasRowMajor,CblasNoTrans,rows,cols,1,matrix,cols,x,1,beta,y,1);
}
static inline void norm(P x,int n,float*y){
    float ss=0;
    for(int j=0;j<n;j++)ss+=x[j]*x[j];
    const float gain=1.f/sqrtf(ss/n+1e-6f);
    for(int j=0;j<n;j++)y[j]=x[j]*gain;
}
static inline void soft(float*s,int n){
    float hi=*max_element(s,s+n);
    for(int j=0;j<n;j++)s[j]-=hi;
    vvexpf(s,s,&n);
    float total=0;
    for(int j=0;j<n;j++)total+=s[j];
    const float inv=1.f/total;
    for(int j=0;j<n;j++)s[j]*=inv;
}
namespace stream {
constexpr int limit=3456;
struct KV {
    int width,cap,n=0;
    vector<float> keys,values;
    KV(int d,int m):width(d),cap(m),keys(d*m),values(d*m){}
    void put(P k,P v){
        const int index=n++%cap;
        for(int j=0;j<width;j+=64){
            int pos=j*cap+index*64;
            memcpy(keys.data()+pos,k+j,64*sizeof(float));
            memcpy(values.data()+pos,v+j,64*sizeof(float));
        }
    }
    void read(P q,float*out)const{
        float buf[limit+1];
        const int length=min(cap,n);
        for(int j=0;j<width;j+=64){
            mv(length,64,keys.data()+j*cap,q+j,buf);
            soft(buf,length);
            cblas_sgemv(CblasRowMajor,CblasTrans,length,64,1,values.data()+j*cap,64,buf,1,0,out+j,1);
        }
    }
};
}
