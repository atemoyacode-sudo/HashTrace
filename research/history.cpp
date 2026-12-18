#include <Accelerate/Accelerate.h>
#include "history.hpp"
extern "C" {
int correct(int n,const unsigned char* raw,const float* scores,double* loss,float* probs,float* per){
    if(n<=0||n>hist::N)return -1;
    hist::State s;
    float row[hist::V];
    for(int j=0;j<n;j++){
        s.predict(scores+j*hist::V,row);
        if(probs)memcpy(probs+j*hist::V,row,sizeof(row));
        if(per)for(int k=0;k<hist::E;k++)per[j*hist::E+k]=s.f[k][raw[j]];
        loss[j]=-log2(double(row[raw[j]]));
        s.observe(raw[j]);
    }
    return 0;
}
}
