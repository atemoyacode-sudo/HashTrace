#include "adaptive.hpp"
extern "C" {
long adapt_bytes(){
    return long(sizeof(adapt::Context)-sizeof(hist::State)+3*hist::V*sizeof(hist::Row));
}
int adapt_predict(int n,const unsigned char*data,const float*logits,double*loss,float*all){
    if(n<=0||n>hist::N)return -1;
    adapt::Context a;
    hist::Row output;
    for(int i=0;i<n;i++){
        a.predict(logits+i*hist::V,output.data());
        if(all)memcpy(all+i*hist::V,output.data(),sizeof(output));
        double*ptr=loss+i*(adapt::K+1);
        int y=data[i];
        for(int k=0;k<adapt::K;k++)ptr[k]=-log2(double(a.pred[k][y]));
        ptr[adapt::K]=-log2(double(output[y]));
        a.observe(y);
    }
    return 0;
}
}
