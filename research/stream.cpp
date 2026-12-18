// Online decoder, sharing the baseline's matrix, KV and softmax kernels.
#ifdef BYTE_STANDALONE
#include "inference.hpp"
#else
#include "../global_use/routing_probe/speed/stream.cc"
#endif
namespace live {
using namespace stream;
struct Layout {
    int d,f,n,pre,s,g,gf,ng,window,longmask,gwindow,glongmask,orders,rows,sub,rot,order_bits;
    float cap;
    explicit Layout(const int*x):d(x[0]),f(x[1]),n(x[2]),pre(x[3]),s(x[4]),g(x[5]),gf(x[6]),ng(x[7]),
        window(x[8]),longmask(x[9]),gwindow(x[10]),glongmask(x[11]),orders(x[12]),rows(x[13]),sub(x[14]),
        rot(x[15]),order_bits(x[16]),cap(x[17]/1000.f){
        if(d<64||d>512||d%64||g<0||g>512||g%64||f<=0||f>2048||gf>2048||s*d>4096||
           (g&&(!ng||gf<=0))||s<1||rot<0||rot>64||rot%2||n<=pre||pre<0||n>30||ng>30||
           window<1||gwindow<1||window>limit||gwindow>limit||orders*sub>2048||
           __builtin_popcount(order_bits)!=orders||order_bits>=256||cap<=0)throw invalid_argument("shape");
    }
};
struct Layer {
    int d, f, cap, off;
    P qkv,o,up,dn,mix,scale;
    KV cache;
    Layer(Params &w,int d,int f,int cap,int shift,int maxlen):
        d(d),f(f),cap(cap),off(shift),
        qkv(w.take(3*d*d)),o(w.take(d*d)),up(w.take(d*f)),dn(w.take(d*f)),
        mix(w.take(2)),scale(w.take(d/64)),cache(d,cap?cap:maxlen){}
    void step(float *x,P x0,int pos,P phase,int rot) {
        float u[512],q[2048],v[512];
        for(int j=0;j<d;j++)x[j]=mix[0]*x[j]+mix[1]*x0[j];
        norm(x,d,u);
        mv(3*d,d,qkv,u,q);
        for(int j=0;j<d*2;j+=64){
            norm(q+j,64,q+j);
            for(int k=0;k<rot;k+=2){
                float a=q[j+k],b=q[j+k+1],c=phase[k],s=phase[k+1];
                q[j+k]=a*c-b*s;
                q[j+k+1]=a*s+b*c;
            }
            if(j<d){float m=scale[j/64]*.125f;for(int k=0;k<64;k++)q[j+k]*=m;}
        }
        if(cap && pos%cap==off)cache.n=0;
        cache.put(q+d,q+2*d);cache.read(q,v);
        mv(d,d,o,v,x,1.f);
        norm(x,d,u);
        mv(f,d,up,u,q);
        for(int i=0;i<f;i++)q[i]=q[i]>0?q[i]*q[i]:0;
        mv(d,f,dn,q,x,1.f);
    }
};
struct Live {
    Layout c;
    P byte,head,table=nullptr,map=nullptr,compress=nullptr,expand=nullptr,rope;
    vector<Layer> micro,macro;
    vector<float> saved,flow;
    int t=0,blocks=0;
    uint64_t history=0;
    float logits[257];
    Live(const int*cfg,Params w):c(cfg),byte(w.take(c.d*257)),head(w.take(257*c.d)),saved(c.s*c.d),flow(c.s*c.d){
        if(c.orders){
            table=w.take(c.rows*c.sub*c.orders);
            map=w.take(c.d*c.sub*c.orders);
        }
        for(int j=0;j<c.n;j++){
            int cap=(c.longmask>>j)&1?0:c.window;
            micro.emplace_back(w,c.d,c.f,cap,j%2*cap/2,limit+1);
        }
        if(c.g){
            compress=w.take(c.d*c.s*c.g);expand=w.take(c.d*c.s*c.g);
            for(int j=0;j<c.ng;j++){
                int cap=(c.glongmask>>j)&1?0:c.gwindow;
                macro.emplace_back(w,c.g,c.gf,cap,j%2*cap/2,limit/c.s+1);
            }
        }
        rope=w.take((limit+1)*c.rot);
        if(w.n)throw invalid_argument("unconsumed weights");
        step(256);
    }
    void step(int b){
        if(b!=256){t++;history=(history<<8)|b;}
        const int d=c.d;
        int phase=t%c.s;
        float x[512],x0[512],u[2048];
        if(c.orders){
            int i=0;
            for(int n=1;n<=8;n++)if(c.order_bits&(1<<(n-1))){
                uint64_t v=(history&(~0ull>>(64-8*n)))*0x9E3779B97F4A7C15ull;
                v^=v>>29;v*=0xD6E8FEB86659FD93ull;v^=v>>32;
                P ptr=table+(i*c.rows+int(v&(c.rows-1)))*c.sub;
                memcpy(u+c.sub*i,ptr,c.sub*sizeof(float));i++;
            }
            mv(d,c.orders*c.sub,map,u,x);
            for(int j=0;j<d;j++)x[j]+=byte[d*b+j];
        }else memcpy(x,byte+d*b,d*sizeof(float));
        norm(x,d,x0);
        memcpy(x,x0,d*sizeof(float));
        P p=rope+c.rot*t;
        for(int j=0;j<c.pre;j++)micro[j].step(x,x0,t,p,c.rot);
        if(c.g){
            int idx=(phase+c.s-1)%c.s;
            norm(x,d,saved.data()+idx*d);
            if(!phase){
                int h=c.g;
                float y[512],y0[512];
                mv(h,d*c.s,compress,saved.data(),y0);
                memcpy(y,y0,h*sizeof(float));
                for(auto &layer:macro)layer.step(y,y0,blocks,rope+c.rot*blocks,c.rot);
                norm(y,h,u);
                mv(d*c.s,h,expand,u,flow.data());
                blocks++;
            }
            for(int j=0;j<d;j++)x[j]+=flow[phase*d+j];
        }
        for(int j=c.pre;j<c.n;j++)micro[j].step(x,x0,t,p,c.rot);
        norm(x,d,u);
        mv(257,d,head,u,logits);
        float a[257];
        for(int j=0;j<257;j++)a[j]=logits[j]/c.cap;
        const int n=257;
        vvtanhf(logits,a,&n);
        for(float &v:logits)v*=c.cap;
    }
};
}
extern "C" {
using live::Live;
Live *live_new(const int*cfg,P w,int n){try{return new Live(cfg,{w,n});}catch(...){return nullptr;}}
void live_free(Live *s){delete s;}
Live *live_clone(const Live *s){try{return new Live(*s);}catch(...){return nullptr;}}
int live_run(Live *s,const uint8_t *x,int n,float *out){
    if(!s||!x||n<1||s->t+n>stream::limit)return -1;
    int a=0;
    for(int i=0;i<n;i++){
        if(out)memcpy(out+i*257,s->logits,sizeof(s->logits));
        a+=int(max_element(s->logits,s->logits+257)-s->logits);
        s->step(x[i]);
    }
    return a;
}
int live_counts(const Live*s,int*v){
    if(!s||!v)return -1;
    v[0]=s->t;v[1]=s->blocks;
    return 0;
}
}
