// Random-weight microbenchmark. Use exactly the same FP32 matrix-vector kernel as Byte1.
#include "../global_use/routing_probe/speed/stream.cc"
#include <random>
#include <cstdio>
#include <iostream>
namespace sh {
using namespace stream;
struct Layer {
    int d,m;
    vector<float> qkv,o,f1,f2;
    KV cache;
    Layer(int d,int m,int cap):d(d),m(m),qkv(3*d*d),o(d*d),f1(d*m),f2(m*d),cache(d,cap){}
    void apply(float *x,P phase){
        float u[512],a[2048],v[512];
        norm(x,d,u);
        mv(3*d,d,qkv.data(),u,a);
        for (int i=0;i<2*d;i+=64) norm(a+i,64,a+i);
        for (int i=0;i<d;i++)a[i]*=.25f;
        rotate64(a,2*d,phase);
        cache.put(a+d,a+2*d);
        cache.read(a,v);
        mv(d,d,o.data(),v,x,1);
        norm(x,d,u);
        mv(m,d,f1.data(),u,a);
        for(int j=0;j<m;j++) a[j]=a[j]>0?a[j]*a[j]:0;
        mv(d,m,f2.data(),a,x,1);
    }
};
struct Run {
    int d, g, s, n1, t=0;
    vector<float> table, head, up, down, rope, buf, flow;
    vector<Layer> small,big;
    float logits[257];
    unsigned hash=0;
    Run(int d,int f,int n,int a,int l,int g,int h,int k,int s,int cap):
        d(d),g(g),s(s),n1(a),table(65536*d),head(257*d),up(g*s*d),down(g*s*d),rope(64*3457),buf(s*d),flow(s*d){
        for(int j=0;j<n;j++) small.emplace_back(d,f,j==a&&l>256?l:min(l,256));
        for(int j=0;j<k;j++) big.emplace_back(g,h,(j%3==1)?cap:min(256,cap));
        mt19937 gen(711);
        auto fill=[&](vector<float>&b){normal_distribution<float>dist(0,.025); for(float&x:b) x=dist(gen);};
        for(auto b:{&table,&head,&up,&down,&rope})fill(*b);
        for(auto group:{&small,&big})for(auto& b:*group)for(auto v:{&b.qkv,&b.o,&b.f1,&b.f2})fill(*v);
        step(0);
    }
    void step(int c){
        float x[512], u[512], z[512];
        hash=(hash*256u+c)&65535u;
        memcpy(x,table.data()+hash*d,d*4);
        P phase=rope.data()+64*t;
        for(int j=0;j<n1;j++)small[j].apply(x,phase);
        if(g){
            norm(x,d,buf.data()+d*((t+s-1)%s));
            if (t%s==0){
                mv(g,d*s,up.data(),buf.data(),z);
                for(auto& b:big)b.apply(z,phase);
                norm(z,g,u);
                mv(d*s,g,down.data(),u,flow.data());
            }
            for(int j=0;j<d;j++)x[j]+=flow[d*(t%s)+j];
        }
        for(int j=n1;j<int(small.size());j++)small[j].apply(x,phase);
        norm(x,d,u);
        mv(257,d,head.data(),u,logits);
        ++t;
    }
    int seq(const string& data,int start,int n){
        int a=0;
        for(int i=start;i<start+n;i++){
            a+=int(max_element(logits,logits+257)-logits);
            step((unsigned char)data[i]);
        }
        return a;
    }
};
}
int main(){
    using namespace sh;
    string raw; char buf[3456];
    cin.read(buf,sizeof buf);raw=string(buf,cin.gcount());
    if(raw.size()!=3456)return 2;
    int ps[]={256,2592};
    int configs[][10]={
      // d, FF, depth, pre, cap, global d, gFF, depth, stride, max
      {256,768,8,3,3456,0,0,0,1,0},
      {256,768,10,4,3456,0,0,0,1,0},
      {256,768,10,4,256,0,0,0,1,0},
      {320,960,7,3,3456,0,0,0,1,0},
      {192,576,4,1,3456,320,960,8,3,1152},
      {192,576,5,2,3456,384,1152,8,4,864},
      {192,576,5,2,3456,448,1344,8,4,864},
      {192,576,6,2,256,384,1152,10,4,864},
      {192,576,6,2,256,320,960,8,3,1152},
      {192,576,6,2,256,320,960,6,3,1152},
      {192,576,6,2,256,320,960,6,4,864},
      {192,576,6,2,256,256,768,8,3,1152},
      {192,576,4,1,256,256,768,8,2,1728},
      {192,576,4,1,256,256,768,10,2,1728},
      {192,576,5,2,256,256,768,10,3,1152},
      {128,384,4,1,256,384,1152,10,4,864},
      {128,384,5,1,256,320,960,10,3,1152},
      {128,384,4,1,256,320,960,9,4,864},
      {128,384,4,1,256,256,768,9,2,1728},
      {192,576,5,2,256,0,0,0,1,0}
    };
    for (auto &cfg:configs){
        auto [d,f,n,a,l,g,h,k,s,c]=cfg;
        printf("%d %d %d %d  %d %d %d ",d,n,a,l,g,k,s);
        int sum=0;
        for(int p:ps){
            Run r(d,f,n,a,l,g,h,k,s,c);
            r.seq(raw,0,p);
            double v[3];
            for(int j=-1;j<3;j++){
                Run z=r;
                auto t=Clock::now();
                sum+=z.seq(raw,p,270);
                double time=chrono::duration<double,micro>(Clock::now()-t).count()/270.;
                if(j>=0)v[j]=time;
            }
            sort(v,v+3);
            printf(" %.2f",v[1]);
        }
        printf(" %d\n",sum);fflush(stdout);
    }
}
