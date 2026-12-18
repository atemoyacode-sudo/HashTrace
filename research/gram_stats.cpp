// Inspect suffix aliasing on train-vs-dev. Produces counts, never training features.
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cassert>
#include <cstdint>
using namespace std;
using U=uint64_t;
struct Slot{U value; uint32_t count; bool present;};
constexpr int rows=32768;
static inline U mix(U v){
    v*=0x9E3779B97F4A7C15ULL;v^=v>>29;
    v*=0xD6E8FEB86659FD93ULL;v^=v>>32;
    return v;
}
int main(){
    string path;
    vector<string> tr,q;
    size_t n=0;
    while(getline(cin,path)){
        ifstream f(path.substr(1),ios::binary|ios::ate);assert(f);
        size_t nb=f.tellg();
        string s(nb,0);f.seekg(0);f.read(s.data(),nb);assert(f);
        if(path[0]=='Q'){q.push_back(std::move(s));n+=nb;}
        else{assert(path[0]=='T');tr.push_back(std::move(s));}
    }
    assert(n>0 && n<=2000000 && tr.size());
    for(int order: {2,3,4,5,6,8}){
        const U mask=~U(0)>>(64-order*8);
        size_t cap=1;
        while(cap<2*n && cap<(1ull<<25))cap*=2;
        if(order==2)cap=131072;
        vector<Slot> index(cap);
        vector<uint32_t> freq(rows);
        vector<uint32_t> exact(n),bucket(n);
        auto scan=[&](const vector<string>&ds,int mode){
            size_t p=0;
            for(auto& s:ds){
                U history=0;int j=0;
                for(unsigned char byte:s){
                    if(j>=order){
                        U v=history&mask,h=mix(v);
                        int b=h&(rows-1);
                        size_t pos=(h>>15)&(cap-1);
                        while(index[pos].present&&index[pos].value!=v)pos=(pos+1)&(cap-1);
                        Slot &item=index[pos];
                        if(mode==0){item.present=true;item.value=v;}
                        else if(mode==1){
                            if(item.present)item.count++;
                            freq[b]++;
                        }else{
                            assert(item.present && item.count<=freq[b]);
                            exact[p]=item.count;
                            bucket[p]=freq[b];
                        }
                    }
                    history=(history<<8)|byte;
                    p++;j++;
                }
            }
        };
        scan(q,0);scan(tr,1);scan(q,2);
        cout.write((const char*)exact.data(),n*4);
        cout.write((const char*)bucket.data(),n*4);
    }
}
