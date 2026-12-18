// Scan training documents and hold only keys from evaluation. Compare bytes on every hit.
#include <cassert>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <fstream>
#include <string>
#include <iostream>
using namespace std;
using U=uint64_t;
using B=unsigned char;
struct Key { const B* p=nullptr; bool seen=false; };
struct Index {
    vector<Key> table;
    size_t m;
    U pow=1;
    int len;
    const U mult=0x9e3779b97f4a7c15ULL;
    Index(int k,size_t n):len(k){
        size_t size=1;
        while(size<2*n)size*=2;
        table.resize(size);m=size-1;
        for(int i=0;i<len;i++)pow*=mult;
    }
    Key* get(U h,const B*p,bool add){
        h^=h>>30;h*=0xbf58476d1ce4e5b9ULL;h^=h>>27;h*=0x94d049bb133111ebULL;h^=h>>31;
        size_t j=h&m;
        while(table[j].p && memcmp(table[j].p,p,len))j=(j+1)&m;
        if(!table[j].p && !add)return nullptr;
        if(add)table[j].p=p;
        return &table[j];
    }
    void scan(const string& data,int mode,B* out=nullptr){
        const B* p=(const B*)data.data();int n=data.size();
        U h=0;
        for(int j=0;j<n;j++){
            h=h*mult+(p[j]+1);
            if(j>=len)h-=pow*(p[j-len]+1);
            if(j<len-1)continue;
            Key* k=get(h,p+j+1-len,mode==0);
            if(mode==1 && k)k->seen=true;
            if(mode==2){
                assert(k);
                if(k->seen){
                    if(len==64)memset(out+j+1-len,1,len);
                    else out[j]=1;
                }
            }
        }
    }
};
int main(int argc, char **argv){
    bool short_keys = argc == 2 && string(argv[1]) == "--short";
    assert(argc == 1 || short_keys);
    string path;
    vector<string> query,src;
    size_t n=0;
    while(getline(cin,path)){
        ifstream in(path.substr(1),ios::binary|ios::ate);assert(in);
        size_t nb=in.tellg();in.seekg(0);
        string s(nb,0);in.read(s.data(),nb);assert(in);
        if(path[0]=='T')src.push_back(std::move(s));
        else {assert(path[0]=='Q');query.push_back(std::move(s));n+=nb;}
    }
    assert(n>0&&n<=3000000&&src.size());
    vector<B> y(n);
    for(int k: short_keys ? vector<int>{8,9} : vector<int>{64,17}){
        Index ix(k,n);
        for(auto& d:query)ix.scan(d,0);
        for(auto& d:src)ix.scan(d,1);
        fill(y.begin(),y.end(),0);
        size_t t=0;
        for(auto& d:query){ix.scan(d,2,y.data()+t);t+=d.size();}
        cout.write((const char*)y.data(),t);
    }
}
