// De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
// Local absolute paths and case identifiers were replaced with portable relative
// defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

#include <zlib.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <map>
#include <stdexcept>
#include <climits>
using namespace std;
struct Stats { unsigned long long n=0,bases=0,q20=0,q30=0,ns=0,gc=0; int lo=INT_MAX,hi=0,qlo=127,qhi=0; map<int,unsigned long long> lens; };
bool line(gzFile g,string& s) {char b[8192]; if(!gzgets(g,b,sizeof(b))) {int e; const char* m=gzerror(g,&e); if(e!=Z_OK&&e!=Z_STREAM_END)throw runtime_error(m);return false;} s=b; if(s.empty()||s.back()!='\n')throw runtime_error("overlong line or missing final newline"); s.pop_back();if(!s.empty()&&s.back()=='\r')s.pop_back();return true;}
bool record(gzFile g, Stats& t,string& id,int& role,string& lane){string h,s,p,q;if(!line(g,h))return false;if(!line(g,s)||!line(g,p)||!line(g,q))throw runtime_error("incomplete record");if(h.empty()||h[0]!='@'||p.empty()||p[0]!='+'||s.size()!=q.size()||s.empty())throw runtime_error("invalid FASTQ record");size_t sp=h.find(' ');id=h.substr(1,sp==string::npos?sp:sp-1);role=0;if(sp!=string::npos&&sp+1<h.size())role=h[sp+1]-'0';if(id.size()>2&&id[id.size()-2]=='/'){if(!role)role=id.back()-'0';id.resize(id.size()-2);}size_t a=0,b=0;for(int j=0;j<4;j++){b=id.find(':',a);if(j==3){lane=id.substr(a,b-a);break;}if(b==string::npos)break;a=b+1;}
 ++t.n;t.bases+=s.size();t.lo=min(t.lo,(int)s.size());t.hi=max(t.hi,(int)s.size());t.lens[s.size()]++;
 for(size_t i=0;i<s.size();i++){char c=s[i];if(string("ACGTUNRYKMSWBDHVacgtunrykmswbdhv.").find(c)==string::npos)throw runtime_error("invalid sequence base");if(c=='N'||c=='n')t.ns++;if(c=='G'||c=='C'||c=='g'||c=='c')t.gc++;int v=(unsigned char)q[i];if(v<33||v>126)throw runtime_error("invalid quality character");t.qlo=min(t.qlo,v);t.qhi=max(t.qhi,v);t.q20+=(v>=53);t.q30+=(v>=63);}
 return true;}
int main(int argc,char**argv){if(argc!=4)return 2; gzFile a=gzopen(argv[1],"rb"),b=gzopen(argv[2],"rb");if(!a||!b)return 3;gzbuffer(a,1048576);gzbuffer(b,1048576);Stats x,y;unsigned long long badid=0,badrole=0,unknown=0;map<string,unsigned long long> lanes;try{while(true){string i,j,l,m;int r=0,s=0;bool u=record(a,x,i,r,l),v=record(b,y,j,s,m);if(u!=v)throw runtime_error("different R1/R2 record counts");if(!u)break;badid+=(i!=j);badrole+=(r!=1||s!=2);unknown+=(r==0||s==0);lanes[l]++;if(x.n%1000000==0)cerr<<"pairs_checked="<<x.n<<endl;}int ca=gzclose(a),cb=gzclose(b);if(ca!=Z_OK||cb!=Z_OK)throw runtime_error("gzip close error");ofstream o(argv[3]);o<<"mate\treads\tbases\tlength_min\tlength_max\tQ20_bases_phred33\tQ30_bases_phred33\tN_bases\tGC_bases\tquality_ascii_min\tquality_ascii_max\n";int k=0;for(auto t:{x,y})o<<++k<<'\t'<<t.n<<'\t'<<t.bases<<'\t'<<t.lo<<'\t'<<t.hi<<'\t'<<t.q20<<'\t'<<t.q30<<'\t'<<t.ns<<'\t'<<t.gc<<'\t'<<t.qlo<<'\t'<<t.qhi<<'\n';ofstream p(string(argv[3])+".pairing.tsv");p<<"metric\tvalue\npaired_fragments\t"<<x.n<<"\nid_mismatches\t"<<badid<<"\nrole_mismatches\t"<<badrole<<"\nunknown_roles\t"<<unknown<<"\ngzip_full_stream_crc\tPASS\n";for(auto kv:lanes)p<<"observed_lane_"<<kv.first<<'\t'<<kv.second<<'\n';return badid||badrole?4:0;}catch(exception&e){cerr<<"FAIL after "<<x.n<<" pairs: "<<e.what()<<endl;return 5;}}
