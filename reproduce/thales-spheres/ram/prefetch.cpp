// Async read-ahead on the Mac's internal storage, one request in flight.
// Each forecast uses a training-only character transition model.
#include <aio.h>
#include <chrono>
#include <cerrno>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#define DEPLOY_LIBRARY
#include "deploy.cpp"

namespace page_test {
constexpr int N=1024, Trials=7, Page=16384, Block=4096, CharSize=1024;
constexpr int Bytes=V*CharSize, Slots=3;
using Clock=std::chrono::steady_clock;
void need(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(std::string(why)+" errno "+std::to_string(errno));
}
struct Row { int16_t v[Recent][H]; };
static_assert(sizeof(Row)==CharSize);
struct alignas(Block) Frame { Row row[4]; };
struct alignas(Page) Cold {
    Frame frames[Slots];
    Row hist[Recent];
    int ranks[V], prediction[V];
    int tag[Slots], age[Slots], preloaded[Slots];
    int fd, nhot, next, tick, pending;
    int hits, awaited, syncs, prefetched, useful, disk_bytes;
    bool enabled;
    aiocb cb;
    void finish() {
        need(pending>=0,"pending");
        const aiocb* items[]={&cb};
        while(aio_error(&cb)==EINPROGRESS) {
            need(aio_suspend(items,1,nullptr)==0 || errno==EINTR,"aio_suspend");
        }
        need(aio_error(&cb)==0 && aio_return(&cb)==(ssize_t)cb.aio_nbytes,"aio_return");
        pending=-1;
    }
    void reset(int descriptor,int count,bool on) {
        fd=descriptor; nhot=count; enabled=on;
        next=tick=hits=awaited=syncs=prefetched=useful=disk_bytes=0;
        pending=-1;
        for(int i=0;i<Slots;++i) tag[i]=-1,age[i]=preloaded[i]=0;
    }
    int find(int page) const {
        for(int i=0;i<Slots;++i) if(tag[i]==page) return i;
        return -1;
    }
    int replace(int page) {
        int j=-1;
        for(int i=0;i<Slots;++i)
            if(i!=pending && (j<0 || age[i]<age[j])) j=i;
        tag[j]=page;
        age[j]=++tick;
        preloaded[j]=0;
        return j;
    }
    int size(int page) const { return std::min(Bytes-page*Block,Block); }
    void forecast(int token) {
        int b=prediction[token];
        if(!enabled || b<0 || find(b)>=0) return;
        if(pending>=0) {
            if(aio_error(&cb)==EINPROGRESS) return;
            finish();
        }
        pending=replace(b);
        std::memset(&cb,0,sizeof(cb));
        cb.aio_fildes=fd;
        cb.aio_offset=b*Block;
        cb.aio_buf=&frames[pending];
        cb.aio_nbytes=size(b);
        cb.aio_sigevent.sigev_notify=SIGEV_NONE;
        need(aio_read(&cb)==0,"aio_read");
        disk_bytes+=size(b);
        ++prefetched;
        preloaded[pending]=1;
    }
    const Row& read(int r) {
        int b=r/4, j=find(b);
        if(j>=0) {
            if(pending==j) {
                if(aio_error(&cb)==EINPROGRESS) ++awaited;
                finish();
            }
            age[j]=++tick;
            useful+=preloaded[j];
            preloaded[j]=0;
        } else {
            j=replace(b);
            need(pread(fd,&frames[j],size(b),b*Block)==size(b),"demand read");
            ++syncs;
            disk_bytes+=size(b);
        }
        return frames[j].row[r%4];
    }
    void fetch(const uint8_t* history,const int16_t** p,const Row* hot) {
        for(int k=next ? Recent-1 : 0;k<Recent;++k) {
            int r=ranks[history[k]];
            if(r<nhot) ++hits;
            hist[next%Recent]=r<nhot ? hot[r] : read(r);
            ++next;
        }
        for(int k=0;k<Recent;++k) p[k]=hist[(next+k)%Recent].v[k];
        forecast(history[Recent-1]);
    }
};
Cold state;
alignas(Page) Row ranked[V],hot[32];
alignas(16) int32_t reference[N][V],observed[N][V];
alignas(16) Ready<Cached> model;
int resident(void* view) {
    char v[(Bytes+Page-1)/Page]={};
    need(mincore(view,Bytes,v)==0,"mincore");
    int n=0;
    for(char c:v) n+=c&1;
    return n;
}
void predict_from(const std::vector<uint8_t>& train,int nhot) {
    constexpr int groups=(V+3)/4;
    int seq[V][groups]={},count[V]={};
    for(size_t i=1;i<train.size();++i) {
        int t=train[i-1],r=state.ranks[train[i]];
        ++count[t];
        if(r>=nhot) ++seq[t][r/4];
    }
    for(int t=0;t<V;++t) {
        int b=std::max_element(seq[t],seq[t]+groups)-seq[t];
        // At least 3% absolute conditional probability to submit one read.
        state.prediction[t]=seq[t][b]*100>=3*count[t] ? b : -1;
    }
}
#include "step.inc"
} // namespace page_test

int main(int argc,char** argv) {
    using namespace page_test;
    need(argc==3 && getpagesize()==Page,"arguments or page size");
    std::ifstream a(argv[1],std::ios::binary), b(argv[2],std::ios::binary);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(a)),std::istreambuf_iterator<char>());
    std::vector<uint8_t> train((std::istreambuf_iterator<char>(b)),std::istreambuf_iterator<char>());
    need(install(&model,sizeof(model),data.data(),data.size(),Cached) && model.raw_table,"model");
    need(!train.empty() && *std::max_element(train.begin(),train.end())<V,"training");
    std::string alphabet(reinterpret_cast<char*>(model.alphabet),V);
    std::string input="To be, or not to be";
    uint8_t prompt[C];
    for(int j=0;j<C;++j) {
        auto n=alphabet.find(input[input.size()-C+j]);
        need(n!=std::string::npos,"prompt");
        prompt[j]=n;
    }
    int count[V]={}, order[V];
    for(uint8_t t:train) ++count[t];
    std::iota(order,order+V,0);
    std::stable_sort(order,order+V,[&](int left,int right){return count[left]>count[right];});
    for(int r=0;r<V;r++) {
        state.ranks[order[r]]=r;
        for(int k=0;k<Recent;k++)
            std::memcpy(ranked[r].v[k],model.table+H*(V*k+order[r]),H*2);
    }
    std::array<uint8_t,N> expected,output_text;
    std::mt19937 rng(1701);
    std::printf("trial,hot,prefetch,ns_per_character,blocking_reads,aio_reads,used_predictions,still_pending,read_bytes,start_pages,end_pages,verified_scores\n");
    for(int rep=0;rep<Trials;rep++) {
        sample_trace(model.m,select_step(&model.m,Cached),prompt,N,expected.data(),501+rep,reference);
        std::array<int,6> choices={0,1,2,3,4,5};
        std::shuffle(choices.begin(),choices.end(),rng);
        for(int mode:choices) {
            char path[]="fixture-XXXXXX";
            int d=mkstemp(path);
            need(d>=0 && fcntl(d,F_NOCACHE,1)==0 && write(d,ranked,Bytes)==Bytes &&
                 fsync(d)==0 && close(d)==0,"write");
            int file=open(path,O_RDONLY);
            need(file>=0 && fcntl(file,F_NOCACHE,1)==0 && fcntl(file,F_RDAHEAD,0)==0,"flags");
            void* view=mmap(nullptr,Bytes,PROT_READ,MAP_PRIVATE,file,0);
            need(view!=MAP_FAILED && unlink(path)==0,"map");
            int before=resident(view);
            int nhot=(mode/2)*16;
            predict_from(train,nhot);
            if(nhot) need(pread(file,hot,nhot*CharSize,0)==nhot*CharSize,"load hot");
            state.reset(file,nhot,mode%2);
            Model stepping=model.m;
            stepping.contributions=nullptr;
            auto start=Clock::now();
            sample_trace(stepping,paged<true,true>,prompt,N,output_text.data(),501+rep,observed);
            if(state.pending>=0) state.finish();
            auto t=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            need(expected==output_text && !std::memcmp(reference,observed,sizeof(observed)),"exact generation");
            int after=resident(view);
            std::printf("%d,%d,%d,%.4f,%d,%d,%d,%d,%d,%d,%d,%d\n",rep,nhot,mode%2,
                        double(t)/N,state.syncs,state.prefetched,state.useful,state.awaited,
                        state.disk_bytes,before,after,N*V);
            need(munmap(view,Bytes)==0 && close(file)==0,"cleanup");
        }
    }
}
