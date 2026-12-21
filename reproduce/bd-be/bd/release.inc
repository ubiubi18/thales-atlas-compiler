    // Optional bounded page cache for layer-major files on low-memory Linux.
    // Only hint away complete pages from this process's own completed layers.
    void release(const Layer& b) const {
#if defined(__linux__) && defined(COLD_LAYERS) && COLD_LAYERS > 0
        static_assert(COLD_LAYERS < L);
        int i=int(&b-blocks);
        if(i<L-COLD_LAYERS)return;
        static const auto page=static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
        const auto* stop=i+1<L?blocks[i+1].norm:norm;
        uint64_t lo=(reinterpret_cast<const uint8_t*>(b.norm)-file.data+page-1)/page*page;
        uint64_t hi=(reinterpret_cast<const uint8_t*>(stop)-file.data)/page*page;
        require(lo<hi && hi<=file.size,"cold layer offsets");
        require(madvise(const_cast<uint8_t*>(file.data)+lo,hi-lo,MADV_DONTNEED)==0,
                "release layer mapping");
        require(posix_fadvise(file.fd,lo,hi-lo,POSIX_FADV_DONTNEED)==0,"release file pages");
#else
        (void)b;
#endif
    }
