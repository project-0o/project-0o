#pragma once

#include <cstddef>

struct oo_hf_gguf_embedded_file {
    const char * path;
    const char * contents;
};

extern const oo_hf_gguf_embedded_file oo_hf_gguf_embedded_files[];
extern const size_t oo_hf_gguf_embedded_files_count;
