#pragma once

#include <string>

// Write <name>-0o.gguf (careful) and <name>-0o-max.gguf (fastest 4-bit) in the current directory and exit.
int server_run_oo_quant(const std::string & input, int n_threads);
