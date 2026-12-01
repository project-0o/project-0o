#pragma once

#include <string>

// Convert a GGUF model to PTQ1_0 (ternary, group 128) in the current directory and exit.
int server_run_bonsai_quant(const std::string & input, int n_threads);
