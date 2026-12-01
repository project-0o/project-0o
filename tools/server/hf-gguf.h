#pragma once

#include <string>

// Convert a Hugging Face safetensors repository to Q4_K_M (or Q8_0 with q8 = true) and exit.
int server_run_hf_gguf(const std::string & input, const std::string & hf_token, bool q8 = false);
