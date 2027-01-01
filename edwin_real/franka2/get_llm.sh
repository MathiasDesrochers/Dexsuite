#!/bin/bash
# The free LLM that reads pictures, for "edwin llm": llama.cpp's own build for any card, and Qwen3-VL 4B. 3 GB into ~/edwin-coord/llm.
# Each file is checked against the checksum its maker gives. Nothing is installed: to take it away, delete the folder.
{
set -eu
D=${EDWIN_LLM:-$HOME/edwin-coord/llm}; mkdir -p "$D"; cd "$D"
get() {    # get <where> <file> <its fingerprint>
    echo "$3  $2" | sha256sum -c --status 2>/dev/null && { echo "$2: there already"; return; }
    curl -fsSL --retry 5 -C - -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c --status || { rm -f "$2.part"; echo "$2: not the right file, thrown away"; exit 1; }
    mv "$2.part" "$2"; echo "$2: here, its checksum is right"
}
H=https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main
get https://github.com/ggml-org/llama.cpp/releases/download/b13876/llama-b13876-bin-ubuntu-vulkan-x64.tar.gz vulkan.tgz dc914cb1566b54e748767dd5d36631d77501ce378f8571e32a5df3c48354d91d
get $H/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf 4b-eyes.gguf 30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d
get $H/Qwen3VL-4B-Instruct-Q4_K_M.gguf 4b.gguf 66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a
tar xzf vulkan.tgz
echo "Ready: ./edwin llm"
}
