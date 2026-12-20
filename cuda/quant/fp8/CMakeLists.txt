add_library(hdlab_quant_fp8 INTERFACE)
add_library(hdlab::quant_fp8 ALIAS hdlab_quant_fp8)
target_link_libraries(hdlab_quant_fp8 INTERFACE hdlab::quant_bf16)
