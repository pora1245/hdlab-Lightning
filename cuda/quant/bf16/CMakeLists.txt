add_library(hdlab_quant_bf16 INTERFACE)
add_library(hdlab::quant_bf16 ALIAS hdlab_quant_bf16)
target_link_libraries(hdlab_quant_bf16 INTERFACE hdlab::headers)
