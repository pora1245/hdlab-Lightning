add_library(hdlab_quant_common INTERFACE)
add_library(hdlab::quant_common ALIAS hdlab_quant_common)
target_link_libraries(hdlab_quant_common INTERFACE hdlab::quant_fp8)
