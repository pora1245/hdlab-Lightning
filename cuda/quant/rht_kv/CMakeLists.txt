add_library(hdlab_quant_rht_kv INTERFACE)
add_library(hdlab::quant_rht_kv ALIAS hdlab_quant_rht_kv)
target_link_libraries(hdlab_quant_rht_kv INTERFACE hdlab::quant_bf16)
