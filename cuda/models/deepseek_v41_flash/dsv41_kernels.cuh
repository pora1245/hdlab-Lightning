#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
int dsv41_paged_logits_batched(const void* q, const uint8_t* keys, const float* weights,
                                  const int* visible, const int* pages, float* logits,
                                  int rows, int width, int page_size, int table_cols, int num_pages, cudaStream_t stream);
int dsv41_unpack4(const void*, const uint8_t*, void*, int, int, cudaStream_t);
int sm80_mxfp4_moe_gemm(
    const void* a,
    const void* b_q_weight,
    const void* b_scales,
    void* c,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    const float* topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int max_m_blocks,
    int moe_block_size,
    int top_k,
    int mul_topk_weights,
    cudaStream_t stream);
int sm80_mxfp4_moe_w13_swiglu(
    const void* a,
    const void* b_q_weight,
    const void* b_scales,
    void* out_inter2,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    const float* topk_weights,
    int size_m,
    int size_n,
    int size_k,
    int max_m_blocks,
    int moe_block_size,
    int top_k,
    int mul_topk_weights,
    float swiglu_limit,
    cudaStream_t stream);
size_t sm80_mxfp4_moe_small_m_ep3_workspace_bytes(int m);
size_t sm80_mxfp4_moe_small_m_dspark_ep3_workspace_bytes(int m);
int sm80_mxfp4_moe_small_m_ep3(const void* x, const void* w13, const void* s13, const void* w2,
                                      const void* s2, const int32_t* topk_ids, const int32_t* expert_map,
                                      const float* topk_weights, const void* shared_out, void* out,
                                      void* workspace, size_t workspace_bytes, int m, cudaStream_t stream);
int sm80_mxfp4_moe_small_m_dspark_ep3(const void* x, const void* w13, const void* s13, const void* w2,
                                             const void* s2, const int32_t* topk_ids, const int32_t* expert_map,
                                             const float* topk_weights, const void* shared_out, void* out,
                                             void* workspace, size_t workspace_bytes, int m, cudaStream_t stream);
size_t sm80_mxfp4_moe_mid_m_workspace_bytes(int max_m, int topk, int num_local_experts,
                                            int hidden, int inter);
int sm80_mxfp4_moe_mid_m(
    const void* x, const void* w13, const void* s13, const void* w2, const void* s2,
    const int* ids, const int* map, const float* weights, void* out, void* workspace,
    size_t workspace_bytes, int m, int topk, int experts, int map_size, int hidden,
    int inter, float limit, cudaStream_t stream);
size_t sm80_mxfp8_decode_workspace_bytes(int max_m, int max_padded_n);
int sm80_mxfp8_decode_gemm_replicated(const void* a, const void* w, const void* scales,
    const void* bias, void* c, void* workspace, int m, int n, int k, int padded_n,
    int padded_k, cudaStream_t stream);
int sm80_mxfp8_decode_gemm_replicated_nslice(const void* a, const void* w, const void* scales,
    const void* bias, void* c, void* workspace, int m, int n, int k, int padded_n,
    int padded_k, int offset, int full_n, cudaStream_t stream);
// For m > 192, scratch holds n*k BF16 elements. For decode use
// sm80_mxfp8_decode_workspace_bytes or pass nullptr for workspace-free execution.
int dsv41_linear_sharded(const __nv_bfloat16* x, const void* w, const void* scales,
                            __nv_bfloat16* y, int m, int n, int k, int offset, int full_n,
                            void* scratch, size_t bytes, int local_sm, cudaStream_t stream);
int dsv41_linear(const __nv_bfloat16* x, const void* w, const void* scales,
                            __nv_bfloat16* y, int m, int n, int k, int offset, int full_n,
                            void* scratch, size_t bytes, cudaStream_t stream);
int64_t sm80_sparse_mla_decode_workspace_bytes(
    int num_queries,
    int has_extra,
    int num_splits);
int dsv41_mla64_decode_fast(const uint16_t* q, const uint8_t* main_cache, const int* main_ids,
                            const int* main_indptr, const uint8_t* extra_cache, const int* extra_ids,
                            const int* extra_indptr, const float* sink, uint16_t* out, int m,
                            int main_rows, int extra_rows, bool has_extra, const int* positions,
                            const float* cos_sin, void* workspace, int64_t bytes, cudaStream_t stream);
int dsv41_mla64(const uint16_t* q, const void* kv, const int* indices,
                            const int* offsets, const float* sink, uint16_t* out,
                            int m, int rows, float scale, bool decode, void* workspace,
                            int64_t bytes, cudaStream_t stream);
int64_t sm80_woa_workspace_bytes(int M, int G, int R, int D, int splitk);
int sm80_woa_mxfp8_splitk_ws(const void* x, const void* w_u8, const void* scale, void* out,
                                        void* workspace, int64_t workspace_bytes, int M, int G, int R, int D,
                                        int splitk, cudaStream_t stream);
int hdlab_mhc_init(int dev);
int hdlab_mhc_mix_gemm_tc(
    const void* res_flat,     // [M, K_flat] row-major bf16
    const void* fn_fp32,      // [24, K_flat] row-major fp32
    void* fn_bf16_scratch,    // [24, K_flat] row-major bf16 (shared 1 MiB scratch)
    void* mixes_fp32_out,     // [M, 24] row-major fp32
    int M,
    int K_flat,
    void* stream_ptr);
size_t hdlab_mhc_fused_small_m_workspace_bytes(int M, int H);
int hdlab_mhc_fused_small_m(
    const void* x_ptr,
    const void* res_ptr,
    const void* post_ptr,
    const void* comb_ptr,
    const void* pre_ptr,
    const void* fn_ptr,
    const void* hc_scale,
    const void* hc_base,
    const void* norm_w_ptr,
    void* res_out_ptr,
    void* layer_in_ptr,
    void* post_out,
    void* comb_out,
    void* pre_out,
    void* inv_rms_out,
    void* workspace,
    size_t workspace_bytes,
    int M,
    int H,
    int do_post,
    float rms_eps,
    float norm_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    int flags,
    void* stream_ptr);
int hdlab_mhc_small_m_split_norm(
    const void* x, const void* res, const void* post, const void* comb,
    const void* pre_mix, const void* fn, const void* norm_w,
    void* res_out, void* layer_in, void* workspace, size_t workspace_bytes,
    int M, int H, float norm_eps, void* stream_ptr);
int sm80_fused_gate_topk_align(
    const void* x_bf16,
    const void* w_gate_bf16,
    const void* e_score_bias_fp32,
    const void* expert_map_i32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* sorted_token_ids_i32,
    void* expert_ids_i32,
    void* num_tokens_post_padded_i32,
    void* workspace_ptr,
    int M, int K, int num_experts, int num_local_experts, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    void* stream_ptr);
int hdlab_mqa_logits_tc_h32_d128(
    const void* q_bf16,
    const void* k_bf16,
    const void* k_scale,
    const void* weights,
    const void* cu_ks,
    const void* cu_ke,
    void* logits,
    int M,
    int N,
    int logits_stride_m,
    void* stream_ptr);
}
extern "C" {
int sm80_router_align_init(int);
int sm80_tp_local_argmax_pack(const void*,void*,int,int,int64_t,int,int,void*);
int sm80_tp_ag_reduce_argmax(const void*,void*,int,int,void*);
int residual_collapse_f32(const float* values, __nv_bfloat16* h, const float* post,
                          const float* comb, const float* pre, const __nv_bfloat16* norm,
                          __nv_bfloat16* x, float* inv, int m, cudaStream_t stream);
int hdlab_mhc_post_collapse_rmsnorm(
    const void* x_ptr,
    const void* res_ptr,
    const void* post_ptr,
    const void* comb_ptr,
    const void* pre_ptr,
    const void* norm_w_ptr,
    void* res_out_ptr,
    void* layer_in_ptr,
    void* inv_rms_ptr,
    int M,
    int H,
    int do_post,
    int has_pre_mix,
    int has_norm,
    float rms_eps,
    float norm_eps,
    void* stream_ptr);
int hdlab_mhc_mix_decode_one(const void* x, const void* fn, int k, void* ws, unsigned* ticket,
        const float* inv, const float* scale, const float* base, float* pre, float* post, float* comb,
        unsigned splits, float pre_eps, float eps, float alpha, int iters, void* stream);
int hdlab_mhc_mix_gemm_sinkhorn_fused(
    const void* res_flat, bool packed_fn,
    const void* fn_ptr,
    void* partial_ws,
    const void* inv_rms_ptr,
    const void* hc_scale,
    const void* hc_base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int M,
    int K_flat,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    void* stream_ptr);
}
