/*
 * sanity_tflite_micro.c — Zero-Dependency Portable C11 INT8 TFLite v3 FlatBuffer Executor
 *
 * Directly parses standard TensorFlow Lite v3 ("TFL3") FlatBuffers, enforces Sanity's
 * 16-operator TFLite Micro whitelist, allocates activations inside a bounded arena,
 * and executes per-channel / per-tensor INT8 kernels matching LiteRT / TFLite Micro.
 */

#include "sanity_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Minimal Little-Endian FlatBuffers Reader Helpers
 * ============================================================================ */
static uint16_t fb_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static int32_t fb_i32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static uint32_t fb_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static int64_t fb_i64(const uint8_t *p) {
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static uint64_t fb_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static float fb_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Return absolute byte offset of field at vtable_slot_offset inside table at table_pos, or 0 if absent. */
static uint32_t fb_field_pos(const uint8_t *buf, uint32_t table_pos, uint16_t voff) {
    int32_t vtable_rel = fb_i32(buf + table_pos);
    uint32_t vtable_pos = (uint32_t)((int64_t)table_pos - (int64_t)vtable_rel);
    uint16_t vtable_len = fb_u16(buf + vtable_pos);
    if (voff >= vtable_len) return 0;
    uint16_t field_rel = fb_u16(buf + vtable_pos + voff);
    return field_rel ? (table_pos + field_rel) : 0;
}

static uint32_t fb_indirect(const uint8_t *buf, uint32_t pos) {
    return pos + fb_u32(buf + pos);
}

static uint32_t fb_vec_len(const uint8_t *buf, uint32_t field_pos) {
    if (!field_pos) return 0;
    uint32_t vec_pos = fb_indirect(buf, field_pos);
    return fb_u32(buf + vec_pos);
}

static const uint8_t *fb_vec_data(const uint8_t *buf, uint32_t field_pos) {
    if (!field_pos) return NULL;
    uint32_t vec_pos = fb_indirect(buf, field_pos);
    return buf + vec_pos + 4;
}

static uint32_t fb_vec_table_elem(const uint8_t *buf, uint32_t field_pos, uint32_t idx) {
    uint32_t vec_pos = fb_indirect(buf, field_pos);
    uint32_t elem_off_pos = vec_pos + 4 + idx * 4;
    return fb_indirect(buf, elem_off_pos);
}

/* ============================================================================
 * TFLite v3 Builtin Enums (strict 16-op whitelist)
 * ============================================================================ */
typedef enum {
    TFL_OP_ADD               = 0,
    TFL_OP_AVERAGE_POOL_2D   = 1,
    TFL_OP_CONV_2D           = 3,
    TFL_OP_DEPTHWISE_CONV_2D = 4,
    TFL_OP_DEQUANTIZE        = 6,
    TFL_OP_FULLY_CONNECTED   = 9,
    TFL_OP_LOGISTIC          = 14,
    TFL_OP_MAX_POOL_2D       = 17,
    TFL_OP_MUL               = 18,
    TFL_OP_RELU              = 19,
    TFL_OP_RELU6             = 21,
    TFL_OP_RESHAPE           = 22,
    TFL_OP_SOFTMAX           = 25,
    TFL_OP_PAD               = 34,
    TFL_OP_MEAN              = 40,
    TFL_OP_QUANTIZE          = 114
} tfl_builtin_op_t;

typedef enum {
    TFL_TYPE_FLOAT32 = 0,
    TFL_TYPE_INT32   = 2,
    TFL_TYPE_UINT8   = 3,
    TFL_TYPE_INT8    = 9
} tfl_tensor_type_t;

typedef enum {
    TFL_ACT_NONE        = 0,
    TFL_ACT_RELU        = 1,
    TFL_ACT_RELU_N1_TO_1 = 2,
    TFL_ACT_RELU6       = 3
} tfl_activation_t;

typedef enum {
    TFL_PAD_SAME  = 0,
    TFL_PAD_VALID = 1
} tfl_padding_t;

static bool is_whitelisted_op(int32_t code) {
    switch (code) {
        case TFL_OP_ADD:
        case TFL_OP_AVERAGE_POOL_2D:
        case TFL_OP_CONV_2D:
        case TFL_OP_DEPTHWISE_CONV_2D:
        case TFL_OP_DEQUANTIZE:
        case TFL_OP_FULLY_CONNECTED:
        case TFL_OP_LOGISTIC:
        case TFL_OP_MAX_POOL_2D:
        case TFL_OP_MUL:
        case TFL_OP_RELU:
        case TFL_OP_RELU6:
        case TFL_OP_RESHAPE:
        case TFL_OP_SOFTMAX:
        case TFL_OP_PAD:
        case TFL_OP_MEAN:
        case TFL_OP_QUANTIZE:
            return true;
        default:
            return false;
    }
}

/* ============================================================================
 * Runtime Tensor & Operator Structures
 * ============================================================================ */
typedef struct {
    int32_t type;
    int32_t rank;
    int32_t dims[4];
    size_t num_elems;
    size_t byte_size;
    bool is_const;
    const uint8_t *const_data;
    uint8_t *arena_ptr;

    uint32_t num_scales;
    float *scales;
    int32_t *zero_points;
    int32_t quant_dim;
} tflm_tensor_t;

typedef struct {
    int32_t builtin_code;
    int32_t num_inputs;
    int32_t inputs[4];
    int32_t output;

    /* Options */
    int32_t padding;
    int32_t stride_w;
    int32_t stride_h;
    int32_t dilation_w;
    int32_t dilation_h;
    int32_t depth_multiplier;
    int32_t filter_w;
    int32_t filter_h;
    int32_t activation;
    bool keep_dims;
    float softmax_beta;
} tflm_op_t;

struct sanity_tflm_model {
    uint8_t *owned_flatbuffer;
    size_t flatbuffer_len;

    uint32_t num_tensors;
    tflm_tensor_t tensors[SANITY_TFLM_MAX_TENSORS];

    uint32_t num_ops;
    tflm_op_t ops[SANITY_TFLM_MAX_OPS];

    int32_t input_tensor_idx;
    int32_t output_tensor_idx;

    uint8_t *arena;
    size_t arena_used;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg);
    }
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* Nearest-even / round-half-away-from-zero matching TFLite reference float-scale requantize */
static inline int32_t round_to_nearest_i32(float x) {
    return (int32_t)lrintf(x);
}

static void compute_act_bounds_int8(
    int32_t act,
    float out_scale,
    int32_t out_zp,
    int32_t *act_min,
    int32_t *act_max
) {
    int32_t lo = -128;
    int32_t hi = 127;
    if (act == TFL_ACT_RELU) {
        int32_t z = clamp_i32(out_zp, -128, 127);
        if (z > lo) lo = z;
    } else if (act == TFL_ACT_RELU6) {
        int32_t z = clamp_i32(out_zp, -128, 127);
        int32_t six = clamp_i32(round_to_nearest_i32(6.0f / out_scale) + out_zp, -128, 127);
        if (z > lo) lo = z;
        if (six < hi) hi = six;
    } else if (act == TFL_ACT_RELU_N1_TO_1) {
        int32_t m1 = clamp_i32(round_to_nearest_i32(-1.0f / out_scale) + out_zp, -128, 127);
        int32_t p1 = clamp_i32(round_to_nearest_i32(1.0f / out_scale) + out_zp, -128, 127);
        if (m1 > lo) lo = m1;
        if (p1 < hi) hi = p1;
    }
    *act_min = lo;
    *act_max = hi;
}

static inline const uint8_t *tensor_bytes_ro(const tflm_tensor_t *t) {
    return t->is_const ? t->const_data : t->arena_ptr;
}

/* ============================================================================
 * FlatBuffer Loader & Liveness Arena Allocator
 * ============================================================================ */
static sanity_tflm_model_t *load_model_internal(
    uint8_t *owned_copy,
    const uint8_t *buf,
    size_t len,
    size_t max_arena_bytes,
    char *err_buf,
    size_t err_buf_len
) {
    if (!buf || len < 16) {
        free(owned_copy);
        set_err(err_buf, err_buf_len, "Invalid or truncated .tflite buffer");
        return NULL;
    }
    if (memcmp(buf + 4, "TFL3", 4) != 0) {
        free(owned_copy);
        set_err(err_buf, err_buf_len, "FlatBuffer identifier is not TFL3");
        return NULL;
    }

    sanity_tflm_model_t *m = (sanity_tflm_model_t *)calloc(1, sizeof(sanity_tflm_model_t));
    if (!m) {
        free(owned_copy);
        set_err(err_buf, err_buf_len, "Out of memory allocating model struct");
        return NULL;
    }
    m->owned_flatbuffer = owned_copy;
    m->flatbuffer_len = len;

    uint32_t model_pos = fb_u32(buf);

    /* 1. Parse OperatorCodes (Model voff=6) */
    uint32_t opcodes_f = fb_field_pos(buf, model_pos, 6);
    uint32_t num_opcodes = fb_vec_len(buf, opcodes_f);
    if (num_opcodes == 0 || num_opcodes > 64) {
        set_err(err_buf, err_buf_len, "Invalid OperatorCodes count");
        sanity_tflm_free(m);
        return NULL;
    }

    int32_t opcode_builtins[64];
    for (uint32_t i = 0; i < num_opcodes; ++i) {
        uint32_t oc_pos = fb_vec_table_elem(buf, opcodes_f, i);
        uint32_t custom_f = fb_field_pos(buf, oc_pos, 6);
        if (custom_f && fb_vec_len(buf, custom_f) > 0) {
            set_err(err_buf, err_buf_len, "Rejected Flex/Custom operator in .tflite");
            sanity_tflm_free(m);
            return NULL;
        }
        uint32_t b_f = fb_field_pos(buf, oc_pos, 10);
        int32_t code = b_f ? fb_i32(buf + b_f) : 0;
        if (code == 0) {
            uint32_t dep_f = fb_field_pos(buf, oc_pos, 4);
            code = dep_f ? (int32_t)((int8_t)buf[dep_f]) : 0;
        }
        if (!is_whitelisted_op(code)) {
            char msg[128];
            snprintf(msg, sizeof(msg), "Disallowed TFLite builtin opcode %d (not in TFLM whitelist)", code);
            set_err(err_buf, err_buf_len, msg);
            sanity_tflm_free(m);
            return NULL;
        }
        opcode_builtins[i] = code;
    }

    /* 2. Parse Subgraphs[0] (Model voff=8) and Buffers (Model voff=12) */
    uint32_t subgraphs_f = fb_field_pos(buf, model_pos, 8);
    if (fb_vec_len(buf, subgraphs_f) != 1) {
        set_err(err_buf, err_buf_len, "Expected exactly 1 SubGraph");
        sanity_tflm_free(m);
        return NULL;
    }
    uint32_t sg_pos = fb_vec_table_elem(buf, subgraphs_f, 0);
    uint32_t buffers_f = fb_field_pos(buf, model_pos, 12);
    uint32_t num_buffers = fb_vec_len(buf, buffers_f);

    /* 3. Parse Tensors (SubGraph voff=4) */
    uint32_t tensors_f = fb_field_pos(buf, sg_pos, 4);
    m->num_tensors = fb_vec_len(buf, tensors_f);
    if (m->num_tensors == 0 || m->num_tensors > SANITY_TFLM_MAX_TENSORS) {
        set_err(err_buf, err_buf_len, "Tensor count exceeds SANITY_TFLM_MAX_TENSORS");
        sanity_tflm_free(m);
        return NULL;
    }

    for (uint32_t i = 0; i < m->num_tensors; ++i) {
        uint32_t t_pos = fb_vec_table_elem(buf, tensors_f, i);
        tflm_tensor_t *t = &m->tensors[i];

        uint32_t shape_f = fb_field_pos(buf, t_pos, 4);
        uint32_t rank = fb_vec_len(buf, shape_f);
        const uint8_t *shape_ptr = fb_vec_data(buf, shape_f);
        if (rank > 4) {
            set_err(err_buf, err_buf_len, "Tensor rank > 4 unsupported in TFLM core");
            sanity_tflm_free(m);
            return NULL;
        }
        t->rank = (int32_t)rank;
        size_t elems = 1;
        for (int d = 0; d < 4; ++d) t->dims[d] = 1;
        for (uint32_t d = 0; d < rank; ++d) {
            int32_t dim = fb_i32(shape_ptr + d * 4);
            t->dims[d] = dim;
            elems *= (size_t)(dim > 0 ? dim : 1);
        }
        t->num_elems = elems;

        uint32_t type_f = fb_field_pos(buf, t_pos, 6);
        t->type = type_f ? (int32_t)((int8_t)buf[type_f]) : TFL_TYPE_FLOAT32;
        size_t elem_sz = (t->type == TFL_TYPE_INT8 || t->type == TFL_TYPE_UINT8) ? 1 : 4;
        t->byte_size = elems * elem_sz;

        uint32_t buf_idx_f = fb_field_pos(buf, t_pos, 8);
        uint32_t buf_idx = buf_idx_f ? fb_u32(buf + buf_idx_f) : 0;
        if (buf_idx > 0 && buf_idx < num_buffers) {
            uint32_t b_pos = fb_vec_table_elem(buf, buffers_f, buf_idx);
            uint32_t data_f = fb_field_pos(buf, b_pos, 4);
            uint32_t data_len = fb_vec_len(buf, data_f);
            if (data_len > 0) {
                t->is_const = true;
                t->const_data = fb_vec_data(buf, data_f);
            } else {
                uint32_t off_f = fb_field_pos(buf, b_pos, 6);
                uint32_t sz_f = fb_field_pos(buf, b_pos, 8);
                uint64_t ext_off = off_f ? fb_u64(buf + off_f) : 0;
                uint64_t ext_sz = sz_f ? fb_u64(buf + sz_f) : 0;
                if (ext_sz > 0 && ext_off > 1 && (ext_off + ext_sz) <= len) {
                    t->is_const = true;
                    t->const_data = buf + ext_off;
                }
            }
        }

        /* Enforce INT8-only variable activation tensors */
        if (!t->is_const && t->type != TFL_TYPE_INT8) {
            set_err(err_buf, err_buf_len, "Non-INT8 activation tensor rejected by live INT8 contract");
            sanity_tflm_free(m);
            return NULL;
        }

        /* QuantizationParameters (Tensor voff=12) */
        uint32_t q_f = fb_field_pos(buf, t_pos, 12);
        if (q_f) {
            uint32_t q_pos = fb_indirect(buf, q_f);
            uint32_t scale_f = fb_field_pos(buf, q_pos, 8);
            uint32_t zp_f = fb_field_pos(buf, q_pos, 10);
            uint32_t qdim_f = fb_field_pos(buf, q_pos, 16);
            uint32_t n_sc = fb_vec_len(buf, scale_f);
            uint32_t n_zp = fb_vec_len(buf, zp_f);
            t->quant_dim = qdim_f ? fb_i32(buf + qdim_f) : 0;
            if (n_sc > 0) {
                t->num_scales = n_sc;
                t->scales = (float *)calloc(n_sc, sizeof(float));
                t->zero_points = (int32_t *)calloc(n_sc, sizeof(int32_t));
                const uint8_t *sc_ptr = fb_vec_data(buf, scale_f);
                const uint8_t *zp_ptr = fb_vec_data(buf, zp_f);
                for (uint32_t k = 0; k < n_sc; ++k) {
                    t->scales[k] = fb_f32(sc_ptr + k * 4);
                    t->zero_points[k] = (k < n_zp && zp_ptr) ? (int32_t)fb_i64(zp_ptr + k * 8) : 0;
                }
            }
        }
    }

    /* 4. Inputs (voff=6) & Outputs (voff=8) */
    uint32_t in_f = fb_field_pos(buf, sg_pos, 6);
    uint32_t out_f = fb_field_pos(buf, sg_pos, 8);
    if (fb_vec_len(buf, in_f) != 1 || fb_vec_len(buf, out_f) != 1) {
        set_err(err_buf, err_buf_len, "Expected single input and single output tensor");
        sanity_tflm_free(m);
        return NULL;
    }
    m->input_tensor_idx = fb_i32(fb_vec_data(buf, in_f));
    m->output_tensor_idx = fb_i32(fb_vec_data(buf, out_f));

    tflm_tensor_t *in_t = &m->tensors[m->input_tensor_idx];
    if (in_t->rank != 4 || in_t->dims[0] != 1 || in_t->dims[1] != 96 ||
        in_t->dims[2] != 64 || in_t->dims[3] != 1) {
        set_err(err_buf, err_buf_len, "Model input tensor shape is not [1, 96, 64, 1]");
        sanity_tflm_free(m);
        return NULL;
    }

    /* 5. Parse Operators (SubGraph voff=10) */
    uint32_t ops_f = fb_field_pos(buf, sg_pos, 10);
    m->num_ops = fb_vec_len(buf, ops_f);
    if (m->num_ops == 0 || m->num_ops > SANITY_TFLM_MAX_OPS) {
        set_err(err_buf, err_buf_len, "Operator count exceeds SANITY_TFLM_MAX_OPS");
        sanity_tflm_free(m);
        return NULL;
    }

    int32_t first_use[SANITY_TFLM_MAX_TENSORS];
    int32_t last_use[SANITY_TFLM_MAX_TENSORS];
    for (uint32_t i = 0; i < m->num_tensors; ++i) {
        first_use[i] = -1;
        last_use[i] = -1;
    }
    first_use[m->input_tensor_idx] = 0;
    last_use[m->input_tensor_idx] = 0;

    for (uint32_t i = 0; i < m->num_ops; ++i) {
        uint32_t op_pos = fb_vec_table_elem(buf, ops_f, i);
        tflm_op_t *op = &m->ops[i];

        uint32_t opc_f = fb_field_pos(buf, op_pos, 4);
        uint32_t opc_idx = opc_f ? fb_u32(buf + opc_f) : 0;
        op->builtin_code = opcode_builtins[opc_idx];

        uint32_t op_in_f = fb_field_pos(buf, op_pos, 6);
        uint32_t n_in = fb_vec_len(buf, op_in_f);
        const uint8_t *in_ptr = fb_vec_data(buf, op_in_f);
        op->num_inputs = (int32_t)(n_in < 4 ? n_in : 4);
        for (int k = 0; k < 4; ++k) op->inputs[k] = -1;
        for (int k = 0; k < op->num_inputs; ++k) {
            int32_t tid = fb_i32(in_ptr + k * 4);
            op->inputs[k] = tid;
            if (tid >= 0 && (uint32_t)tid < m->num_tensors) {
                if (first_use[tid] < 0) first_use[tid] = (int32_t)i;
                last_use[tid] = (int32_t)i;
            }
        }

        uint32_t op_out_f = fb_field_pos(buf, op_pos, 8);
        if (fb_vec_len(buf, op_out_f) < 1) {
            set_err(err_buf, err_buf_len, "Operator missing output tensor");
            sanity_tflm_free(m);
            return NULL;
        }
        op->output = fb_i32(fb_vec_data(buf, op_out_f));
        if (op->output >= 0 && (uint32_t)op->output < m->num_tensors) {
            if (first_use[op->output] < 0) first_use[op->output] = (int32_t)i;
            last_use[op->output] = (int32_t)i;
        }

        /* Default options */
        op->stride_w = 1;
        op->stride_h = 1;
        op->dilation_w = 1;
        op->dilation_h = 1;
        op->depth_multiplier = 1;
        op->softmax_beta = 1.0f;

        uint32_t opt_f = fb_field_pos(buf, op_pos, 12);
        if (opt_f) {
            uint32_t opt_pos = fb_indirect(buf, opt_f);
            if (op->builtin_code == TFL_OP_CONV_2D) {
                uint32_t p_f = fb_field_pos(buf, opt_pos, 4);
                uint32_t sw_f = fb_field_pos(buf, opt_pos, 6);
                uint32_t sh_f = fb_field_pos(buf, opt_pos, 8);
                uint32_t act_f = fb_field_pos(buf, opt_pos, 10);
                uint32_t dw_f = fb_field_pos(buf, opt_pos, 12);
                uint32_t dh_f = fb_field_pos(buf, opt_pos, 14);
                op->padding = p_f ? (int32_t)((int8_t)buf[p_f]) : 0;
                op->stride_w = sw_f ? fb_i32(buf + sw_f) : 1;
                op->stride_h = sh_f ? fb_i32(buf + sh_f) : 1;
                op->activation = act_f ? (int32_t)((int8_t)buf[act_f]) : 0;
                op->dilation_w = dw_f ? fb_i32(buf + dw_f) : 1;
                op->dilation_h = dh_f ? fb_i32(buf + dh_f) : 1;
            } else if (op->builtin_code == TFL_OP_DEPTHWISE_CONV_2D) {
                uint32_t p_f = fb_field_pos(buf, opt_pos, 4);
                uint32_t sw_f = fb_field_pos(buf, opt_pos, 6);
                uint32_t sh_f = fb_field_pos(buf, opt_pos, 8);
                uint32_t dm_f = fb_field_pos(buf, opt_pos, 10);
                uint32_t act_f = fb_field_pos(buf, opt_pos, 12);
                uint32_t dw_f = fb_field_pos(buf, opt_pos, 14);
                uint32_t dh_f = fb_field_pos(buf, opt_pos, 16);
                op->padding = p_f ? (int32_t)((int8_t)buf[p_f]) : 0;
                op->stride_w = sw_f ? fb_i32(buf + sw_f) : 1;
                op->stride_h = sh_f ? fb_i32(buf + sh_f) : 1;
                op->depth_multiplier = dm_f ? fb_i32(buf + dm_f) : 1;
                op->activation = act_f ? (int32_t)((int8_t)buf[act_f]) : 0;
                op->dilation_w = dw_f ? fb_i32(buf + dw_f) : 1;
                op->dilation_h = dh_f ? fb_i32(buf + dh_f) : 1;
            } else if (op->builtin_code == TFL_OP_AVERAGE_POOL_2D ||
                       op->builtin_code == TFL_OP_MAX_POOL_2D) {
                uint32_t p_f = fb_field_pos(buf, opt_pos, 4);
                uint32_t sw_f = fb_field_pos(buf, opt_pos, 6);
                uint32_t sh_f = fb_field_pos(buf, opt_pos, 8);
                uint32_t fw_f = fb_field_pos(buf, opt_pos, 10);
                uint32_t fh_f = fb_field_pos(buf, opt_pos, 12);
                uint32_t act_f = fb_field_pos(buf, opt_pos, 14);
                op->padding = p_f ? (int32_t)((int8_t)buf[p_f]) : 0;
                op->stride_w = sw_f ? fb_i32(buf + sw_f) : 1;
                op->stride_h = sh_f ? fb_i32(buf + sh_f) : 1;
                op->filter_w = fw_f ? fb_i32(buf + fw_f) : 1;
                op->filter_h = fh_f ? fb_i32(buf + fh_f) : 1;
                op->activation = act_f ? (int32_t)((int8_t)buf[act_f]) : 0;
            } else if (op->builtin_code == TFL_OP_FULLY_CONNECTED ||
                       op->builtin_code == TFL_OP_ADD ||
                       op->builtin_code == TFL_OP_MUL) {
                uint32_t act_f = fb_field_pos(buf, opt_pos, 4);
                op->activation = act_f ? (int32_t)((int8_t)buf[act_f]) : 0;
            } else if (op->builtin_code == TFL_OP_MEAN) {
                uint32_t kd_f = fb_field_pos(buf, opt_pos, 4);
                op->keep_dims = kd_f ? (buf[kd_f] != 0) : false;
            } else if (op->builtin_code == TFL_OP_SOFTMAX) {
                uint32_t beta_f = fb_field_pos(buf, opt_pos, 4);
                op->softmax_beta = beta_f ? fb_f32(buf + beta_f) : 1.0f;
            }
        }
    }
    last_use[m->output_tensor_idx] = (int32_t)m->num_ops;

    /* 6. Greedy Liveness Tensor Arena Planner (16-byte aligned, matches TFLM) */
    size_t offsets[SANITY_TFLM_MAX_TENSORS];
    bool placed[SANITY_TFLM_MAX_TENSORS];
    uint32_t order[SANITY_TFLM_MAX_TENSORS];
    uint32_t n_var = 0;

    for (uint32_t i = 0; i < m->num_tensors; ++i) {
        placed[i] = false;
        offsets[i] = 0;
        if (!m->tensors[i].is_const && first_use[i] >= 0) {
            order[n_var++] = i;
        }
    }
    /* Sort variable tensors descending by byte_size */
    for (uint32_t a = 0; a < n_var; ++a) {
        for (uint32_t b = a + 1; b < n_var; ++b) {
            if (m->tensors[order[b]].byte_size > m->tensors[order[a]].byte_size) {
                uint32_t tmp = order[a];
                order[a] = order[b];
                order[b] = tmp;
            }
        }
    }

    size_t peak_arena = 0;
    for (uint32_t k = 0; k < n_var; ++k) {
        uint32_t tid = order[k];
        size_t sz = (m->tensors[tid].byte_size + 15u) & ~15u;
        if (sz < 16u) sz = 16u;

        size_t candidate = 0;
        bool moved = true;
        while (moved) {
            moved = false;
            for (uint32_t j = 0; j < m->num_tensors; ++j) {
                if (!placed[j]) continue;
                if (last_use[j] < first_use[tid] || first_use[j] > last_use[tid]) continue;
                size_t j_start = offsets[j];
                size_t j_sz = (m->tensors[j].byte_size + 15u) & ~15u;
                if (j_sz < 16u) j_sz = 16u;
                size_t j_end = j_start + j_sz;
                if (!(candidate + sz <= j_start || candidate >= j_end)) {
                    candidate = j_end;
                    moved = true;
                }
            }
        }
        offsets[tid] = candidate;
        placed[tid] = true;
        if (candidate + sz > peak_arena) peak_arena = candidate + sz;
    }

    if (max_arena_bytes > 0 && peak_arena > max_arena_bytes) {
        char msg[128];
        snprintf(msg, sizeof(msg), "Arena required (%zu B) exceeds max_arena_bytes (%zu B)",
                 peak_arena, max_arena_bytes);
        set_err(err_buf, err_buf_len, msg);
        sanity_tflm_free(m);
        return NULL;
    }

    m->arena_used = peak_arena;
    m->arena = (uint8_t *)calloc(peak_arena > 0 ? peak_arena : 16, 1);
    if (!m->arena) {
        set_err(err_buf, err_buf_len, "Out of memory allocating TFLM tensor arena");
        sanity_tflm_free(m);
        return NULL;
    }
    for (uint32_t i = 0; i < m->num_tensors; ++i) {
        if (placed[i]) {
            m->tensors[i].arena_ptr = m->arena + offsets[i];
        }
    }

    return m;
}

sanity_tflm_model_t *sanity_tflm_load_buffer(
    const uint8_t *flatbuffer_data,
    size_t flatbuffer_len,
    size_t max_arena_bytes,
    char *err_buf,
    size_t err_buf_len
) {
    if (!flatbuffer_data || flatbuffer_len == 0) {
        set_err(err_buf, err_buf_len, "Empty buffer");
        return NULL;
    }
    uint8_t *copy = (uint8_t *)malloc(flatbuffer_len);
    if (!copy) {
        set_err(err_buf, err_buf_len, "malloc failed");
        return NULL;
    }
    memcpy(copy, flatbuffer_data, flatbuffer_len);
    return load_model_internal(copy, copy, flatbuffer_len, max_arena_bytes, err_buf, err_buf_len);
}

sanity_tflm_model_t *sanity_tflm_load_file(
    const char *tflite_path,
    size_t max_arena_bytes,
    char *err_buf,
    size_t err_buf_len
) {
    if (!tflite_path) {
        set_err(err_buf, err_buf_len, "NULL path");
        return NULL;
    }
    FILE *fp = fopen(tflite_path, "rb");
    if (!fp) {
        set_err(err_buf, err_buf_len, "Failed to open .tflite file");
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 16) {
        fclose(fp);
        set_err(err_buf, err_buf_len, "Invalid .tflite file size");
        return NULL;
    }
    uint8_t *copy = (uint8_t *)malloc((size_t)sz);
    if (!copy) {
        fclose(fp);
        set_err(err_buf, err_buf_len, "malloc failed");
        return NULL;
    }
    size_t rd = fread(copy, 1, (size_t)sz, fp);
    fclose(fp);
    if (rd != (size_t)sz) {
        free(copy);
        set_err(err_buf, err_buf_len, "Short read on .tflite file");
        return NULL;
    }
    return load_model_internal(copy, copy, (size_t)sz, max_arena_bytes, err_buf, err_buf_len);
}

void sanity_tflm_free(sanity_tflm_model_t *model) {
    if (!model) return;
    for (uint32_t i = 0; i < model->num_tensors; ++i) {
        free(model->tensors[i].scales);
        free(model->tensors[i].zero_points);
    }
    free(model->arena);
    free(model->owned_flatbuffer);
    free(model);
}

size_t sanity_tflm_arena_used_bytes(const sanity_tflm_model_t *model) {
    return model ? model->arena_used : 0;
}

size_t sanity_tflm_num_operators(const sanity_tflm_model_t *model) {
    return model ? model->num_ops : 0;
}

/* ============================================================================
 * INT8 Operator Kernels (Strictly Whitelisted TFLite Micro Builtins)
 * ============================================================================ */
static void compute_padding_hw(
    int32_t padding_type,
    int32_t in_h, int32_t in_w,
    int32_t stride_h, int32_t stride_w,
    int32_t dil_h, int32_t dil_w,
    int32_t filt_h, int32_t filt_w,
    int32_t out_h, int32_t out_w,
    int32_t *pad_top, int32_t *pad_left
) {
    if (padding_type == TFL_PAD_SAME) {
        int32_t eff_fh = (filt_h - 1) * dil_h + 1;
        int32_t eff_fw = (filt_w - 1) * dil_w + 1;
        int32_t tot_h = (out_h - 1) * stride_h + eff_fh - in_h;
        int32_t tot_w = (out_w - 1) * stride_w + eff_fw - in_w;
        *pad_top = (tot_h > 0) ? (tot_h / 2) : 0;
        *pad_left = (tot_w > 0) ? (tot_w / 2) : 0;
    } else {
        *pad_top = 0;
        *pad_left = 0;
    }
}

static void eval_conv_2d(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    const tflm_tensor_t *w_t = &m->tensors[op->inputs[1]];
    const tflm_tensor_t *b_t = (op->num_inputs >= 3 && op->inputs[2] >= 0) ? &m->tensors[op->inputs[2]] : NULL;
    tflm_tensor_t *out_t = &m->tensors[op->output];

    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    const int8_t *w_d = (const int8_t *)tensor_bytes_ro(w_t);
    const int32_t *b_d = b_t ? (const int32_t *)tensor_bytes_ro(b_t) : NULL;
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const int32_t batches = in_t->dims[0];
    const int32_t in_h = in_t->dims[1], in_w = in_t->dims[2], in_c = in_t->dims[3];
    const int32_t out_c = w_t->dims[0], fh = w_t->dims[1], fw = w_t->dims[2];
    const int32_t out_h = out_t->dims[1], out_w = out_t->dims[2];

    int32_t pad_t, pad_l;
    compute_padding_hw(op->padding, in_h, in_w, op->stride_h, op->stride_w,
                       op->dilation_h, op->dilation_w, fh, fw, out_h, out_w, &pad_t, &pad_l);

    const float in_scale = in_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0];
    const float out_scale = out_t->scales[0];
    const int32_t out_zp = out_t->zero_points[0];

    int32_t act_min, act_max;
    compute_act_bounds_int8(op->activation, out_scale, out_zp, &act_min, &act_max);

    for (int32_t n = 0; n < batches; ++n) {
        for (int32_t oh = 0; oh < out_h; ++oh) {
            const int32_t ih_base = oh * op->stride_h - pad_t;
            for (int32_t ow = 0; ow < out_w; ++ow) {
                const int32_t iw_base = ow * op->stride_w - pad_l;
                int8_t *out_px = out_d + ((n * out_h + oh) * out_w + ow) * out_c;

                for (int32_t oc = 0; oc < out_c; ++oc) {
                    int32_t acc = b_d ? b_d[oc] : 0;
                    const float w_sc = (w_t->num_scales > 1) ? w_t->scales[oc] : w_t->scales[0];
                    const int32_t w_zp = (w_t->num_scales > 1) ? w_t->zero_points[oc] : w_t->zero_points[0];
                    const int8_t *w_oc = w_d + oc * fh * fw * in_c;

                    for (int32_t kh = 0; kh < fh; ++kh) {
                        const int32_t ih = ih_base + kh * op->dilation_h;
                        if (ih < 0 || ih >= in_h) continue;
                        for (int32_t kw = 0; kw < fw; ++kw) {
                            const int32_t iw = iw_base + kw * op->dilation_w;
                            if (iw < 0 || iw >= in_w) continue;
                            const int8_t *in_px = in_d + ((n * in_h + ih) * in_w + iw) * in_c;
                            const int8_t *w_px = w_oc + (kh * fw + kw) * in_c;
                            for (int32_t ic = 0; ic < in_c; ++ic) {
                                acc += ((int32_t)in_px[ic] - in_zp) * ((int32_t)w_px[ic] - w_zp);
                            }
                        }
                    }
                    float eff_scale = (in_scale * w_sc) / out_scale;
                    int32_t q = round_to_nearest_i32((float)acc * eff_scale) + out_zp;
                    out_px[oc] = (int8_t)clamp_i32(q, act_min, act_max);
                }
            }
        }
    }
}

static void eval_depthwise_conv_2d(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    const tflm_tensor_t *w_t = &m->tensors[op->inputs[1]];
    const tflm_tensor_t *b_t = (op->num_inputs >= 3 && op->inputs[2] >= 0) ? &m->tensors[op->inputs[2]] : NULL;
    tflm_tensor_t *out_t = &m->tensors[op->output];

    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    const int8_t *w_d = (const int8_t *)tensor_bytes_ro(w_t);
    const int32_t *b_d = b_t ? (const int32_t *)tensor_bytes_ro(b_t) : NULL;
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const int32_t batches = in_t->dims[0];
    const int32_t in_h = in_t->dims[1], in_w = in_t->dims[2], in_c = in_t->dims[3];
    const int32_t fh = w_t->dims[1], fw = w_t->dims[2], out_c = w_t->dims[3];
    const int32_t out_h = out_t->dims[1], out_w = out_t->dims[2];
    const int32_t dm = op->depth_multiplier;

    int32_t pad_t, pad_l;
    compute_padding_hw(op->padding, in_h, in_w, op->stride_h, op->stride_w,
                       op->dilation_h, op->dilation_w, fh, fw, out_h, out_w, &pad_t, &pad_l);

    const float in_scale = in_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0];
    const float out_scale = out_t->scales[0];
    const int32_t out_zp = out_t->zero_points[0];

    int32_t act_min, act_max;
    compute_act_bounds_int8(op->activation, out_scale, out_zp, &act_min, &act_max);

    for (int32_t n = 0; n < batches; ++n) {
        for (int32_t oh = 0; oh < out_h; ++oh) {
            const int32_t ih_base = oh * op->stride_h - pad_t;
            for (int32_t ow = 0; ow < out_w; ++ow) {
                const int32_t iw_base = ow * op->stride_w - pad_l;
                int8_t *out_px = out_d + ((n * out_h + oh) * out_w + ow) * out_c;

                for (int32_t ic = 0; ic < in_c; ++ic) {
                    for (int32_t m_idx = 0; m_idx < dm; ++m_idx) {
                        const int32_t oc = ic * dm + m_idx;
                        int32_t acc = b_d ? b_d[oc] : 0;
                        const float w_sc = (w_t->num_scales > 1) ? w_t->scales[oc] : w_t->scales[0];
                        const int32_t w_zp = (w_t->num_scales > 1) ? w_t->zero_points[oc] : w_t->zero_points[0];

                        for (int32_t kh = 0; kh < fh; ++kh) {
                            const int32_t ih = ih_base + kh * op->dilation_h;
                            if (ih < 0 || ih >= in_h) continue;
                            for (int32_t kw = 0; kw < fw; ++kw) {
                                const int32_t iw = iw_base + kw * op->dilation_w;
                                if (iw < 0 || iw >= in_w) continue;
                                int32_t iv = in_d[((n * in_h + ih) * in_w + iw) * in_c + ic];
                                int32_t wv = w_d[(kh * fw + kw) * out_c + oc];
                                acc += (iv - in_zp) * (wv - w_zp);
                            }
                        }
                        float eff_scale = (in_scale * w_sc) / out_scale;
                        int32_t q = round_to_nearest_i32((float)acc * eff_scale) + out_zp;
                        out_px[oc] = (int8_t)clamp_i32(q, act_min, act_max);
                    }
                }
            }
        }
    }
}

static void eval_fully_connected(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    const tflm_tensor_t *w_t = &m->tensors[op->inputs[1]];
    const tflm_tensor_t *b_t = (op->num_inputs >= 3 && op->inputs[2] >= 0) ? &m->tensors[op->inputs[2]] : NULL;
    tflm_tensor_t *out_t = &m->tensors[op->output];

    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    const int8_t *w_d = (const int8_t *)tensor_bytes_ro(w_t);
    const int32_t *b_d = b_t ? (const int32_t *)tensor_bytes_ro(b_t) : NULL;
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const int32_t out_c = w_t->dims[0];
    const int32_t in_c = w_t->dims[1];
    const int32_t batches = (int32_t)(in_t->num_elems / (size_t)in_c);

    const float in_scale = in_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0];
    const float out_scale = out_t->scales[0];
    const int32_t out_zp = out_t->zero_points[0];

    int32_t act_min, act_max;
    compute_act_bounds_int8(op->activation, out_scale, out_zp, &act_min, &act_max);

    for (int32_t b = 0; b < batches; ++b) {
        const int8_t *in_row = in_d + b * in_c;
        int8_t *out_row = out_d + b * out_c;
        for (int32_t oc = 0; oc < out_c; ++oc) {
            int32_t acc = b_d ? b_d[oc] : 0;
            const float w_sc = (w_t->num_scales > 1) ? w_t->scales[oc] : w_t->scales[0];
            const int32_t w_zp = (w_t->num_scales > 1) ? w_t->zero_points[oc] : w_t->zero_points[0];
            const int8_t *w_row = w_d + oc * in_c;
            for (int32_t ic = 0; ic < in_c; ++ic) {
                acc += ((int32_t)in_row[ic] - in_zp) * ((int32_t)w_row[ic] - w_zp);
            }
            float eff_scale = (in_scale * w_sc) / out_scale;
            int32_t q = round_to_nearest_i32((float)acc * eff_scale) + out_zp;
            out_row[oc] = (int8_t)clamp_i32(q, act_min, act_max);
        }
    }
}

static void eval_pool_2d(const tflm_op_t *op, sanity_tflm_model_t *m, bool is_max) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    tflm_tensor_t *out_t = &m->tensors[op->output];
    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const int32_t batches = in_t->dims[0], in_h = in_t->dims[1], in_w = in_t->dims[2], ch = in_t->dims[3];
    const int32_t out_h = out_t->dims[1], out_w = out_t->dims[2];
    const int32_t fh = op->filter_h, fw = op->filter_w;

    int32_t pad_t, pad_l;
    compute_padding_hw(op->padding, in_h, in_w, op->stride_h, op->stride_w,
                       1, 1, fh, fw, out_h, out_w, &pad_t, &pad_l);

    int32_t act_min, act_max;
    compute_act_bounds_int8(op->activation, out_t->scales[0], out_t->zero_points[0], &act_min, &act_max);

    for (int32_t n = 0; n < batches; ++n) {
        for (int32_t oh = 0; oh < out_h; ++oh) {
            const int32_t ih_base = oh * op->stride_h - pad_t;
            for (int32_t ow = 0; ow < out_w; ++ow) {
                const int32_t iw_base = ow * op->stride_w - pad_l;
                int8_t *out_px = out_d + ((n * out_h + oh) * out_w + ow) * ch;

                for (int32_t c = 0; c < ch; ++c) {
                    int32_t acc = is_max ? -128 : 0;
                    int32_t count = 0;
                    for (int32_t kh = 0; kh < fh; ++kh) {
                        int32_t ih = ih_base + kh;
                        if (ih < 0 || ih >= in_h) continue;
                        for (int32_t kw = 0; kw < fw; ++kw) {
                            int32_t iw = iw_base + kw;
                            if (iw < 0 || iw >= in_w) continue;
                            int32_t v = in_d[((n * in_h + ih) * in_w + iw) * ch + c];
                            if (is_max) {
                                if (v > acc) acc = v;
                            } else {
                                acc += v;
                                count++;
                            }
                        }
                    }
                    int32_t q = acc;
                    if (!is_max && count > 0) {
                        /* Symmetric integer average rounding */
                        q = (acc >= 0) ? ((acc + count / 2) / count) : ((acc - count / 2) / count);
                    }
                    out_px[c] = (int8_t)clamp_i32(q, act_min, act_max);
                }
            }
        }
    }
}

static void eval_mean_hw(const tflm_op_t *op, sanity_tflm_model_t *m) {
    /* Supports spatial global/axis MEAN over axes [1, 2] on 4D NHWC [N, H, W, C] */
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    tflm_tensor_t *out_t = &m->tensors[op->output];
    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const float in_sc = in_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0];
    const float out_sc = out_t->scales[0];
    const int32_t out_zp = out_t->zero_points[0];

    if (in_t->rank == 4 && out_t->num_elems == (size_t)(in_t->dims[0] * in_t->dims[3])) {
        int32_t batches = in_t->dims[0], h = in_t->dims[1], w = in_t->dims[2], ch = in_t->dims[3];
        int32_t hw = h * w;
        for (int32_t n = 0; n < batches; ++n) {
            for (int32_t c = 0; c < ch; ++c) {
                int32_t sum = 0;
                for (int32_t y = 0; y < h; ++y) {
                    for (int32_t x = 0; x < w; ++x) {
                        sum += in_d[((n * h + y) * w + x) * ch + c];
                    }
                }
                float mean_real = (((float)sum / (float)hw) - (float)in_zp) * in_sc;
                int32_t q = round_to_nearest_i32(mean_real / out_sc) + out_zp;
                out_d[n * ch + c] = (int8_t)clamp_i32(q, -128, 127);
            }
        }
    } else {
        /* Fallback full-tensor mean */
        int32_t sum = 0;
        for (size_t i = 0; i < in_t->num_elems; ++i) sum += in_d[i];
        float mean_real = (((float)sum / (float)in_t->num_elems) - (float)in_zp) * in_sc;
        int32_t q = round_to_nearest_i32(mean_real / out_sc) + out_zp;
        int8_t q8 = (int8_t)clamp_i32(q, -128, 127);
        for (size_t i = 0; i < out_t->num_elems; ++i) out_d[i] = q8;
    }
}

static void normalize_4d(const tflm_tensor_t *t, int32_t d[4]) {
    int offset = 4 - t->rank;
    for (int i = 0; i < 4; ++i) {
        d[i] = (i < offset) ? 1 : t->dims[i - offset];
    }
}

static void eval_binary_broadcast(const tflm_op_t *op, sanity_tflm_model_t *m, bool is_mul) {
    const tflm_tensor_t *a_t = &m->tensors[op->inputs[0]];
    const tflm_tensor_t *b_t = &m->tensors[op->inputs[1]];
    tflm_tensor_t *out_t = &m->tensors[op->output];

    const int8_t *a_d = (const int8_t *)tensor_bytes_ro(a_t);
    const int8_t *b_d = (const int8_t *)tensor_bytes_ro(b_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    int32_t ad[4], bd[4], od[4];
    normalize_4d(a_t, ad);
    normalize_4d(b_t, bd);
    normalize_4d(out_t, od);

    const float a_sc = a_t->scales[0], b_sc = b_t->scales[0], out_sc = out_t->scales[0];
    const int32_t a_zp = a_t->zero_points[0], b_zp = b_t->zero_points[0], out_zp = out_t->zero_points[0];

    int32_t act_min, act_max;
    compute_act_bounds_int8(op->activation, out_sc, out_zp, &act_min, &act_max);

    for (int32_t i0 = 0; i0 < od[0]; ++i0) {
        int32_t a0 = (ad[0] == 1) ? 0 : i0;
        int32_t b0 = (bd[0] == 1) ? 0 : i0;
        for (int32_t i1 = 0; i1 < od[1]; ++i1) {
            int32_t a1 = (ad[1] == 1) ? 0 : i1;
            int32_t b1 = (bd[1] == 1) ? 0 : i1;
            for (int32_t i2 = 0; i2 < od[2]; ++i2) {
                int32_t a2 = (ad[2] == 1) ? 0 : i2;
                int32_t b2 = (bd[2] == 1) ? 0 : i2;
                for (int32_t i3 = 0; i3 < od[3]; ++i3) {
                    int32_t a3 = (ad[3] == 1) ? 0 : i3;
                    int32_t b3 = (bd[3] == 1) ? 0 : i3;

                    float va = ((float)a_d[((a0 * ad[1] + a1) * ad[2] + a2) * ad[3] + a3] - (float)a_zp) * a_sc;
                    float vb = ((float)b_d[((b0 * bd[1] + b1) * bd[2] + b2) * bd[3] + b3] - (float)b_zp) * b_sc;
                    float vr = is_mul ? (va * vb) : (va + vb);
                    int32_t q = round_to_nearest_i32(vr / out_sc) + out_zp;
                    out_d[((i0 * od[1] + i1) * od[2] + i2) * od[3] + i3] = (int8_t)clamp_i32(q, act_min, act_max);
                }
            }
        }
    }
}

static void eval_pad(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    const tflm_tensor_t *pad_t = &m->tensors[op->inputs[1]];
    tflm_tensor_t *out_t = &m->tensors[op->output];

    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    const int32_t *p_d = (const int32_t *)tensor_bytes_ro(pad_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    int8_t pad_val = (int8_t)clamp_i32(in_t->zero_points[0], -128, 127);
    memset(out_d, pad_val, out_t->byte_size);

    int32_t p0 = p_d[0], p1 = p_d[2], p2 = p_d[4], p3 = p_d[6];
    for (int32_t n = 0; n < in_t->dims[0]; ++n) {
        for (int32_t h = 0; h < in_t->dims[1]; ++h) {
            for (int32_t w = 0; w < in_t->dims[2]; ++w) {
                for (int32_t c = 0; c < in_t->dims[3]; ++c) {
                    int32_t on = n + p0, oh = h + p1, ow = w + p2, oc = c + p3;
                    out_d[((on * out_t->dims[1] + oh) * out_t->dims[2] + ow) * out_t->dims[3] + oc] =
                        in_d[((n * in_t->dims[1] + h) * in_t->dims[2] + w) * in_t->dims[3] + c];
                }
            }
        }
    }
}

static void eval_reshape_or_requant(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    tflm_tensor_t *out_t = &m->tensors[op->output];
    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    if (op->builtin_code == TFL_OP_RESHAPE ||
        (in_t->scales[0] == out_t->scales[0] && in_t->zero_points[0] == out_t->zero_points[0])) {
        if (out_d != in_d) {
            memcpy(out_d, in_d, out_t->byte_size);
        }
        return;
    }

    const float in_sc = in_t->scales[0], out_sc = out_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0], out_zp = out_t->zero_points[0];
    for (size_t i = 0; i < out_t->num_elems; ++i) {
        float x = ((float)in_d[i] - (float)in_zp) * in_sc;
        int32_t q = round_to_nearest_i32(x / out_sc) + out_zp;
        out_d[i] = (int8_t)clamp_i32(q, -128, 127);
    }
}

static void eval_unary_activation(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    tflm_tensor_t *out_t = &m->tensors[op->output];
    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const float in_sc = in_t->scales[0], out_sc = out_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0], out_zp = out_t->zero_points[0];

    for (size_t i = 0; i < in_t->num_elems; ++i) {
        float x = ((float)in_d[i] - (float)in_zp) * in_sc;
        float y = x;
        if (op->builtin_code == TFL_OP_RELU) {
            if (y < 0.0f) y = 0.0f;
        } else if (op->builtin_code == TFL_OP_RELU6) {
            if (y < 0.0f) y = 0.0f;
            if (y > 6.0f) y = 6.0f;
        } else if (op->builtin_code == TFL_OP_LOGISTIC) {
            y = 1.0f / (1.0f + expf(-x));
        }
        int32_t q = round_to_nearest_i32(y / out_sc) + out_zp;
        out_d[i] = (int8_t)clamp_i32(q, -128, 127);
    }
}

static void eval_softmax(const tflm_op_t *op, sanity_tflm_model_t *m) {
    const tflm_tensor_t *in_t = &m->tensors[op->inputs[0]];
    tflm_tensor_t *out_t = &m->tensors[op->output];
    const int8_t *in_d = (const int8_t *)tensor_bytes_ro(in_t);
    int8_t *out_d = (int8_t *)out_t->arena_ptr;

    const int32_t depth = in_t->dims[in_t->rank - 1];
    const size_t outer = in_t->num_elems / (size_t)depth;
    const float in_sc = in_t->scales[0], out_sc = out_t->scales[0];
    const int32_t out_zp = out_t->zero_points[0];

    float probs[64];
    for (size_t o = 0; o < outer; ++o) {
        const int8_t *row_in = in_d + o * (size_t)depth;
        int8_t *row_out = out_d + o * (size_t)depth;
        int8_t max_q = row_in[0];
        for (int32_t c = 1; c < depth; ++c) {
            if (row_in[c] > max_q) max_q = row_in[c];
        }
        float sum = 0.0f;
        for (int32_t c = 0; c < depth && c < 64; ++c) {
            float diff = ((float)row_in[c] - (float)max_q) * in_sc * op->softmax_beta;
            probs[c] = expf(diff);
            sum += probs[c];
        }
        for (int32_t c = 0; c < depth && c < 64; ++c) {
            float p = (sum > 0.0f) ? (probs[c] / sum) : 0.0f;
            int32_t q = round_to_nearest_i32(p / out_sc) + out_zp;
            row_out[c] = (int8_t)clamp_i32(q, -128, 127);
        }
    }
}

int sanity_tflm_invoke_patch(
    sanity_tflm_model_t *model,
    const float *patch_96x64,
    float *out_commercial_prob
) {
    if (!model || !patch_96x64 || !out_commercial_prob) return -1;

    /* 1. Quantize float32 [1, 96, 64, 1] patch into INT8 input tensor */
    tflm_tensor_t *in_t = &model->tensors[model->input_tensor_idx];
    if (!in_t->scales || in_t->num_scales == 0) return -2;
    const float in_sc = in_t->scales[0];
    const int32_t in_zp = in_t->zero_points[0];
    int8_t *in_buf = (int8_t *)in_t->arena_ptr;

    for (size_t i = 0; i < SANITY_PATCH_ELEMENTS; ++i) {
        int32_t q = round_to_nearest_i32(patch_96x64[i] / in_sc) + in_zp;
        in_buf[i] = (int8_t)clamp_i32(q, -128, 127);
    }

    /* 2. Execute topologically sorted INT8 operator schedule */
    for (uint32_t i = 0; i < model->num_ops; ++i) {
        const tflm_op_t *op = &model->ops[i];
        switch (op->builtin_code) {
            case TFL_OP_CONV_2D:
                eval_conv_2d(op, model);
                break;
            case TFL_OP_DEPTHWISE_CONV_2D:
                eval_depthwise_conv_2d(op, model);
                break;
            case TFL_OP_FULLY_CONNECTED:
                eval_fully_connected(op, model);
                break;
            case TFL_OP_AVERAGE_POOL_2D:
                eval_pool_2d(op, model, false);
                break;
            case TFL_OP_MAX_POOL_2D:
                eval_pool_2d(op, model, true);
                break;
            case TFL_OP_MEAN:
                eval_mean_hw(op, model);
                break;
            case TFL_OP_ADD:
                eval_binary_broadcast(op, model, false);
                break;
            case TFL_OP_MUL:
                eval_binary_broadcast(op, model, true);
                break;
            case TFL_OP_PAD:
                eval_pad(op, model);
                break;
            case TFL_OP_RESHAPE:
            case TFL_OP_QUANTIZE:
            case TFL_OP_DEQUANTIZE:
                eval_reshape_or_requant(op, model);
                break;
            case TFL_OP_RELU:
            case TFL_OP_RELU6:
            case TFL_OP_LOGISTIC:
                eval_unary_activation(op, model);
                break;
            case TFL_OP_SOFTMAX:
                eval_softmax(op, model);
                break;
            default:
                return -3;
        }
    }

    /* 3. Dequantize output INT8 tensor -> commercial probability in [0.0, 1.0] */
    const tflm_tensor_t *out_t = &model->tensors[model->output_tensor_idx];
    const int8_t *out_buf = (const int8_t *)out_t->arena_ptr;
    float out_sc = out_t->scales[0];
    int32_t out_zp = out_t->zero_points[0];

    /* Support both [1, 1] sigmoid output and [1, 2] softmax [P(content), P(commercial)] output */
    int8_t raw_q = (out_t->num_elems >= 2) ? out_buf[1] : out_buf[0];
    float prob = ((float)raw_q - (float)out_zp) * out_sc;
    if (prob < 0.0f) prob = 0.0f;
    if (prob > 1.0f) prob = 1.0f;
    *out_commercial_prob = prob;
    return 0;
}
