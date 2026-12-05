#ifndef AIFESCUSTOM_QUANTIZZATION_H
#define AIFESCUSTOM_QUANTIZZATION_H

#include <math.h>
#include <float.h>
#include <string.h>

#include "aifes.h"
#include "aifescustom.h"

/*
 * Fake-quantization-aware training (Q7 / Q31).
 *
 *   q     = clamp(round(x * 2^s) + z)        (Eq. 7)
 *   x_hat = 2^-s * (q - z)                   (Eq. 8)
 *
 * Shift and zero-point are computed here instead of using
 * aimath_q7/q31_calc_q_params_from_f32: the AIfES Q31 version evaluates
 * (1 << 32) on an int when the value range is < 1 (always the case for the
 * weights), which yields a wrong zero-point and maps every negative value
 * x to x + 1. Computations are done in double/int64 to avoid overflow.
 *
 * Before the final mapping (is_quantizate == false) weights, bias and network
 * input are quantized and reconstructed (q+d). After the final mapping the
 * parameter buffers hold the integer codes and are always reconstructed with
 * Eq. 8 before the floating-point MAC; the network input keeps being q+d.
 */

extern bool is_quantizate;

static void qat_range(Quantization qtype, int64_t *lo, int64_t *hi) {
    if (qtype == Q31) {
        *lo = INT32_MIN;
        *hi = INT32_MAX;
    } else {
        *lo = INT8_MIN;
        *hi = INT8_MAX;
    }
}

static bool qat_get_params(Quantization qtype, const void *qat_params, int *shift, int64_t *zero_point) {
    if (!qat_params) return false;
    switch (qtype) {
        case Q31: {
            const aimath_q31_params_t *q = (const aimath_q31_params_t *) qat_params;
            *shift = q->shift;
            *zero_point = q->zero_point;
            return true;
        }
        case Q7: {
            const aimath_q7_params_t *q = (const aimath_q7_params_t *) qat_params;
            *shift = q->shift;
            *zero_point = q->zero_point;
            return true;
        }
        default: return false;
    }
}

/* Eq. 7: float -> integer code (returned as double so it can be stored in the float buffers). */
static double qat_to_code(Quantization qtype, float value, const void *qat_params) {
    int shift;
    int64_t zero_point, lo, hi;
    if (!qat_get_params(qtype, qat_params, &shift, &zero_point)) return value;
    qat_range(qtype, &lo, &hi);

    int64_t q = (int64_t) llround(ldexp((double) value, shift)) + zero_point;
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return (double) q;
}

/* Eq. 8: integer code -> float. */
static float qat_from_code(Quantization qtype, double code, const void *qat_params) {
    int shift;
    int64_t zero_point;
    if (!qat_get_params(qtype, qat_params, &shift, &zero_point)) return (float) code;
    return (float) ldexp(code - (double) zero_point, -shift);
}

static void qat_calc_params(Quantization qtype, float min_val, float max_val, void *qat_params) {
    const int bits = qtype == Q31 ? 32 : 8;
    int64_t lo, hi;
    qat_range(qtype, &lo, &hi);

    // The range always contains 0, so 0 (e.g. pruned weights) is represented exactly by the zero-point
    if (min_val > 0) min_val = 0;
    if (max_val < 0) max_val = 0;

    int shift = 0;
    int64_t zero_point = 0;

    const double interval = (double) max_val - (double) min_val;
    if (interval > 0) {
        // Smallest e such that 2^e > interval
        int e;
        frexp(interval, &e);
        shift = bits - e;
        if (shift < 0) shift = 0; // values outside the representable range get clamped

        const double min_new = (double) min_val - (ldexp(1.0, e) - interval) / 2.0;
        zero_point = (int64_t) llround(-ldexp(min_new, shift)) + lo;
        if (zero_point < lo) zero_point = lo;
        if (zero_point > hi) zero_point = hi;
    }

    switch (qtype) {
        case Q31: {
            aimath_q31_params_t *q = (aimath_q31_params_t *) qat_params;
            q->shift = (uint16_t) shift;
            q->zero_point = (int32_t) zero_point;
            break;
        }
        case Q7: {
            aimath_q7_params_t *q = (aimath_q7_params_t *) qat_params;
            q->shift = (uint16_t) shift;
            q->zero_point = (int8_t) zero_point;
            break;
        }
        default: break;
    }
}

static bool init_qat_params(aitensor_t *tensor, Quantization qType) {
    if (!tensor) return false;

    void *q = NULL;
    switch (qType) {
        case Q31: {
            q = (aimath_q31_params_t *) mem_calloc(1, sizeof(aimath_q31_params_t));
            break;
        }
        case Q7: {
            q = (aimath_q7_params_t *) mem_calloc(1, sizeof(aimath_q7_params_t));
            break;
        }
        default:
            SAFE_EXIT_FAILURE("Errore quantizzazione: tipo non supportato");
    }
    tensor->tensor_params = q;
    return true;
}

static void init_quantize(aiconfiguration_t *conf, aimodel_t *model) {
    ailayer_t *layer = model->input_layer;

    // Network input
    if (!init_qat_params(&(layer->result), conf->quantization)) {
        SAFE_EXIT_FAILURE("Errore quantizzazione");
    }

    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;

        if (strcmp(layer->layer_type->name, "Dense") == 0) {
            ailayer_dense_f32_t *layer_cast = (ailayer_dense_f32_t *) layer;
            if (!init_qat_params(&(layer_cast->weights), conf->quantization)
                || !init_qat_params(&(layer_cast->bias), conf->quantization)) {
                SAFE_EXIT_FAILURE("Errore quantizzazione");
            }
        } else if (strcmp(layer->layer_type->name, "Conv2D") == 0) {
            ailayer_conv2d_f32_t *layer_cast = (ailayer_conv2d_f32_t *) layer;
            if (!init_qat_params(&(layer_cast->weights), conf->quantization)
                || !init_qat_params(&(layer_cast->bias), conf->quantization)) {
                SAFE_EXIT_FAILURE("Errore quantizzazione");
            }
        }
    }
}

static bool update_qat_params(Quantization qtype, const aitensor_t *t) {
    if (!t || !t->data || !(t->tensor_params)) return false;

    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;

    const float *data = (const float *) t->data;
    const uint32_t size = aimath_tensor_elements(t);

    for (uint32_t i = 0; i < size; i++) {
        const float v = data[i];
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
    }

    qat_calc_params(qtype, min_val, max_val, t->tensor_params);
    return true;
}

/*
 * Recompute shift/zero-point of weights and bias from their current values.
 * The parameters do not change between the samples of a batch, so this is
 * called once per training step / evaluation instead of at every forward call.
 */
static void refresh_qat_params(aiconfiguration_t *conf, aimodel_t *model) {
    if (conf->quantization == F32 || is_quantizate) return;

    ailayer_t *layer = model->input_layer;
    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;

        if (strcmp(layer->layer_type->name, "Dense") == 0) {
            ailayer_dense_f32_t *layer_cast = (ailayer_dense_f32_t *) layer;
            update_qat_params(conf->quantization, &(layer_cast->weights));
            update_qat_params(conf->quantization, &(layer_cast->bias));
        } else if (strcmp(layer->layer_type->name, "Conv2D") == 0) {
            ailayer_conv2d_f32_t *layer_cast = (ailayer_conv2d_f32_t *) layer;
            update_qat_params(conf->quantization, &(layer_cast->weights));
            update_qat_params(conf->quantization, &(layer_cast->bias));
        }
    }
}

/* Final mapping: weights and bias are replaced by their integer codes (kept in the float buffers). */
static bool aimath_quantize_tensor(aitensor_t *t, aiconfiguration_t *conf) {
    if (!t || !t->data || !t->tensor_params) return false;
    float *data = (float *) t->data;

    const uint32_t size = aimath_tensor_elements(t);
    for (uint32_t i = 0; i < size; i++) {
        data[i] = (float) qat_to_code(conf->quantization, data[i], t->tensor_params);
    }

    return true;
}

static void quantize(aiconfiguration_t *conf, aimodel_t *model) {
    refresh_qat_params(conf, model);

    ailayer_t *layer = model->input_layer;
    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;

        if (strcmp(layer->layer_type->name, "Dense") == 0) {
            ailayer_dense_f32_t *layer_cast = (ailayer_dense_f32_t *) layer;
            if (!aimath_quantize_tensor(&(layer_cast->weights), conf)
                || !aimath_quantize_tensor(&(layer_cast->bias), conf)) {
                SAFE_EXIT_FAILURE("Errore quantizzazione");
            }
        } else if (strcmp(layer->layer_type->name, "Conv2D") == 0) {
            ailayer_conv2d_f32_t *layer_cast = (ailayer_conv2d_f32_t *) layer;
            if (!aimath_quantize_tensor(&(layer_cast->weights), conf)
                || !aimath_quantize_tensor(&(layer_cast->bias), conf)) {
                SAFE_EXIT_FAILURE("Errore quantizzazione");
            }
        }
    }

    is_quantizate = true;
}

/* Value used by the forward pass for an operand that is not a model parameter (network input): q+d. */
static inline float qat_input_value(Quantization qtype, float value, const void *qat_params) {
    if (!qat_params) return value;
    return qat_from_code(qtype, qat_to_code(qtype, value, qat_params), qat_params);
}

/* Value used by the forward pass for a parameter: q+d during training, d after the final mapping. */
static inline float qat_param_value(Quantization qtype, float value, const void *qat_params) {
    if (!qat_params) return value;
    if (is_quantizate) return qat_from_code(qtype, value, qat_params);
    return qat_from_code(qtype, qat_to_code(qtype, value, qat_params), qat_params);
}


/*-------------------------- Dense --------------------------*/

static void aimath_f32_default_linear_quantized(Quantization Q, const aitensor_t *a, const aitensor_t *b,
                                                const aitensor_t *c, aitensor_t *result) {
    uint16_t i, j, k;
    float sum;

    const float *a_data = (const float *) a->data;
    const float *b_data = (const float *) b->data;
    const float *c_data = c != NULL ? (const float *) c->data : NULL;
    float *result_data = (float *) result->data;

    const void *qat_params_a = a->tensor_params;
    const void *qat_params_b = b->tensor_params;
    const void *qat_params_c = c ? c->tensor_params : NULL;

    for (i = 0; i < a->shape[0]; i++) {
        for (j = 0; j < b->shape[1]; j++) {
            sum = 0.0f;
            for (k = 0; k < a->shape[1]; k++) {
                const float a_val = qat_input_value(Q, a_data[i * a->shape[1] + k], qat_params_a);
                const float b_val = qat_param_value(Q, b_data[k * b->shape[1] + j], qat_params_b);
                sum += a_val * b_val;
            }
            if (c != NULL) {
                sum += qat_param_value(Q, c_data[j], qat_params_c);
            }
            result_data[i * result->shape[1] + j] = sum;
        }
    }
}

static void ailayer_dense_forward_qat(Quantization Q, ailayer_t *self) {
    aitensor_t *x_in = &(self->input_layer->result);
    aitensor_t *x_out = &(self->result);
    ailayer_dense_t *layer = (ailayer_dense_t *) (self->layer_configuration);

    // Only the network input has quantization params; for the other inputs this is a no-op
    update_qat_params(Q, x_in);
    aimath_f32_default_linear_quantized(Q, x_in, &(layer->weights), &(layer->bias), x_out);
}

static void ailayer_dense_forward_Q31(ailayer_t *self) {
    ailayer_dense_forward_qat(Q31, self);
}

static void ailayer_dense_forward_Q7(ailayer_t *self) {
    ailayer_dense_forward_qat(Q7, self);
}


/*-------------------------- Conv2d --------------------------*/

static void aimath_f32_default_conv2d_add_quantized(
    Quantization q,
    const aitensor_t *input,
    const uint16_t stride[2], // [s_h, s_w]
    const uint16_t dilation[2], // [d_h, d_w]
    const int16_t padding[2][2],
    const aitensor_t *kernel,
    const float *bias,
    const uint8_t rotated_kernel, // wether or not the kernel is rotated by 180°; default is TRUE (1)
    const int16_t *input_use_dims, // Indices of dimensions for h and w
    const int16_t *output_use_dims, // Indices of dimensions for h and w
    const int16_t *kernel_use_dims, // Indices of dimensions for h and w
    aitensor_t *output) {
    // Input format: NCHW
    // Weights format: FCHW

    uint16_t n_h; // Input height
    uint16_t n_w; // Input width
    uint16_t o_h; // Output height
    uint16_t o_w; // Output width
    uint16_t k_h;
    uint16_t k_w;

    uint32_t acc;
    int8_t i;

    // ------------- Calculate the index multiplier for the given dimensions -----------------
    uint32_t x_1;
    uint32_t x_2;
    uint32_t x_3 = 0;
    acc = 1;
    for (i = input->dim - 1; i >= 0; i--) {
        if (input_use_dims[i] == -1) {
            x_1 = acc;
            n_h = input->shape[i];
        } else if (input_use_dims[i] == -2) {
            x_2 = acc;
            n_w = input->shape[i];
        } else x_3 += input_use_dims[i] * acc;
        acc *= input->shape[i];
    }

    uint32_t k_1;
    uint32_t k_2;
    uint32_t k_3 = 0;
    acc = 1;
    for (i = kernel->dim - 1; i >= 0; i--) {
        if (kernel_use_dims[i] == -1) {
            k_1 = acc;
            k_h = kernel->shape[i];
        } else if (kernel_use_dims[i] == -2) {
            k_2 = acc;
            k_w = kernel->shape[i];
        } else k_3 += kernel_use_dims[i] * acc;
        acc *= kernel->shape[i];
    }

    uint32_t y_1;
    uint32_t y_2;
    uint32_t y_3 = 0;
    acc = 1;
    for (i = output->dim - 1; i >= 0; i--) {
        if (output_use_dims[i] == -1) {
            y_1 = acc;
            o_h = output->shape[i];
        } else if (output_use_dims[i] == -2) {
            y_2 = acc;
            o_w = output->shape[i];
        } else {
            y_3 += output_use_dims[i] * acc;
        }
        acc *= output->shape[i];
    }
    (void) o_h;
    (void) o_w;
    // -------------------------------------------------------------

    // Stride
    uint16_t s_h = stride[0];
    uint16_t s_w = stride[1];
    // Dilation
    uint16_t d_h = dilation[0];
    uint16_t d_w = dilation[1];

    int16_t p_h0 = padding[0][0];
    int16_t p_h1 = padding[0][1];
    int16_t p_w0 = padding[1][0];
    int16_t p_w1 = padding[1][1];


    int32_t y_h_idx, y_w_idx, k_h_idx, k_w_idx;
    // Output dimensions: floor((N + P0 + P1 - (D * (K - 1) + 1)) / S + 1)
    uint32_t out_h = (uint32_t) ((n_h + p_h0 + p_h1 - (d_h * (k_h - 1) + 1)) / s_h) + 1;
    uint32_t out_w = (uint32_t) ((n_w + p_w0 + p_w1 - (d_w * (k_w - 1) + 1)) / s_w) + 1;

    const float *kernel_data = kernel->data;
    float *y_data = output->data;
    const float *x_data = input->data;
    float sum;
    uint32_t idx_h, idx_w; // Auxilary index variables

    const void *qat_params_input = input->tensor_params;
    const void *qat_params_kernel = kernel->tensor_params;

    for (y_h_idx = 0; y_h_idx < out_h; y_h_idx++) {
        for (y_w_idx = 0; y_w_idx < out_w; y_w_idx++) {
            sum = 0.0f;
            for (k_h_idx = 0; k_h_idx < k_h; k_h_idx++) {
                for (k_w_idx = 0; k_w_idx < k_w; k_w_idx++) {
                    idx_h = s_h * y_h_idx + d_h * k_h_idx;
                    idx_w = s_w * y_w_idx + d_w * k_w_idx;
                    // Check for padding constraints
                    // (Crop some values at zero to make comparing signed and unsigned integers possible)
                    if (idx_h >= (p_h0 < 0 ? 0 : p_h0) && idx_w >= (p_w0 < 0 ? 0 : p_w0)
                        && idx_h < ((n_h + p_h0) < 0 ? 0 : (n_h + p_h0)) && idx_w < ((n_w + p_w0) < 0
                                ? 0
                                : (n_w + p_w0))) {
                        const uint32_t k_idx = rotated_kernel == FALSE
                                                   ? k_1 * k_h_idx + k_2 * k_w_idx + k_3
                                                   : k_1 * (k_h - k_h_idx - 1) + k_2 * (k_w - k_w_idx - 1) + k_3;

                        const float a_val = qat_input_value(
                            q, x_data[x_1 * (idx_h - p_h0) + x_2 * (idx_w - p_w0) + x_3], qat_params_input);
                        const float b_val = qat_param_value(q, kernel_data[k_idx], qat_params_kernel);

                        sum += a_val * b_val;
                    }
                }
            }
            if (bias != NULL) {
                sum += *bias;
            }
            y_data[y_1 * y_h_idx + y_2 * y_w_idx + y_3] += sum;
        }
    }
}


static void aimath_f32_default_conv2d_fwd_quantized(
    Quantization q,
    const aitensor_t *input,
    const uint16_t stride[2], // [s_h, s_w]
    const uint16_t dilation[2], // [d_h, d_w]
    const uint16_t padding[2],
    const aitensor_t *weights,
    const aitensor_t *bias,
    int8_t channel_axis,
    aitensor_t *output) {
    // Dimensions for h and w are fixed for input, kernel and result
    // The dynamic parts are the channel and filter numbers
    int16_t input_dims[4];
    int16_t weights_dims[4];
    int16_t output_dims[4];

    uint8_t channel_uaxis = channel_axis < 0 ? input->dim + channel_axis : channel_axis;
    // Negative axis = indexing from the end
    uint8_t h_ax, w_ax;
    uint16_t n_idx, f_idx, c_idx;
    uint16_t N = input->shape[0], F = weights->shape[0], C = weights->shape[channel_uaxis];
    int16_t fwd_padding[2][2];

    if (channel_uaxis == 1) {
        // Channels first
        h_ax = 2;
        w_ax = 3;
    } else if (channel_uaxis == 3) {
        // Channels last
        h_ax = 1;
        w_ax = 2;
    } else {
        // ERROR
        return;
    }
    input_dims[h_ax] = -1;
    input_dims[w_ax] = -2;
    output_dims[h_ax] = -1;
    output_dims[w_ax] = -2;
    weights_dims[h_ax] = -1;
    weights_dims[w_ax] = -2;

    if (padding[0] == AIFES_PADDING_SAME) {
        // Output shape should equal input shape
        // P = ceil(0.5 * ((N-1) * S - N + D * (K-1) + 1))
        fwd_padding[0][0] = (uint16_t) ((((uint32_t) 1 << 15) * (uint32_t) ((input->shape[h_ax] - 1) * stride[0]
                                                                            - input->shape[h_ax] + dilation[0] * (
                                                                                weights->shape[h_ax] - 1) + 1)
                                         + ((uint32_t) 1 << 16) - 1) >> 16);
        fwd_padding[0][1] = fwd_padding[0][0];
    } else {
        fwd_padding[0][0] = padding[0];
        fwd_padding[0][1] = padding[0];
    }
    if (padding[1] == AIFES_PADDING_SAME) {
        // Output shape should equal input shape
        // P = ceil(0.5 * ((N-1) * S - N + D * (K-1) + 1))
        fwd_padding[1][0] = (uint16_t) ((((uint32_t) 1 << 15) * (uint32_t) ((input->shape[w_ax] - 1) * stride[1]
                                                                            - input->shape[w_ax] + dilation[1] * (
                                                                                weights->shape[w_ax] - 1) + 1)
                                         + ((uint32_t) 1 << 16) - 1) >> 16);
        fwd_padding[1][1] = fwd_padding[1][0];
    } else {
        fwd_padding[1][0] = padding[1];
        fwd_padding[1][1] = padding[1];
    }

    // Init result with zeros
    aimath_f32_default_init_zeros(output);

    const void *qat_params_bias = bias->tensor_params;

    // Iterate over all samples
    for (n_idx = 0; n_idx < N; n_idx++) {
        input_dims[0] = n_idx;
        output_dims[0] = n_idx;

        // for all f: y_f = sum_c{x_c * k_fc}
        for (f_idx = 0; f_idx < F; f_idx++) {
            output_dims[channel_uaxis] = f_idx;
            weights_dims[0] = f_idx;

            // Bias value used by the forward pass; the stored parameter is never modified
            const float bias_val = qat_param_value(q, ((const float *) bias->data)[f_idx], qat_params_bias);

            for (c_idx = 0; c_idx < C; c_idx++) {
                input_dims[channel_uaxis] = c_idx;
                weights_dims[channel_uaxis] = c_idx;

                aimath_f32_default_conv2d_add_quantized(q,
                                                        input,
                                                        stride,
                                                        dilation,
                                                        fwd_padding,
                                                        weights,
                                                        c_idx + 1 == C ? &bias_val : NULL,
                                                        // Add the bias only when the last channel is reached
                                                        FALSE,
                                                        input_dims,
                                                        output_dims,
                                                        weights_dims,
                                                        output);
            }
        }
    }
}

static void ailayer_conv2d_forward_qat(Quantization Q, ailayer_t *self) {
    aitensor_t *x_in = &(self->input_layer->result);
    aitensor_t *x_out = &(self->result);
    ailayer_conv2d_t *layer = (ailayer_conv2d_t *) (self->layer_configuration);

    // Only the network input has quantization params; for the other inputs this is a no-op
    update_qat_params(Q, x_in);
    aimath_f32_default_conv2d_fwd_quantized(Q,
                                            x_in,
                                            layer->stride,
                                            layer->dilation,
                                            layer->padding,
                                            &layer->weights,
                                            &layer->bias,
                                            layer->channel_axis,
                                            x_out);
}

static void ailayer_conv2d_forward_Q31(ailayer_t *self) {
    ailayer_conv2d_forward_qat(Q31, self);
}

static void ailayer_conv2d_forward_Q7(ailayer_t *self) {
    ailayer_conv2d_forward_qat(Q7, self);
}

/*-------------------------------------------------------------*/

#endif //AIFESCUSTOM_QUANTIZZATION_H
