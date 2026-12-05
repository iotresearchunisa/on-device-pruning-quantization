#ifndef AIFESCUSTOM_PRUNING_H
#define AIFESCUSTOM_PRUNING_H

#include <math.h>
#include <string.h>

#include "log.h"
#include "aifes.h"
#include "memmanager.h"

#define PRUNING_HIST_BINS 256

static aitensor_t *prunable_weights(ailayer_t *layer) {
    if (strcmp(layer->layer_type->name, "Dense") == 0) {
        return &((ailayer_dense_f32_t *) layer)->weights;
    }
    if (strcmp(layer->layer_type->name, "Conv2D") == 0) {
        return &((ailayer_conv2d_f32_t *) layer)->weights;
    }
    return NULL;
}

/*
 * Histogram-based global magnitude pruning (fixed layout, fake pruning).
 * Bins are uniformly spaced over [0, |w_max|]; bin h = floor(|w| / |w_max| * (nB - 1)).
 * The threshold is the lower edge of the cutoff bin (Eq. 5), so the achieved
 * sparsity is at most the target (weights of the cutoff bin are kept).
 */
static void prune_global(aimodel_t *model, float prune_percentage) {
    LOG_INFO("Inizio Pruning");
    uint32_t hist[PRUNING_HIST_BINS] = {0};
    float max = 0;
    size_t total_weights = 0;

    // 1) |w_max|
    ailayer_t *layer = model->input_layer;
    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;
        const aitensor_t *weights = prunable_weights(layer);
        if (!weights || !weights->data) continue;

        const float *w = (const float *) weights->data;
        const size_t N = aimath_tensor_elements(weights);
        for (size_t y = 0; y < N; y++) {
            const float val = fabsf(w[y]);
            if (val > max) max = val;
        }
        total_weights += N;
    }

    if (max == 0 || total_weights == 0) {
        LOG_WARN("Pruning non eseguito: pesi tutti nulli o assenti.");
        return;
    }

    // 2) histogram
    layer = model->input_layer;
    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;
        const aitensor_t *weights = prunable_weights(layer);
        if (!weights || !weights->data) continue;

        const float *w = (const float *) weights->data;
        const size_t N = aimath_tensor_elements(weights);
        for (size_t y = 0; y < N; y++) {
            int bin = (int) (fabsf(w[y]) / max * (PRUNING_HIST_BINS - 1));
            if (bin > PRUNING_HIST_BINS - 1) bin = PRUNING_HIST_BINS - 1;
            hist[bin]++;
        }
    }

    // 3) cutoff bin: cumulative count from the lowest bin until it reaches the target (Eq. 4)
    const size_t target = (size_t) (prune_percentage * total_weights);

    size_t acc = 0;
    int bin_cutoff = 0;
    for (; bin_cutoff < PRUNING_HIST_BINS; bin_cutoff++) {
        acc += hist[bin_cutoff];
        if (acc >= target) break;
    }

    // Eq. 5: T = t_c / (nB - 1) * |w_max|
    const float threshold = max * (float) bin_cutoff / (PRUNING_HIST_BINS - 1);

    // 4) zero the weights below the threshold (dense layout unchanged, no mask)
    size_t zeros = 0;
    layer = model->input_layer;
    for (int i = 1; i < model->layer_count; i++) {
        layer = layer->output_layer;
        aitensor_t *weights = prunable_weights(layer);
        if (!weights || !weights->data) continue;

        float *w = (float *) weights->data;
        const size_t N = aimath_tensor_elements(weights);
        for (size_t y = 0; y < N; y++) {
            if (fabsf(w[y]) < threshold) {
                w[y] = 0.0f;
            }
            if (w[y] == 0.0f) zeros++;
        }
    }

    LOG_INFO("Pesi prunati target %zu/%zu (%.4f), sparsita' effettiva %zu/%zu (%.4f)",
             target, total_weights, (double) target / (double) total_weights,
             zeros, total_weights, (double) zeros / (double) total_weights);
    LOG_INFO("Fine Pruning");
}

#endif //AIFESCUSTOM_PRUNING_H
