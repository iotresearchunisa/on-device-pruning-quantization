#ifndef AIFESCUSTOM_INTERNAL_H
#define AIFESCUSTOM_INTERNAL_H

int argmax(aitensor_t *aitensor) {
    const float *data = aitensor->data;
    float max = data[0];
    int ixd = 0;

    for (int i = 1; i < aitensor->shape[1]; i++) {
        if (data[i] > max) {
            max = data[i];
            ixd = i;
        }
    }
    return ixd;
}

/*
 * Forward the first `n_samples` samples stored in conf->x / conf->y and
 * accumulate the loss sum, the number of correct predictions and the number
 * of evaluated samples.
 */
static bool aialgo_calc_loss_acc_model_f32(aiconfiguration_t *conf, aimodel_t *model, uint32_t n_samples,
                                           double *loss_sum, uint32_t *correct, uint32_t *evaluated) {
    float loss = 0.0f;
    const aitensor_t *input_tensor = conf->x;
    const aitensor_t *target_tensor = conf->y;
    const uint16_t batch_slice_size = model->input_layer->result.shape[0];

    if (batch_slice_size != 1) {
        LOG_ERROR("Valutazione supportata solo con input_shape[0] = 1");
        return false;
    }
    if (n_samples == 0 || n_samples > input_tensor->shape[0]) return false;

    aitensor_t input_batch;
    uint16_t input_batch_shape[input_tensor->dim];
    input_batch.dtype = input_tensor->dtype;
    input_batch.dim = input_tensor->dim;
    input_batch.shape = input_batch_shape;
    input_batch.tensor_params = input_tensor->tensor_params;
    aitensor_t target_batch;
    uint16_t target_batch_shape[target_tensor->dim];
    target_batch.dtype = target_tensor->dtype;
    target_batch.dim = target_tensor->dim;
    target_batch.shape = target_batch_shape;
    target_batch.tensor_params = target_tensor->tensor_params;

    uint32_t input_multiplier = 1;
    for (uint32_t i = input_tensor->dim - 1; i > 0; i--) {
        input_multiplier *= input_tensor->shape[i];
        input_batch_shape[i] = input_tensor->shape[i];
    }
    input_multiplier *= input_tensor->dtype->size;
    input_batch_shape[0] = batch_slice_size;
    uint32_t target_multiplier = 1;
    for (uint32_t i = target_tensor->dim - 1; i > 0; i--) {
        target_multiplier *= target_tensor->shape[i];
        target_batch_shape[i] = target_tensor->shape[i];
    }
    target_multiplier *= target_tensor->dtype->size;
    target_batch_shape[0] = batch_slice_size;

    aialgo_set_training_mode_model(model, FALSE);
    aialgo_set_batch_mode_model(model, FALSE);

    for (uint32_t i = 0; i < n_samples; i++) {
        input_batch.data = (uint8_t *) input_tensor->data + i * input_multiplier;
        target_batch.data = (uint8_t *) target_tensor->data + i * target_multiplier;

        aitensor_t *result_tensor = aialgo_forward_model(model, &input_batch);

        int pred_label, true_label;
        if (conf->loss == CROSSENTROPY) {
            pred_label = argmax(result_tensor);
            true_label = argmax(&target_batch);
        } else {
            pred_label = ((float *) result_tensor->data)[0] > 0.5 ? 1 : 0;
            true_label = ((float *) target_batch.data)[0] == 1.f ? 1 : 0;
        }

        if (pred_label == true_label) {
            (*correct)++;
        }

        model->loss->calc_loss(model->loss, &target_batch, &loss);
        *loss_sum += loss;
        (*evaluated)++;
    }

    return true;
}

static void run_inference(aiconfiguration_t *conf, aimodel_t *model, FILE *f_x, FILE *f_y, uint32_t sample_number) {
    const uint32_t input_per_sample = (conf->input_shape[2] == 0 && conf->input_shape[3] == 0)
                                          ? conf->input_shape[1]
                                          : conf->input_shape[1] * conf->input_shape[2] * conf->input_shape[3];
    const uint32_t output_per_sample = conf->layers[conf->num_layer - 1].params.dense.neurons;

    // Quantization params of weights/bias are recomputed once (weights do not change during the evaluation)
    refresh_qat_params(conf, model);

    double loss_sum = 0.0;
    uint32_t correct = 0, evaluated = 0;

    for (uint32_t done = 0; done < sample_number;) {
        const uint32_t n = sample_number - done < conf->batch_size ? sample_number - done : conf->batch_size;

        if (!csv_read(conf->x->data, n * input_per_sample, f_x)
            || !csv_read(conf->y->data, n * output_per_sample, f_y)) {
            SAFE_EXIT_FAILURE("Errore lettura batch da CSV");
        }

        if (!aialgo_calc_loss_acc_model_f32(conf, model, n, &loss_sum, &correct, &evaluated)) {
            SAFE_EXIT_FAILURE("Acc loss error");
        }
        done += n;
    }

    const float loss = evaluated ? (float) (loss_sum / evaluated) : 0.0f;
    const float acc = evaluated ? (float) correct / (float) evaluated : 0.0f;

    LOG_INFO("Inference Loss: %.5f\tAccuracy: %.5f", loss, acc);
    LOG_INFO("Inference samples: %u correct: %u", evaluated, correct);
    RESET_ALL_FILES(f_x, f_y);
}

#endif //AIFESCUSTOM_INTERNAL_H
