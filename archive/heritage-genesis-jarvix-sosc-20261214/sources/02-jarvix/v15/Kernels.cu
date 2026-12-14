// ============================================================================
// JARVIX v14.0 — KERNELS.CU
// Kernels CUDA pour SNN neuromorphique
// ============================================================================

#include "Common.cuh"
#include <math.h>

// ============================================================================
// KERNEL 1 : UPDATE NEURONS
// ============================================================================

__global__ void updateNeurons(
    Neuron* neurons,
    Synapse* synapses,
    int* spike_buffer,
    int* output_spikes,
    float* theta_oscillation,
    float* dopamine_level,
    int n_neurons,
    int n_synapses
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_neurons) return;

    // RNG state per neuron
    curandState rng;
    curand_init(clock64(), idx, 0, &rng);

    Neuron* n = &neurons[idx];

    // Skip si période réfractaire
    if (n->refractory_counter > 0) {
        n->refractory_counter--;
        output_spikes[idx] = 0;
        return;
    }

    // Bruit gaussien (background activity)
    float noise = randn(&rng) * 2.0f;  // 2 mV std

    // Modulation theta (phase coding)
    float theta_mod = sinf(n->theta_phase) * 5.0f;

    // Modulation dopamine (gain)
    float da_gain = 1.0f + n->dopamine * 0.5f;

    // Courant synaptique total
    float I_total = n->synaptic_current * da_gain + noise + theta_mod;

    // Mise à jour selon le type
    switch (n->type) {
        case TYPE_LIF_RS:
        case TYPE_LIF_FS: {
            // LIF : dV/dt = (-V + I) / tau
            float dV = (-n->membrane_potential + I_total) * DT / TAU_M;
            n->membrane_potential += dV;
            break;
        }

        default: {
            // Izhikevich : dv/dt = 0.04v² + 5v + 140 - u + I
            float a = c_a[n->type];
            float b = c_b[n->type];
            float c = c_c[n->type];
            float d = c_d[n->type];

            float v = n->membrane_potential;
            float u = n->adaptation;

            // Euler integration
            float dv = (0.04f * v * v + 5.0f * v + 140.0f - u + I_total) * DT;
            float du = (a * (b * v - u)) * DT;

            n->membrane_potential = v + dv;
            n->adaptation = u + du;
            break;
        }
    }

    // Détection de spike
    if (n->membrane_potential >= n->threshold) {
        // Spike!
        output_spikes[idx] = 1;

        // Reset
        if (n->type < 2) {
            // LIF reset
            n->membrane_potential = V_RESET;
        } else {
            // Izhikevich reset
            n->membrane_potential = c_c[n->type];
            n->adaptation += c_d[n->type];
        }

        // Période réfractaire
        n->refractory_counter = TAU_REF;

        // Burst counter (pour burst detection)
        n->burst_counter++;
    } else {
        output_spikes[idx] = 0;
        // Decay burst counter
        n->burst_counter = max(0, n->burst_counter - 1);
    }

    // Mise à jour phase theta
    n->theta_phase += 2.0f * M_PI * THETA_FREQ * DT;
    if (n->theta_phase > 2.0f * M_PI) {
        n->theta_phase -= 2.0f * M_PI;
    }

    // Homéostasie du seuil
    if (n->burst_counter > 5) {
        // Fatigue après burst
        n->threshold += 2.0f;
    } else {
        // Retour seuil normal
        n->threshold += (V_THRESH - n->threshold) * 0.001f;
    }
    n->threshold = fmaxf(V_THRESH - 10.0f, fminf(V_THRESH + 10.0f, n->threshold));

    // Reset courant synaptique
    n->synaptic_current = 0.0f;
}

// ============================================================================
// KERNEL 2 : APPLY SYNAPTIC CURRENT
// ============================================================================

__global__ void applySynapticCurrent(
    Neuron* neurons,
    Synapse* synapses,
    int* spike_buffer,
    int n_synapses
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_synapses) return;

    Synapse* s = &synapses[idx];

    // Si pre-neurone a spiké
    if (spike_buffer[s->pre_neuron]) {
        // Injecte courant dans post-neurone
        atomicAdd(&neurons[s->post_neuron].synaptic_current, s->weight);
    }
}

// ============================================================================
// KERNEL 3 : UPDATE STDP (FP16 OPTIMISÉ)
// ============================================================================

__global__ void updateSTDP(
    Synapse* synapses,
    int* spike_buffer,
    int* output_spikes,
    int n_synapses
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_synapses) return;

    Synapse* s = &synapses[idx];

    // Decay des traces STDP (FP16 pour vitesse)
    s->stdp_trace_pre *= expf(-DT / STDP_TAU_PLUS);
    s->stdp_trace_post *= expf(-DT / STDP_TAU_MINUS);

    // Update des traces
    if (spike_buffer[s->pre_neuron]) {
        s->stdp_trace_pre += 1.0f;
    }
    if (output_spikes[s->post_neuron]) {
        s->stdp_trace_post += 1.0f;
    }

    // STDP : LTP (pre avant post) et LTD (post avant pre)
    float dw = 0.0f;

    // LTP : post spike × pre_trace
    if (output_spikes[s->post_neuron] && s->stdp_trace_pre > 0.01f) {
        dw += STDP_A_PLUS * s->stdp_trace_pre;
    }

    // LTD : pre spike × post_trace
    if (spike_buffer[s->pre_neuron] && s->stdp_trace_post > 0.01f) {
        dw -= STDP_A_MINUS * s->stdp_trace_post;
    }

    // Applique changement de poids
    if (fabsf(dw) > 0.0001f) {
        s->weight += dw;
        // Clip [0, 1]
        s->weight = fmaxf(0.0f, fminf(1.0f, s->weight));
    }
}

// ============================================================================
// KERNEL 3B : UPDATE STDP FP16 (TENSOR CORES)
// ============================================================================

__global__ void updateSTDP_FP16(
    Synapse* synapses,
    half* trace_pre,
    half* trace_post,
    const int* spike_buffer_pre,
    const int* spike_buffer_post,
    int n_synapses
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_synapses) return;

    Synapse* s = &synapses[idx];

    // ✅ Mise à jour des traces (FP16 - Tensor Core natif)
    if (spike_buffer_pre[s->pre_neuron]) {
        trace_pre[s->pre_neuron] = __float2half(1.0f);
    } else {
        trace_pre[s->pre_neuron] = __hmul(trace_pre[s->pre_neuron], __float2half(0.95f));
    }

    if (spike_buffer_post[s->post_neuron]) {
        trace_post[s->post_neuron] = __float2half(1.0f);
    } else {
        trace_post[s->post_neuron] = __hmul(trace_post[s->post_neuron], __float2half(0.95f));
    }

    // ✅ STDP (LTP/LTD) - FP16
    half trace_pre_val = trace_pre[s->pre_neuron];
    half trace_post_val = trace_post[s->post_neuron];

    // LTP : post spike AND pre_trace > 0.5
    if (spike_buffer_post[s->post_neuron] && __hgt(trace_pre_val, __float2half(0.5f))) {
        s->weight = fminf(s->weight + __half2float(trace_pre_val) * 0.01f, 1.0f);
    }

    // LTD : pre spike AND post_trace > 0.5
    if (spike_buffer_pre[s->pre_neuron] && __hgt(trace_post_val, __float2half(0.5f))) {
        s->weight = fmaxf(s->weight - __half2float(trace_post_val) * 0.012f, 0.0f);
    }
}

// ============================================================================
// KERNEL 4 : UPDATE THETA OSCILLATION
// ============================================================================

__global__ void updateThetaOscillation(
    float* theta_oscillation,
    float* time_counter
) {
    float t = *time_counter;
    *theta_oscillation = sinf(2.0f * M_PI * THETA_FREQ * t);
    *time_counter += DT;
}

// ============================================================================
// KERNEL 5 : DOPAMINE MODULATION (global)
// ============================================================================

__global__ void updateDopamine(
    float* dopamine_level,
    float reward_prediction_error,
    float tau_da
) {
    // dDA/dt = -DA/tau + RPE
    *dopamine_level += (-(*dopamine_level) / tau_da + reward_prediction_error) * DT;

    // Clip [0, 3]
    *dopamine_level = fmaxf(0.0f, fminf(3.0f, *dopamine_level));
}

// ============================================================================
// KERNEL 6 : SPIKE DETECTION (burst, synchrony)
// ============================================================================

__global__ void detectBursts(
    Neuron* neurons,
    int* spike_buffer,
    int* burst_flags,
    int n_neurons,
    int burst_threshold
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_neurons) return;

    Neuron* n = &neurons[idx];

    // Détection de burst (>5 spikes en 10ms)
    if (n->burst_counter >= burst_threshold) {
        burst_flags[idx] = 1;
    } else {
        burst_flags[idx] = 0;
    }
}

// ============================================================================
// KERNEL 7 : SYNCHRONY DETECTION (global coherence)
// ============================================================================

__global__ void detectSynchrony(
    int* spike_buffer,
    float* synchrony_measure,
    int n_neurons,
    int window_size
) {
    // Shared memory pour comptage
    __shared__ int spike_count[THREADS];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    // Compte spikes dans le block
    int local_count = 0;
    if (idx < n_neurons) {
        local_count = spike_buffer[idx];
    }
    spike_count[tid] = local_count;
    __syncthreads();

    // Réduction
    if (tid == 0) {
        int block_sum = 0;
        for (int i = 0; i < blockDim.x; i++) {
            block_sum += spike_count[i];
        }

        // Atomic add to global
        atomicAdd(synchrony_measure, (float)block_sum / n_neurons);
    }
}

// ============================================================================
// KERNEL 8 : SLEEP REPLAY (BIT EXTRACT OPTIMISÉ)
// ============================================================================

__global__ void sleepReplay_Optimized(
    Neuron* neurons,
    const SleepBuffer* sleep,
    int replay_step,
    int n_neurons
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_neurons) return;

    // Calcul position bit
    int bit_pos = idx + replay_step * n_neurons;
    int word_idx = bit_pos >> 5;  // / 32
    int bit_idx = bit_pos & 31;   // % 32

    // ✅ Bit extract optimisé (1 cycle avec __popc)
    int word = sleep->spike_history[word_idx];
    bool spike = extractBit(word, bit_idx);

    // Injection spike (replay)
    if (spike) {
        neurons[idx].membrane_potential = V_THRESH * 1.1f;
    }
}

// ============================================================================
// KERNEL 9 : VISUAL CORTEX INT4 (LUT OPTIMISÉ)
// ============================================================================

struct VisualCortexSynapses {
    int* row_ptr;           // CSR row pointers
    int* col_idx;           // CSR column indices
    uint8_t* weights_int4;  // INT4 packed (2 poids/octet)
    float* scales;          // Scaling factors per block
    int block_size;
    int n_neurons;
};

__global__ void updateVisualCortex_INT4_LUT(
    Neuron* neurons,
    const VisualCortexSynapses* v1,
    const int* spike_buffer,
    int* output_spikes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= v1->n_neurons) return;

    float I_syn = 0.0f;

    // CSR sparse matrix-vector multiply avec INT4 LUT
    int row_start = v1->row_ptr[idx];
    int row_end = v1->row_ptr[idx + 1];

    for (int i = row_start; i < row_end; i++) {
        int pre = v1->col_idx[i];

        if (spike_buffer[pre]) {
            // Unpack INT4 avec LUT (1 cycle)
            int weight_idx = i >> 1;  // / 2
            uint8_t packed = v1->weights_int4[weight_idx];
            int8_t w = UNPACK_LUT[packed][i & 1];  // i % 2

            // Apply scale
            int block_id = i / v1->block_size;
            I_syn += (float)w * v1->scales[block_id];
        }
    }

    // Inject current
    neurons[idx].synaptic_current += I_syn;
}
