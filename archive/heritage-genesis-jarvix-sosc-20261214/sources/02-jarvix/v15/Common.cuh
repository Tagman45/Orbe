// ============================================================================
// JARVIX v14.0 — COMMON.CUH
// Definitions CUDA pour SNN neuromorphique
// ============================================================================

#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>

// ============================================================================
// CONFIGURATION
// ============================================================================

#define N_NEURONS     100000      // 100K neurones (mode NORMAL)
#define N_SYNAPSES    5000000     // 5M synapses (sparse 5%)
#define THREADS       256         // Threads par block
#define DT            0.001f      // Pas de temps (1ms)

// ============================================================================
// TYPES DE NEURONES (7 types corticaux)
// ============================================================================

enum NeuronType {
    TYPE_LIF_RS       = 0,   // Regular Spiking (LIF)
    TYPE_LIF_FS       = 1,   // Fast Spiking (LIF)
    TYPE_IZHI_RS      = 2,   // Regular Spiking (Izhikevich)
    TYPE_IZHI_FS      = 3,   // Fast Spiking (Izhikevich)
    TYPE_IZHI_CH      = 4,   // Chattering (Izhikevich)
    TYPE_IZHI_LTS     = 5,   // Low-Threshold Spiking
    TYPE_IZHI_IB      = 6    // Intrinsic Bursting
};

// ============================================================================
// STRUCTURES
// ============================================================================

struct Neuron {
    float membrane_potential;   // V (mV)
    float synaptic_current;     // I_syn (pA)
    int   refractory_counter;   // Période réfractaire (steps)
    int   type;                 // NeuronType
    int   burst_counter;        // Compteur de burst
    float dopamine;             // Niveau de dopamine
    float theta_phase;          // Phase oscillation θ
    float adaptation;           // Adaptation current (AdEx)
    float threshold;            // Seuil dynamique
};

struct Synapse {
    int   pre_neuron;           // Index neurone pré-synaptique
    int   post_neuron;          // Index neurone post-synaptique
    float weight;               // Poids synaptique
    float stdp_trace_pre;       // Trace STDP pré
    float stdp_trace_post;      // Trace STDP post
    float delay;                // Délai axonal (steps)
};

// ============================================================================
// CONSTANTES BIO-PHYSIQUES
// ============================================================================

// LIF
#define V_REST      -70.0f      // mV
#define V_THRESH    -50.0f      // mV
#define V_RESET     -65.0f      // mV
#define V_PEAK      30.0f       // mV (spike peak)
#define TAU_M       20.0f       // ms (membrane)
#define TAU_REF     3           // steps (refractory)

// Izhikevich parameters (par type)
__constant__ float c_a[7] = {0.02f, 0.1f, 0.02f, 0.1f, 0.02f, 0.02f, 0.02f};
__constant__ float c_b[7] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.25f, 0.2f};
__constant__ float c_c[7] = {-65.0f, -65.0f, -65.0f, -65.0f, -50.0f, -65.0f, -65.0f};
__constant__ float c_d[7] = {8.0f, 2.0f, 8.0f, 2.0f, 2.0f, 2.0f, 8.0f};

// STDP
#define STDP_TAU_PLUS   20.0f   // ms
#define STDP_TAU_MINUS  20.0f   // ms
#define STDP_A_PLUS     0.01f   // LTP amplitude
#define STDP_A_MINUS    0.012f  // LTD amplitude (>)

// Oscillations
#define THETA_FREQ      6.0f    // Hz (theta)
#define GAMMA_FREQ      40.0f   // Hz (gamma)

// ============================================================================
// INT4 LOOKUP TABLE (LUT) — OPTIMISATION UNPACKING
// ============================================================================

// LUT pré-calculée pour unpacking INT4 (2 poids par octet)
// Utilise constant memory pour accès rapide (1 cycle)
__constant__ int8_t UNPACK_LUT[256][2];

// Initialisation LUT (à appeler depuis CPU)
__host__ inline void initINT4LUT() {
    int8_t lut_host[256][2];
    for (int packed = 0; packed < 256; packed++) {
        lut_host[packed][0] = (int8_t)((packed & 0x0F) - 8);  // Signé: -8 à +7
        lut_host[packed][1] = (int8_t)((packed >> 4) - 8);
    }
    cudaMemcpyToSymbol(UNPACK_LUT, lut_host, sizeof(lut_host));
}

// ============================================================================
// SLEEP BUFFER — BIT EXTRACT OPTIMISÉ
// ============================================================================

// Structure pour stockage compact des spikes (1 bit par spike)
struct SleepBuffer {
    int* spike_history;     // Bit-packed: 32 spikes par int
    int n_steps;
    int n_neurons;
    int current_step;
};

// Bit extract optimisé (1 cycle avec __popc)
__device__ __forceinline__ bool extractBit(int word, int bit_pos) {
    return __popc(word & (1 << (bit_pos & 31))) > 0;
}

// Alternative: bit extract standard (2 cycles)
__device__ __forceinline__ bool extractBit_fast(int word, int bit_pos) {
    return (word >> (bit_pos & 31)) & 1;
}

// ============================================================================
// KERNELS (déclarations)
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
);

__global__ void updateSTDP(
    Synapse* synapses,
    int* spike_buffer,
    int* output_spikes,
    int n_synapses
);

__global__ void updateThetaOscillation(
    float* theta_oscillation,
    float* time_counter
);

__global__ void applySynapticCurrent(
    Neuron* neurons,
    Synapse* synapses,
    int* spike_buffer,
    int n_synapses
);

// ============================================================================
// UTILITAIRES CUDA
// ============================================================================

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUDA_KERNEL_CHECK() \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA kernel error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ============================================================================
// RNG (Random Number Generator pour bruit neural)
// ============================================================================

__device__ __forceinline__ float randn(curandState* state) {
    // Box-Muller transform
    float u1 = curand_uniform(state);
    float u2 = curand_uniform(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
}

__device__ __forceinline__ float randf(curandState* state) {
    return curand_uniform(state);
}
