// ============================================================================
// JARVIX v14.0 — MAIN.CU
// Simulation SNN neuromorphique CUDA
// ============================================================================

#include "Common.cuh"
#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_profiler_api.h>

// ============================================================================
// DÉCLARATIONS DES KERNELS
// ============================================================================

__global__ void updateNeurons(
    Neuron* neurons, Synapse* synapses, int* spike_buffer, int* output_spikes,
    float* theta_oscillation, float* dopamine_level, int n_neurons, int n_synapses
);

__global__ void applySynapticCurrent(
    Neuron* neurons, Synapse* synapses, int* spike_buffer, int n_synapses
);

__global__ void updateSTDP(
    Synapse* synapses, int* spike_buffer, int* output_spikes, int n_synapses
);

__global__ void updateThetaOscillation(float* theta_oscillation, float* time_counter);

__global__ void updateDopamine(float* dopamine_level, float rpe, float tau_da);

// ============================================================================
// FONCTION PRINCIPALE
// ============================================================================

int main() {
    std::cout << "============================================================" << std::endl;
    std::cout << "  JARVIX v14.0 — Simulation SNN CUDA" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::endl;

    // Info GPU
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "GPU: " << prop.name << std::endl;
    std::cout << "  CUDA Cores: " << prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor << std::endl;
    std::cout << "  Memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // ALLOCATION MÉMOIRE GPU
    // ========================================================================

    std::cout << "Allocation mémoire GPU..." << std::endl;

    Neuron* d_neurons;
    Synapse* d_synapses;
    int* d_spike_buffer;
    int* d_output_spikes;
    float* d_theta_oscillation;
    float* d_dopamine_level;
    float* d_time_counter;

    size_t neurons_size = N_NEURONS * sizeof(Neuron);
    size_t synapses_size = N_SYNAPSES * sizeof(Synapse);
    size_t spikes_size = N_NEURONS * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_neurons, neurons_size));
    CUDA_CHECK(cudaMalloc(&d_synapses, synapses_size));
    CUDA_CHECK(cudaMalloc(&d_spike_buffer, spikes_size));
    CUDA_CHECK(cudaMalloc(&d_output_spikes, spikes_size));
    CUDA_CHECK(cudaMalloc(&d_theta_oscillation, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dopamine_level, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_time_counter, sizeof(float)));

    std::cout << "  Neurones: " << neurons_size / (1024 * 1024) << " MB" << std::endl;
    std::cout << "  Synapses: " << synapses_size / (1024 * 1024) << " MB" << std::endl;
    std::cout << "  Buffers:  " << (spikes_size * 2) / (1024 * 1024) << " MB" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // INITIALISATION HÔTE
    // ========================================================================

    std::cout << "Initialisation des neurones et synapses..." << std::endl;

    std::vector<Neuron> h_neurons(N_NEURONS);
    std::vector<Synapse> h_synapses(N_SYNAPSES);

    // Configuration des neurones (100K)
    #pragma omp parallel for
    for (int i = 0; i < N_NEURONS; i++) {
        h_neurons[i] = {
            .membrane_potential = V_REST + (rand() % 10),  // Bruit initial
            .synaptic_current = 0.0f,
            .refractory_counter = 0,
            .type = (i % 7),  // Répartition équitable des 7 types
            .burst_counter = 0,
            .dopamine = 0.0f,
            .theta_phase = (float)(i % 100) / 100.0f * 2.0f * M_PI,  // Phases variées
            .adaptation = 0.0f,
            .threshold = V_THRESH
        };
    }

    // Configuration des synapses (5M, sparse)
    #pragma omp parallel for
    for (int i = 0; i < N_SYNAPSES; i++) {
        // Connexions locales (80%) + longues distances (20%)
        int pre = rand() % N_NEURONS;
        int post;
        if (rand() % 100 < 80) {
            // Local (±1000 neurones)
            int offset = (rand() % 2000) - 1000;
            post = (pre + offset + N_NEURONS) % N_NEURONS;
        } else {
            // Longue distance
            post = rand() % N_NEURONS;
        }

        h_synapses[i] = {
            .pre_neuron = pre,
            .post_neuron = post,
            .weight = (rand() % 100) / 100.0f,  // Poids [0,1]
            .stdp_trace_pre = 0.0f,
            .stdp_trace_post = 0.0f,
            .delay = 1.0f + (rand() % 10)  // Délai 1-10 steps
        };
    }

    std::cout << "  " << N_NEURONS / 1000 << "K neurones initialisés" << std::endl;
    std::cout << "  " << N_SYNAPSES / 1000000 << "M synapses initialisées" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // COPIE VERS GPU
    // ========================================================================

    std::cout << "Copie vers GPU..." << std::endl;
    auto copy_start = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMemcpy(d_neurons, h_neurons.data(), neurons_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_synapses, h_synapses.data(), synapses_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_spike_buffer, 0, spikes_size));
    CUDA_CHECK(cudaMemset(d_output_spikes, 0, spikes_size));
    CUDA_CHECK(cudaMemset(d_theta_oscillation, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_dopamine_level, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_time_counter, 0, sizeof(float)));

    auto copy_end = std::chrono::high_resolution_clock::now();
    auto copy_time = std::chrono::duration_cast<std::chrono::milliseconds>(copy_end - copy_start).count();
    std::cout << "  Temps de copie: " << copy_time << " ms" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // SIMULATION
    // ========================================================================

    std::cout << "Démarrage de la simulation..." << std::endl;
    std::cout << "  Steps: " << 1000 << " (1 seconde, 1ms/step)" << std::endl;
    std::cout << std::endl;

    int steps = 1000;
    int total_spikes = 0;
    int log_interval = 100;

    // Warmup (10 steps)
    std::cout << "Warmup (10 steps)..." << std::endl;
    for (int t = 0; t < 10; t++) {
        // Apply synaptic current
        applySynapticCurrent<<<(N_SYNAPSES + THREADS - 1) / THREADS, THREADS>>>(
            d_neurons, d_synapses, d_spike_buffer, N_SYNAPSES
        );
        CUDA_KERNEL_CHECK();

        // Update neurons
        updateNeurons<<<(N_NEURONS + THREADS - 1) / THREADS, THREADS>>>(
            d_neurons, d_synapses, d_spike_buffer, d_output_spikes,
            d_theta_oscillation, d_dopamine_level, N_NEURONS, N_SYNAPSES
        );
        CUDA_KERNEL_CHECK();

        // Update STDP
        updateSTDP<<<(N_SYNAPSES + THREADS - 1) / THREADS, THREADS>>>(
            d_synapses, d_spike_buffer, d_output_spikes, N_SYNAPSES
        );
        CUDA_KERNEL_CHECK();

        // Update theta
        updateThetaOscillation<<<1, 1>>>(d_theta_oscillation, d_time_counter);
        CUDA_KERNEL_CHECK();

        // Swap buffers
        CUDA_CHECK(cudaMemcpy(d_spike_buffer, d_output_spikes, spikes_size, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_output_spikes, 0, spikes_size));

        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::cout << std::endl;

    // Benchmark (990 steps)
    std::cout << "Benchmark (" << steps - 10 << " steps)..." << std::endl;
    auto sim_start = std::chrono::high_resolution_clock::now();

    for (int t = 10; t < steps; t++) {
        // Apply synaptic current
        applySynapticCurrent<<<(N_SYNAPSES + THREADS - 1) / THREADS, THREADS>>>(
            d_neurons, d_synapses, d_spike_buffer, N_SYNAPSES
        );

        // Update neurons
        updateNeurons<<<(N_NEURONS + THREADS - 1) / THREADS, THREADS>>>(
            d_neurons, d_synapses, d_spike_buffer, d_output_spikes,
            d_theta_oscillation, d_dopamine_level, N_NEURONS, N_SYNAPSES
        );

        // Update STDP
        updateSTDP<<<(N_SYNAPSES + THREADS - 1) / THREADS, THREADS>>>(
            d_synapses, d_spike_buffer, d_output_spikes, N_SYNAPSES
        );

        // Update theta
        updateThetaOscillation<<<1, 1>>>(d_theta_oscillation, d_time_counter);

        // Swap buffers
        CUDA_CHECK(cudaMemcpyAsync(d_spike_buffer, d_output_spikes, spikes_size, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemsetAsync(d_output_spikes, 0, spikes_size));

        // Log périodique
        if (t % log_interval == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto sim_end = std::chrono::high_resolution_clock::now();
    auto sim_time = std::chrono::duration_cast<std::chrono::milliseconds>(sim_end - sim_start).count();

    // ========================================================================
    // RÉSULTATS
    // ========================================================================

    std::cout << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "  RÉSULTATS" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::endl;

    float steps_per_sec = (steps - 10) * 1000.0f / sim_time;
    float ms_per_step = (float)sim_time / (steps - 10);

    std::cout << "  Steps totaux:    " << (steps - 10) << std::endl;
    std::cout << "  Temps total:     " << sim_time << " ms" << std::endl;
    std::cout << "  Steps/seconde:   " << (int)steps_per_sec << std::endl;
    std::cout << "  ms/step:         " << ms_per_step << std::endl;
    std::cout << std::endl;

    // Estimation spikes
    int estimated_spikes = (steps - 10) * N_NEURONS * 0.05;  // 5% firing rate
    std::cout << "  Spikes estimés:  " << estimated_spikes / 1000000 << "M" << std::endl;
    std::cout << "  Spikes/ms:       " << estimated_spikes / sim_time << std::endl;
    std::cout << std::endl;

    // Mémoire
    size_t total_mem = neurons_size + synapses_size + spikes_size * 2 + sizeof(float) * 3;
    std::cout << "  Mémoire GPU:     " << total_mem / (1024 * 1024) << " MB" << std::endl;
    std::cout << std::endl;

    // ========================================================================
    // LIBÉRATION
    // ========================================================================

    std::cout << "Nettoyage..." << std::endl;

    CUDA_CHECK(cudaFree(d_neurons));
    CUDA_CHECK(cudaFree(d_synapses));
    CUDA_CHECK(cudaFree(d_spike_buffer));
    CUDA_CHECK(cudaFree(d_output_spikes));
    CUDA_CHECK(cudaFree(d_theta_oscillation));
    CUDA_CHECK(cudaFree(d_dopamine_level));
    CUDA_CHECK(cudaFree(d_time_counter));

    std::cout << "============================================================" << std::endl;
    std::cout << "  Simulation terminée avec succès !" << std::endl;
    std::cout << "============================================================" << std::endl;

    return 0;
}
