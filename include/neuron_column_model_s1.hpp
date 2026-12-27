#ifndef NEURON_COLUMN_MODEL_S1_HPP_INCLUDED
#define NEURON_COLUMN_MODEL_S1_HPP_INCLUDED

#include <serializable_object_node.hpp>
#include <serializable_object.hpp>
#include <thrust/device_vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

struct SynapseVector
{
    static constexpr int32_t SOURCE_EMPTY = INT32_MIN;

    thrust::host_vector<float>   Link;        ///< >0 source neuron + delay fraction, <0 input index, 0 empty
    thrust::host_vector<float>   Weight;      ///< Magnitude, sign comes from the source neuron type
    thrust::host_vector<float>   Eligibility; ///< Recent STDP activity waiting for reward, not stored
    thrust::host_vector<float>   Stability;   ///< 0..1 learned bond (consolidation in this life), stored
    thrust::host_vector<float>   Innate;      ///< 0..1 inherited bond, fixed for life, stored
    thrust::host_vector<int32_t> Source;      ///< Decoded Link: >=0 neuron, <0 -(input+1), SOURCE_EMPTY, not stored
    thrust::host_vector<uint8_t> Delay;       ///< Decoded Link: delay in steps, not stored
    uint32_t                     Size = 0U;
};

namespace NeuronModel
{
    /*****************************************************************************/
    /**
      * @brief Neuronal column interface
     **
    ******************************************************************************/
    namespace Column
    {
        /*****************************************************************************/
        /**
          * @brief Neuronal column model
         **
        ******************************************************************************/
        class Model : public codeframe::Object
        {
            public:
                Model(const std::string& name, ObjectNode* parent) :
                    Object(name, parent)
                {
                }
        };
    };
};

namespace NeuronModel
{
    namespace Column
    {
        // Helpers for the host copy of a network, the model itself is in snn-core (snn_kernels.hpp)
        class Model_SNN : public Model
        {
            public:
                Model_SNN(const std::string& name, ObjectNode* parent) :
                    Model(name, parent)
                {
                }

                // Every INHIBITORY_PERIOD-th column counted from the right edge is inhibitory (20%).
                // Same as every 5th index on the old 10 wide grid, and it does not change when a
                // grid grows by adding columns on the left (brain resize keeps the bottom right corner)
                static constexpr uint32_t INHIBITORY_PERIOD = 5U;

                static constexpr float    WEIGHT_MAX           = 1.0F;   ///< Single synapse limit
                static constexpr uint32_t SPIKE_HISTORY_BITS   = 64U;

                __device__ __host__ static bool IsInhibitory(const uint32_t neuron, const uint32_t width)
                {
                    return (width > 0U) && (((width - 1U - (neuron % width)) % INHIBITORY_PERIOD) == 0U);
                }

                // Synaptic delay in steps, coded in the fractional part of the link
                __device__ __host__ static uint32_t LinkDelay(const double link)
                {
                    double intpart;
                    return std::min(static_cast<uint32_t>(SPIKE_HISTORY_BITS * std::modf(link, &intpart)), SPIKE_HISTORY_BITS - 1U);
                }

                // Source of a link: neuron index, -(input index + 1), or SOURCE_EMPTY
                __device__ __host__ static int32_t LinkSource(const double link)
                {
                    if (link > 0.0)
                    {
                        return static_cast<int32_t>(link);
                    }
                    if (link < 0.0)
                    {
                        return -static_cast<int32_t>(std::fabs(link)) - 1;
                    }
                    return SynapseVector::SOURCE_EMPTY;
                }

                // Spike history bits [from, from + count) of a neuron, shift guarded for 64 bit
                __device__ __host__ static uint64_t HistoryBits(const uint64_t history, const uint32_t from, const uint32_t count)
                {
                    if (from >= SPIKE_HISTORY_BITS)
                    {
                        return 0U;
                    }
                    const uint64_t mask = (count >= SPIKE_HISTORY_BITS) ? ~static_cast<uint64_t>(0U) : ((static_cast<uint64_t>(1U) << count) - 1U);
                    return (history >> from) & mask;
                }
        };
    };
}

#endif // NEURON_COLUMN_MODEL_S1_HPP_INCLUDED
