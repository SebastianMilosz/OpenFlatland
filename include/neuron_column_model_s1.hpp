#ifndef NEURON_COLUMN_MODEL_S1_HPP_INCLUDED
#define NEURON_COLUMN_MODEL_S1_HPP_INCLUDED

#include <serializable_object_node.hpp>
#include <serializable_object.hpp>
#include <thrust/device_vector.h>

#include <algorithm>
#include <cmath>
#include <random>

struct SynapseVector
{
    thrust::host_vector<float> Link;        ///< >0 source neuron + delay fraction, <0 input index, 0 empty
    thrust::host_vector<float> Weight;      ///< Magnitude, sign comes from the source neuron type
    thrust::host_vector<float> Eligibility; ///< Recent STDP activity waiting for reward, not stored
    thrust::host_vector<float> Stability;   ///< 0..1 consolidation level, stored
    uint32_t                   Size = 0U;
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

                virtual void Calculate(const thrust::host_vector<float>& dataInput, thrust::host_vector<float>& dataOutput) = 0;
        };
    };
};

namespace NeuronModel
{
    namespace Column
    {
        class Model_SNN : public Model
        {
            public:
                Model_SNN(const std::string& name, ObjectNode* parent) :
                    Model(name, parent)
                {
                }

                void Calculate(const thrust::host_vector<float>& dataInput, thrust::host_vector<float>& dataOutput) override
                {

                }

                void CalculateInternal()
                {
                }

                void PopulateInternal()
                {
                }

                // Every INHIBITORY_PERIOD-th neuron is inhibitory (20%)
                static constexpr uint32_t INHIBITORY_PERIOD = 5U;

                static constexpr float    WEIGHT_MAX           = 1.0F;   ///< Single synapse limit
                static constexpr float    WEIGHT_TOTAL_MAX     = 20.0F;  ///< Synaptic scaling limit per neuron (2x threshold)
                static constexpr float    WEIGHT_NEW           = 0.05F;  ///< Weight of a new synapse
                static constexpr float    WEIGHT_REPLACE       = 0.02F;  ///< Below this an unstable synapse is replaced
                static constexpr float    STABILITY_PROTECTED  = 0.5F;   ///< Above this a synapse is never replaced
                static constexpr float    DEPRESSION_RATIO     = 1.05F;  ///< Depression slightly stronger than potentiation
                static constexpr float    ELIGIBILITY_DECAY    = 0.99F;  ///< About 100 steps of memory for the reward
                static constexpr float    CONSOLIDATION_RATE   = 0.05F;  ///< Stability gain per rewarded eligibility
                static constexpr float    INPUT_LINK_CHANCE    = 0.2F;   ///< Chance that a new synapse reads a sense
                static constexpr uint32_t PAIRING_WINDOW       = 8U;     ///< Steps a presynaptic spike may precede the post spike
                static constexpr uint64_t POST_RECENT_MASK     = 0x1EU;  ///< Post spike in previous 4 steps
                static constexpr uint32_t SPIKE_HISTORY_BITS   = 64U;

                __device__ __host__ static bool IsInhibitory(const uint32_t neuron)
                {
                    return (neuron % INHIBITORY_PERIOD) == (INHIBITORY_PERIOD - 1U);
                }

                // Synaptic delay in steps, coded in the fractional part of the link
                __device__ __host__ static uint32_t LinkDelay(const double link)
                {
                    double intpart;
                    return std::min(static_cast<uint32_t>(SPIKE_HISTORY_BITS * std::modf(link, &intpart)), SPIKE_HISTORY_BITS - 1U);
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

                /**
                  * Integration only: sums spikes arriving through synapses (with their
                  * delay) and sense inputs. Inhibitory sources subtract.
                  */
                struct neuron_calculate_functor
                {
                    constexpr static uint8_t TUPLE_POS_ID = 0U;
                    constexpr static uint8_t TUPLE_POS_INTEGRATE_LEVEL = 1U;

                    public:
                        neuron_calculate_functor(const thrust::host_vector<uint64_t>& outputConsumedVector,
                                                 const SynapseVector& synapseConsumedVector,
                                                 const thrust::host_vector<float>& inData) :
                            m_outputConsumedVector(outputConsumedVector),
                            m_synapseConsumedVector(synapseConsumedVector),
                            m_inData(inData),
                            m_inDataSize(m_inData.size())
                        {
                        }

                        template <typename Tuple>
                        __device__ __host__ void operator()(Tuple& value)
                        {
                            const uint32_t n = thrust::get<TUPLE_POS_ID>(value);
                            const uint32_t s = m_synapseConsumedVector.Size;

                            float level = thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value);

                            for (uint32_t i = 0U; i < s; i++)
                            {
                                const double link   = m_synapseConsumedVector.Link[n * s + i];
                                const float  weight = m_synapseConsumedVector.Weight[n * s + i];

                                // Link to internal pool space
                                if (link > 0.0)
                                {
                                    const uint32_t source = static_cast<uint32_t>(link);

                                    if (source < m_outputConsumedVector.size())
                                    {
                                        const bool arrived = HistoryBits(m_outputConsumedVector[source], LinkDelay(link), 1U) != 0U;

                                        if (arrived)
                                        {
                                            level += IsInhibitory(source) ? -weight : weight;
                                        }
                                    }
                                }
                                // Link to external inputs space
                                else if (link < 0.0)
                                {
                                    const uint32_t inPos = static_cast<uint32_t>(std::fabs(link));

                                    if (inPos < m_inDataSize)
                                    {
                                        level += m_inData[inPos] * weight;
                                    }
                                }
                                else
                                {
                                    break;
                                }
                            }

                            thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value) = level;
                        }

                    private:
                        const thrust::host_vector<uint64_t>& m_outputConsumedVector;
                        const SynapseVector&                 m_synapseConsumedVector;
                        const thrust::host_vector<float>&    m_inData;
                        const unsigned int                   m_inDataSize;
                };

                /**
                  * Spike generation: above threshold the neuron fires and enters
                  * a short refractory period, otherwise the membrane leaks.
                  * Spike history is shifted, bit 0 is the current step.
                  */
                struct neuron_output_calculate_functor
                {
                    public:
                        constexpr static uint8_t TUPLE_POS_INTEGRATE_LEVEL = 0U;
                        constexpr static uint8_t TUPLE_POS_INTEGRATE_THRESHOLD = 1U;
                        constexpr static uint8_t TUPLE_POS_INTEGRATE_INTERVAL = 2U;
                        constexpr static uint8_t TUPLE_POS_INTEGRATE_OUTPUT = 3U;

                        neuron_output_calculate_functor(const float refractorySteps, const float leak) :
                            m_refractorySteps(refractorySteps),
                            m_leak(leak)
                        {
                        }

                        template <typename Tuple>
                        __device__ __host__ void operator()(Tuple& value)
                        {
                            uint64_t outValue = thrust::get<TUPLE_POS_INTEGRATE_OUTPUT>(value) << 1U;

                            const float integrateLevel     = thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value);
                            const float integrateThreshold = thrust::get<TUPLE_POS_INTEGRATE_THRESHOLD>(value);

                            if (std::isfinite(integrateLevel) == false)
                            {
                                // Recover neurons poisoned by an invalid input in older states
                                thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value) = 0.0F;
                            }
                            else if (integrateLevel > integrateThreshold)
                            {
                                thrust::get<TUPLE_POS_INTEGRATE_INTERVAL>(value)++;
                                thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value) = -m_refractorySteps; // Hyperpolaryzation begin
                                outValue |= static_cast<uint64_t>(0x01U);
                            }
                            else if (integrateLevel > 0.0F)
                            {
                                // Leak toward rest
                                thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value) = integrateLevel * (1.0F - m_leak);
                            }
                            else if (integrateLevel < 0.0F)
                            {
                                // Hyperpolaryzation recovery, one step per step
                                thrust::get<TUPLE_POS_INTEGRATE_LEVEL>(value) = std::min(integrateLevel + 1.0F, 0.0F);
                            }

                            thrust::get<TUPLE_POS_INTEGRATE_OUTPUT>(value) = outValue;
                        }

                    private:
                        const float m_refractorySteps;
                        const float m_leak;
                };

                /**
                  * Output value is the firing rate of an output neuron over its
                  * spike history (64 steps), so the time structure of spikes is kept.
                  * Output neurons are taken from the end of the pool.
                  */
                template<class T>
                struct neuron_output_take_functor
                {
                    public:
                        static constexpr float SPIKE_HISTORY_LENGTH = 64.0F;

                        neuron_output_take_functor(const thrust::host_vector<uint64_t>& outputVector) :
                            m_countValue(0U),
                            m_outputVector(outputVector)
                        {
                        }

                        __device__ __host__ T operator()(T& value)
                        {
                            const uint32_t pos = m_countValue++;

                            if (pos >= m_outputVector.size())
                            {
                                return 0.0F;
                            }

                            const uint64_t spikes = m_outputVector[m_outputVector.size() - 1U - pos];
                            return __builtin_popcountll(spikes) / SPIKE_HISTORY_LENGTH;
                        }
                    private:
                        uint32_t m_countValue;
                        const thrust::host_vector<uint64_t>& m_outputVector;
                };

                /**
                  * Reward modulated STDP, after the spikes of the current step are known.
                  *  - causal: presynaptic spike arrived within PAIRING_WINDOW before the post spike -> potentiation
                  *  - anti causal: spike arrives right after the post spike -> depression
                  * STDP changes weights a little directly and is collected in the eligibility
                  * trace. Reward (energy gained) turns the trace into a weight change and
                  * consolidates the synapse. Stable synapses are less plastic.
                  * Synaptic scaling keeps the total weight of a neuron limited.
                  */
                struct neuron_plasticity_functor
                {
                    public:
                        neuron_plasticity_functor(const thrust::host_vector<uint64_t>& outputVector,
                                                        SynapseVector& synapseVector,
                                                  const thrust::host_vector<float>& inData,
                                                  const float stdpRate,
                                                  const float rewardRate,
                                                  const float reward) :
                            m_outputVector(outputVector),
                            m_synapseVector(synapseVector),
                            m_inData(inData),
                            m_inDataSize(inData.size()),
                            m_stdpRate(stdpRate),
                            m_rewardRate(rewardRate),
                            m_reward(reward)
                        {
                        }

                        __device__ __host__ void operator()(const uint32_t n)
                        {
                            const uint32_t s          = m_synapseVector.Size;
                            const uint64_t postHist   = m_outputVector[n];
                            const bool     postSpike  = (postHist & 0x01U) != 0U;
                            const bool     postRecent = (postHist & POST_RECENT_MASK) != 0U;

                            float weightTotal = 0.0F;

                            for (uint32_t i = 0U; i < s; i++)
                            {
                                const uint32_t idx  = n * s + i;
                                const double   link = m_synapseVector.Link[idx];
                                float          stdp = 0.0F;

                                if (link > 0.0)
                                {
                                    const uint32_t source = static_cast<uint32_t>(link);

                                    if (source >= m_outputVector.size())
                                    {
                                        continue;
                                    }

                                    // History was shifted after integration, arrival this step is bit delay + 1
                                    const uint64_t preHist    = m_outputVector[source];
                                    const uint32_t arrivalBit = LinkDelay(link) + 1U;
                                    const bool     arrivedNow = HistoryBits(preHist, arrivalBit, 1U) != 0U;
                                    const bool     preBefore  = HistoryBits(preHist, arrivalBit, PAIRING_WINDOW) != 0U;

                                    if (postSpike && preBefore)
                                    {
                                        stdp += m_stdpRate;
                                    }
                                    else if (arrivedNow && postRecent)
                                    {
                                        stdp -= m_stdpRate * DEPRESSION_RATIO;
                                    }
                                }
                                else if (link < 0.0)
                                {
                                    const uint32_t inPos = static_cast<uint32_t>(std::fabs(link));
                                    const float    input = (inPos < m_inDataSize) ? m_inData[inPos] : 0.0F;

                                    // Analog sense: on a post spike active inputs (> 0.5) are
                                    // strengthened and inactive ones weakened, balanced competition
                                    if (postSpike && std::isfinite(input))
                                    {
                                        stdp += m_stdpRate * (2.0F * input - 1.0F);
                                    }
                                }
                                else
                                {
                                    break;
                                }

                                float& eligibility = m_synapseVector.Eligibility[idx];
                                float& stability   = m_synapseVector.Stability[idx];
                                float& weight      = m_synapseVector.Weight[idx];

                                eligibility = eligibility * ELIGIBILITY_DECAY + stdp;

                                const float rewarded = m_rewardRate * m_reward * eligibility;
                                const float delta    = (stdp + rewarded) * (1.0F - stability);

                                weight = std::clamp(weight + delta, 0.0F, WEIGHT_MAX);

                                // Consolidation: rewarded potentiation makes the synapse stable
                                if (rewarded > 0.0F)
                                {
                                    stability = std::min(stability + CONSOLIDATION_RATE * rewarded / std::max(m_stdpRate, 0.0001F), 1.0F);
                                }

                                weightTotal += weight;
                            }

                            // Synaptic scaling, strengthening one synapse weakens the others
                            if (weightTotal > WEIGHT_TOTAL_MAX)
                            {
                                const float scale = WEIGHT_TOTAL_MAX / weightTotal;

                                for (uint32_t i = 0U; i < s; i++)
                                {
                                    if (m_synapseVector.Link[n * s + i] == 0.0F)
                                    {
                                        break;
                                    }
                                    m_synapseVector.Weight[n * s + i] *= scale;
                                }
                            }
                        }

                    private:
                        const thrust::host_vector<uint64_t>& m_outputVector;
                              SynapseVector&                 m_synapseVector;
                        const thrust::host_vector<float>&    m_inData;
                        const unsigned int                   m_inDataSize;
                        const float                          m_stdpRate;
                        const float                          m_rewardRate;
                        const float                          m_reward;
                };

                /**
                  * Grows new synapses: one per neuron per call, into an empty slot or
                  * replacing a weak and not consolidated one. Targets a near neuron with
                  * a random delay, or a sense input.
                  */
                struct neuron_populate_functor
                {
                    constexpr static uint8_t TUPLE_POS_ID = 0U;
                    constexpr static uint8_t TUPLE_POS_INTEGRATE_LEVEL = 1U;

                    public:
                        neuron_populate_functor(const thrust::host_vector<uint64_t>& outputConsumedVector,
                                                      SynapseVector& synapseConsumedVector,
                                                const thrust::host_vector<float>& inData,
                                                const codeframe::Point2D<unsigned int>& poolSize,
                                                std::mt19937& generator) :
                            m_outputConsumedVector(outputConsumedVector),
                            m_synapseConsumedVector(synapseConsumedVector),
                            m_inData(inData),
                            m_inDataSize(m_inData.size()),
                            m_poolSizeWidth(poolSize.X()),
                            m_poolSizeHeight(poolSize.Y()),
                            m_distributionReal_1(-2.0f, 2.0f),
                            m_distributionReal_2(0.0f, 1.0f),
                            m_distributionReal_3((-1.0f) * (float)m_inDataSize, 0.0f),
                            m_generator(generator) // seeded once per network, keeps its sequence between calls
                        {
                        }

                        template <typename Tuple>
                        __device__ __host__ void operator()(Tuple& value)
                        {
                            uint32_t n = thrust::get<TUPLE_POS_ID>(value);
                            uint32_t s = m_synapseConsumedVector.Size;

                            for (uint32_t i = 0U; i < s; i++)
                            {
                                const uint32_t idx = n * s + i;

                                const bool emptySlot = (m_synapseConsumedVector.Link[idx] == 0.0F);
                                const bool weakSlot  = (m_synapseConsumedVector.Weight[idx] < WEIGHT_REPLACE) &&
                                                       (m_synapseConsumedVector.Stability[idx] < STABILITY_PROTECTED);

                                if (emptySlot || weakSlot)
                                {
                                    const float nodeLinkRandomX = (float)OffsetToCoordinate(n).X() + (float)m_distributionReal_1(m_generator);
                                    const float nodeLinkRandomY = (float)OffsetToCoordinate(n).Y() + (float)m_distributionReal_1(m_generator);
                                    const bool  toInput         = (m_distributionReal_2(m_generator) < INPUT_LINK_CHANCE);

                                    float targetLink = CoordinateToOffset((int)nodeLinkRandomX, (int)nodeLinkRandomY) + m_distributionReal_2(m_generator);

                                    // 0 marks an empty slot, 0..1 is neuron 0 with a delay
                                    const bool outsidePool = (targetLink <= 0.0f) || (targetLink >= (float)(m_poolSizeWidth * m_poolSizeHeight));

                                    // Senses can be reached from any neuron, out of pool targets go to senses too
                                    if (toInput || outsidePool)
                                    {
                                        if (m_inDataSize == 0U)
                                        {
                                            break;
                                        }
                                        targetLink = std::min(m_distributionReal_3(m_generator), -0.001f);
                                    }

                                    m_synapseConsumedVector.Link[idx]        = targetLink;
                                    m_synapseConsumedVector.Weight[idx]      = WEIGHT_NEW;
                                    m_synapseConsumedVector.Eligibility[idx] = 0.0F;
                                    m_synapseConsumedVector.Stability[idx]   = 0.0F;
                                    break;
                                }
                            }
                        }

                        float CoordinateToOffset(const float x, const float y) const
                        {
                            return (float)m_poolSizeWidth * y + x;
                        }

                        int CoordinateToOffset(const int x, const int y) const
                        {
                            return m_poolSizeWidth * y + x;
                        }

                        codeframe::Point2D<unsigned int> OffsetToCoordinate(const uint32_t offset) const
                        {
                            codeframe::Point2D<unsigned int> retValue;
                            retValue.SetX(offset % m_poolSizeWidth);
                            retValue.SetY(std::floor(offset / m_poolSizeWidth));
                            return retValue;
                        }

                        codeframe::Point2D<int> OffsetToCoordinate(const int32_t offset) const
                        {
                            codeframe::Point2D<int> retValue;
                            retValue.SetX(offset % m_poolSizeWidth);
                            retValue.SetY(std::floor(offset / m_poolSizeWidth));
                            return retValue;
                        }

                    private:
                        const thrust::host_vector<uint64_t>&  m_outputConsumedVector;
                              SynapseVector&                  m_synapseConsumedVector;
                        const thrust::host_vector<float>&     m_inData;
                        const unsigned int                    m_inDataSize;
                        const unsigned int                    m_poolSizeWidth;
                        const unsigned int                    m_poolSizeHeight;
                        std::uniform_real_distribution<float> m_distributionReal_1;
                        std::uniform_real_distribution<float> m_distributionReal_2;
                        std::uniform_real_distribution<float> m_distributionReal_3;
                        std::mt19937&                         m_generator;
                };
        };
    };
}

#endif // NEURON_COLUMN_MODEL_S1_HPP_INCLUDED
