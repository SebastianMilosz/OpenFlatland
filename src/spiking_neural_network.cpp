#include "spiking_neural_network.hpp"

#include <utilities/LoggerUtilities.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
SpikingNeuralNetwork::SpikingNeuralNetwork(const std::string& name, ObjectNode* parent) :
    Model_SNN(name, parent),
    CellPoolSize      (this, "CellPoolSize", Point2D<unsigned int>( 32U, 32U ), cPropertyInfo().Kind( KIND_2DPOINT, KIND_NUMBER ).Description("Neuron grid, set by BrainSize of the creature factory")),
    NeuronSynapseLimit(this, "NeuronSynapseLimit", 100U, cPropertyInfo().Kind( KIND_NUMBER ).Description("NeuronSynapseLimit")),
    NeuronOutputLimit (this, "NeuronOutputLimit", 10U, cPropertyInfo().Kind( KIND_NUMBER ).Description("NeuronOutputLimit")),
    SynapseLink       (this, "SynapseLink"       , thrust::host_vector<float>(), cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("SynapseLink"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_Synapse.Link; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_Synapse.Link, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_Synapse.Link; }
                      ),
    SynapseWeight     (this, "SynapseWeight"     , thrust::host_vector<float>()   , cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("SynapseWeight"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_Synapse.Weight; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_Synapse.Weight, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_Synapse.Weight; }
                      ),
    SynapseStability  (this, "SynapseStability"  , thrust::host_vector<float>()   , cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("SynapseStability"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_Synapse.Stability; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_Synapse.Stability, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_Synapse.Stability; }
                      ),
    SynapseInnate     (this, "SynapseInnate"     , thrust::host_vector<float>()   , cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("SynapseInnate"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_Synapse.Innate; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_Synapse.Innate, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_Synapse.Innate; }
                      ),
    IntegrateThreshold(this, "IntegrateThreshold", thrust::host_vector<float>()   , cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("IntegrateThreshold"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_IntegrateThreshold; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_IntegrateThreshold, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_IntegrateThreshold; }
                      ),
    IntegrateLevel    (this, "IntegrateLevel"    , thrust::host_vector<float>()   , cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).Description("IntegrateLevel"),
                        [this]() -> const thrust::host_vector<float>& { return this->m_IntegrateLevel; },
                        [this](thrust::host_vector<float> value) { this->OnHostCopyLoaded(this->m_IntegrateLevel, value); },
                        [this]() -> thrust::host_vector<float>& { return this->m_IntegrateLevel; }
                      ),
    StdpRate          (this, "StdpRate"       , 0.02F, cPropertyInfo().Kind( KIND_REAL ).Description("Weight change per causal spike pair") ),
    RewardRate        (this, "RewardRate"     , 0.5F , cPropertyInfo().Kind( KIND_REAL ).Description("How strongly reward turns eligibility into weight") ),
    RefractorySteps   (this, "RefractorySteps", 3.0F , cPropertyInfo().Kind( KIND_REAL ).Description("Steps a neuron rests after a spike") ),
    Leak              (this, "Leak"           , 0.05F, cPropertyInfo().Kind( KIND_REAL ).Description("Membrane leak per step, 0.05 = about 20 steps") ),
    TargetRate        (this, "TargetRate"        , 0.03F, cPropertyInfo().Kind( KIND_REAL ).Description("Firing rate each neuron aims for, 0.03 = 3% of steps") ),
    ThresholdAdaptRate(this, "ThresholdAdaptRate", 0.05F, cPropertyInfo().Kind( KIND_REAL ).Description("Threshold change per spike, 0 = fixed thresholds") ),
    InhibitoryGain    (this, "InhibitoryGain"    , 3.0F , cPropertyInfo().Kind( KIND_REAL ).Description("Strength of inhibitory synapses relative to excitatory") ),
    OutputTargetRate  (this, "OutputTargetRate"  , 0.06F, cPropertyInfo().Kind( KIND_REAL ).Description("Firing rate the motor (output) neurons aim for, MotorRateFull = full speed") ),
    OutputThresholdAdaptRate(this, "OutputThresholdAdaptRate", 0.2F, cPropertyInfo().Kind( KIND_REAL ).Description("Threshold change per spike of the motor neurons, how fast a silent motor wakes up") ),
    ForgetHalfLife    (this, "ForgetHalfLife"    , 300.0F, cPropertyInfo().Kind( KIND_REAL ).Description("Seconds until a learned bond nobody rewards is half forgotten, the innate bond is never forgotten") ),
    GrowthLengthScale (this, "GrowthLengthScale" , 2.0F , cPropertyInfo().Kind( KIND_REAL  ).Description("Growth gradient: a partner at this distance [cells] is half as likely as a near one, far ones rarely. 0 = every neighbour alike") ),
    GrowthActivityGate(this, "GrowthActivityGate", 0.0F , cPropertyInfo().Kind( KIND_REAL  ).Description("A neuron grows a new synapse only while it fires below this share of its target rate: a quiet neuron seeks input. 0 = always grows") ),
    GrowthActivityBias(this, "GrowthActivityBias", 0.5F , cPropertyInfo().Kind( KIND_REAL  ).Description("0..1, a partner silent for the last 64 steps is this much less likely: growth follows active cells") ),
    PruneWeight       (this, "PruneWeight"       , 0.03F, cPropertyInfo().Kind( KIND_REAL  ).Description("A synapse lighter than this without a bond is removed, its slot stays empty. 0 = no pruning") ),
    PruneChance       (this, "PruneChance"       , 0.1F , cPropertyInfo().Kind( KIND_REAL  ).Description("Chance per growth pass that one such synapse of a neuron is removed") ),
    UniqueSources     (this, "UniqueSources"     , true , cPropertyInfo().Kind( KIND_LOGIC ).Description("At most one synapse per source neuron or input") ),
    NoiseLevel        (this, "NoiseLevel"        , 0.5F , cPropertyInfo().Kind( KIND_REAL  ).Description("Spontaneous activity: a random current 0..this per neuron and step. A newborn brain fires and moves without any learned wiring") ),
    GrowthWeightBudget(this, "GrowthWeightBudget", 3.0F , cPropertyInfo().Kind( KIND_REAL  ).Description("A neuron grows only while the sum of its synapse weights is below this, above it the weakest synapse without a bond is pruned. 0 = no budget") ),
    BrainFile         (this, "BrainFile"         , std::string(""), cPropertyInfo().GUIMode( GUIMODE_DISABLED ).Kind( KIND_TEXT ).Description("Brain checkpoint in the brain folder, written when the configuration is saved"),
                        nullptr,
                        [this](std::string value) { this->OnBrainFileLoaded(value); }
                      ),
    m_params(SnnDefaultModelParams()),
    m_reward(0.0F),
    m_hostCopyCurrent(true),
    m_savingBrainFile(false)
{
    CellPoolSize.signalChanged.connect( this, &SpikingNeuralNetwork::OnCellPoolSize );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
SpikingNeuralNetwork::~SpikingNeuralNetwork()
{
    NeuralPopulation::Instance().Release(m_slot);
}

/*****************************************************************************/
/**
  * @brief A host copy from before the innate bond (one stability per synapse,
  *        configurations of older builds): its protection becomes innate and
  *        the learned bond starts at 0, as the core does with older brain files
 **
******************************************************************************/
void SpikingNeuralNetwork::SingleBondToInnate()
{
    if ((m_Synapse.Stability.empty() == false) && (m_Synapse.Innate.size() != m_Synapse.Stability.size()))
    {
        m_Synapse.Innate = m_Synapse.Stability;
        thrust::fill(m_Synapse.Stability.begin(), m_Synapse.Stability.end(), 0.0F);
    }
}

/*****************************************************************************/
/**
  * @brief Resizes the host copy, the network moves to a slot of the new shape
  *        on the next step.
  *
  * The old grid keeps its place at the bottom right corner of the new one:
  * output neurons (last ones) and neuron types (columns from the right edge)
  * stay the same, synapse sources are moved with their neurons. Growing adds
  * empty neurons on the left and top, shrinking cuts there.
 **
******************************************************************************/
void SpikingNeuralNetwork::Initialize(unsigned int w, unsigned int h)
{
    SingleBondToInnate();

    const uint32_t oldW = m_CurrentSize.X();
    const uint32_t oldH = m_CurrentSize.Y();
    const uint32_t oldS = m_Synapse.Size;
    const uint32_t oldN = oldW * oldH;
    const uint32_t newN = w * h;
    const uint32_t slim = std::min((uint32_t)NeuronSynapseLimit, static_cast<uint32_t>(MAX_SYNAPSE_CNT));

    m_CurrentSize = codeframe::Point2D<unsigned int>(w,h);

    if ((w == oldW) && (h == oldH) && (slim == oldS) && (m_IntegrateLevel.size() == newN))
    {
        return;
    }

    thrust::host_vector<float>    link     (static_cast<size_t>(newN) * slim, 0.0F);
    thrust::host_vector<float>    weight   (static_cast<size_t>(newN) * slim, 0.0F);
    thrust::host_vector<float>    stability(static_cast<size_t>(newN) * slim, 0.0F);
    thrust::host_vector<float>    innate   (static_cast<size_t>(newN) * slim, 0.0F);
    thrust::host_vector<float>    threshold(newN, 10.0F);
    thrust::host_vector<float>    level    (newN, 0.0F);
    thrust::host_vector<uint64_t> output   (newN, 0U);

    const bool    haveSynapses = (oldN > 0U) && (m_Synapse.Link.size() == static_cast<size_t>(oldN) * oldS) &&
                                 (m_Synapse.Weight.size() == m_Synapse.Link.size());
    const int32_t offsetX      = static_cast<int32_t>(w) - static_cast<int32_t>(oldW);
    const int32_t offsetY      = static_cast<int32_t>(h) - static_cast<int32_t>(oldH);
    uint32_t      kept         = 0U;
    uint32_t      dropped      = 0U;

    // Old neuron index to new index, -1 when it is cut away
    auto moved = [&](const uint32_t neuron) -> int32_t
    {
        const int32_t x = static_cast<int32_t>(neuron % oldW) + offsetX;
        const int32_t y = static_cast<int32_t>(neuron / oldW) + offsetY;

        if ((x < 0) || (y < 0) || (x >= static_cast<int32_t>(w)) || (y >= static_cast<int32_t>(h)))
        {
            return -1;
        }
        return y * static_cast<int32_t>(w) + x;
    };

    for (uint32_t from = 0U; from < oldN; from++)
    {
        const int32_t to = moved(from);

        if (to < 0)
        {
            continue;
        }

        if (from < m_IntegrateThreshold.size()) { threshold[to] = m_IntegrateThreshold[from]; }
        if (from < m_IntegrateLevel.size())     { level[to]     = m_IntegrateLevel[from]; }
        if (from < m_Output.size())             { output[to]    = m_Output[from]; }

        if (haveSynapses == false)
        {
            continue;
        }

        uint32_t count = 0U;

        for (uint32_t i = 0U; i < oldS; i++)
        {
            const size_t oldIdx = static_cast<size_t>(from) * oldS + i;
            float        value  = m_Synapse.Link[oldIdx];

            if (value == 0.0F)
            {
                break;
            }

            if (value > 0.0F)
            {
                const int32_t source = moved(static_cast<uint32_t>(LinkSource(value)));

                if ((static_cast<uint32_t>(LinkSource(value)) >= oldN) || (source < 0) || (count >= slim))
                {
                    dropped++;
                    continue;
                }
                value = EncodeLink(source, static_cast<uint8_t>(LinkDelay(value)));
            }
            else if (count >= slim)
            {
                dropped++;
                continue;
            }

            const size_t newIdx = static_cast<size_t>(to) * slim + count++;
            link[newIdx]      = value;
            weight[newIdx]    = m_Synapse.Weight[oldIdx];
            stability[newIdx] = (oldIdx < m_Synapse.Stability.size()) ? m_Synapse.Stability[oldIdx] : 0.0F;
            innate[newIdx]    = (oldIdx < m_Synapse.Innate.size())    ? m_Synapse.Innate[oldIdx]    : 0.0F;
            kept++;
        }
    }

    if (haveSynapses && (oldN != newN))
    {
        LOGGER( LOG_INFO << Identity().ObjectName() << ": brain resized " << oldW << "x" << oldH << " -> " << w << "x" << h
                         << ", " << kept << " synapses kept, " << dropped << " dropped" );
    }

    m_Synapse.Link       = link;
    m_Synapse.Weight     = weight;
    m_Synapse.Stability  = stability;
    m_Synapse.Innate     = innate;
    m_Synapse.Eligibility.assign(link.size(), 0.0F);
    m_IntegrateThreshold = threshold;
    m_IntegrateLevel     = level;
    m_Output             = output;

    NeuronSynapseLimit = m_Synapse.Size = slim;
}

/*****************************************************************************/
/**
  * @brief Brain size set for all creatures. A brain file waiting to be read is
  *        loaded in its own size first, resized on a later step
 **
******************************************************************************/
void SpikingNeuralNetwork::EnsureSize(const codeframe::Point2D<unsigned int>& size)
{
    if ((m_pendingBrainFile.empty() == false) || (size.X() == 0U) || (size.Y() == 0U) ||
        ((m_CurrentSize.X() == size.X()) && (m_CurrentSize.Y() == size.Y())))
    {
        return;
    }

    PullFromCore();
    CellPoolSize.GetValue() = size;
    Initialize(size.X(), size.Y());
    m_hostCopyCurrent = true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SpikingNeuralNetwork::OnCellPoolSize(codeframe::PropertyNode* prop)
{
    auto propSize = dynamic_cast< codeframe::Property< codeframe::Point2D<unsigned int> >* >(prop);
    if (propSize)
    {
        PullFromCore();
        Initialize(propSize->GetConstValue().X(), propSize->GetConstValue().Y());
        m_hostCopyCurrent = true;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float SpikingNeuralNetwork::EncodeLink(const int32_t source, const uint8_t delay)
{
    if (source == SNN_SOURCE_EMPTY)
    {
        return 0.0F;
    }
    if (source >= 0)
    {
        return static_cast<float>(source) + (static_cast<float>(delay) + 0.5F) / static_cast<float>(SPIKE_HISTORY_BITS);
    }
    return -(static_cast<float>(-(source + 1)) + 0.5F);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SpikingNeuralNetwork::PullFromCore()
{
    if ((m_slot.IsValid() == false) || m_hostCopyCurrent)
    {
        return;
    }

    NeuralPopulation&              population = NeuralPopulation::Instance();
    const NeuralPopulation::Shape& shape      = population.GetShape(m_slot);
    const size_t                   neurons    = static_cast<size_t>(shape.width) * shape.height;
    const size_t                   synapses   = neurons * shape.synapses;

    std::vector<int32_t> source(synapses);
    std::vector<uint8_t> delay(synapses);

    m_Synapse.Weight.resize(synapses);
    m_Synapse.Stability.resize(synapses);
    m_Synapse.Innate.resize(synapses);
    m_Synapse.Eligibility.resize(synapses);
    m_IntegrateThreshold.resize(neurons);
    m_IntegrateLevel.resize(neurons);
    m_Output.resize(neurons);

    (void)population.ReadState(m_slot, SNN_FIELD_SYN_SOURCE     , source.data()                              , synapses * sizeof(int32_t));
    (void)population.ReadState(m_slot, SNN_FIELD_SYN_DELAY      , delay.data()                               , synapses * sizeof(uint8_t));
    (void)population.ReadState(m_slot, SNN_FIELD_SYN_WEIGHT     , thrust::raw_pointer_cast(m_Synapse.Weight.data())     , synapses * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_SYN_STABILITY  , thrust::raw_pointer_cast(m_Synapse.Stability.data())  , synapses * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_SYN_INNATE     , thrust::raw_pointer_cast(m_Synapse.Innate.data())     , synapses * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_SYN_ELIGIBILITY, thrust::raw_pointer_cast(m_Synapse.Eligibility.data()), synapses * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_THRESHOLD      , thrust::raw_pointer_cast(m_IntegrateThreshold.data())  , neurons * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_LEVEL          , thrust::raw_pointer_cast(m_IntegrateLevel.data())      , neurons * sizeof(float));
    (void)population.ReadState(m_slot, SNN_FIELD_SPIKE_HISTORY  , thrust::raw_pointer_cast(m_Output.data())              , neurons * sizeof(uint64_t));

    m_Synapse.Link.resize(synapses);
    m_Synapse.Source.assign(source.begin(), source.end());
    m_Synapse.Delay.assign(delay.begin(), delay.end());

    for (size_t idx = 0U; idx < synapses; idx++)
    {
        m_Synapse.Link[idx] = EncodeLink(source[idx], delay[idx]);
    }

    m_Synapse.Size    = shape.synapses;
    m_hostCopyCurrent = true;
}

/*****************************************************************************/
/**
  * @brief Host copy into a new slot. Links the shape cannot hold any more
  *        (fewer inputs or neurons) are dropped, rows stay packed
 **
******************************************************************************/
void SpikingNeuralNetwork::PushToCore()
{
    SingleBondToInnate();

    NeuralPopulation&              population = NeuralPopulation::Instance();
    const NeuralPopulation::Shape& shape      = population.GetShape(m_slot);
    const uint32_t                 neurons    = shape.width * shape.height;
    const uint32_t                 perNeuron  = shape.synapses;
    const size_t                   synapses   = static_cast<size_t>(neurons) * perNeuron;

    if ((m_Synapse.Link.size() == synapses) && (m_Synapse.Weight.size() == synapses))
    {
        std::vector<int32_t> source(synapses, SNN_SOURCE_EMPTY);
        std::vector<uint8_t> delay(synapses, 0U);
        std::vector<float>   weight(synapses, 0.0F);
        std::vector<float>   stability(synapses, 0.0F);
        std::vector<float>   innate(synapses, 0.0F);
        uint32_t             dropped = 0U;

        for (uint32_t n = 0U; n < neurons; n++)
        {
            uint32_t kept = 0U;

            for (uint32_t i = 0U; i < perNeuron; i++)
            {
                const size_t from = static_cast<size_t>(n) * perNeuron + i;
                const float  link = m_Synapse.Link[from];

                if (link == 0.0F)
                {
                    break;
                }

                const int32_t src   = LinkSource(link);
                const bool    valid = std::isfinite(link) &&
                                      (((src >= 0) && (static_cast<uint32_t>(src) < neurons)) ||
                                       ((src < 0) && (static_cast<uint32_t>(-(src + 1)) < shape.inputs)));
                if (valid == false)
                {
                    dropped++;
                    continue;
                }

                const size_t to   = static_cast<size_t>(n) * perNeuron + kept++;
                const float  w    = m_Synapse.Weight[from];
                const float  s    = (from < m_Synapse.Stability.size()) ? m_Synapse.Stability[from] : 0.0F;
                const float  b    = (from < m_Synapse.Innate.size()) ? m_Synapse.Innate[from] : 0.0F;

                source[to]    = src;
                delay[to]     = (src >= 0) ? static_cast<uint8_t>(LinkDelay(link)) : 0U;
                weight[to]    = std::isfinite(w) ? std::clamp(w, 0.0F, WEIGHT_MAX) : 0.0F;
                stability[to] = std::isfinite(s) ? std::clamp(s, 0.0F, 1.0F) : 0.0F;
                innate[to]    = std::isfinite(b) ? std::clamp(b, 0.0F, 1.0F) : 0.0F;
            }
        }

        (void)population.WriteState(m_slot, SNN_FIELD_SYN_SOURCE   , source.data()   , synapses * sizeof(int32_t));
        (void)population.WriteState(m_slot, SNN_FIELD_SYN_DELAY    , delay.data()    , synapses * sizeof(uint8_t));
        (void)population.WriteState(m_slot, SNN_FIELD_SYN_WEIGHT   , weight.data()   , synapses * sizeof(float));
        (void)population.WriteState(m_slot, SNN_FIELD_SYN_STABILITY, stability.data(), synapses * sizeof(float));
        (void)population.WriteState(m_slot, SNN_FIELD_SYN_INNATE   , innate.data()   , synapses * sizeof(float));

        if (dropped > 0U)
        {
            LOGGER( LOG_INFO << Identity().ObjectName() << ": " << dropped << " synapses dropped, their source is outside the new shape" );
        }
    }

    if (m_IntegrateThreshold.size() == neurons)
    {
        std::vector<float> threshold(neurons);
        for (uint32_t n = 0U; n < neurons; n++)
        {
            threshold[n] = std::isfinite(m_IntegrateThreshold[n]) ? m_IntegrateThreshold[n] : 10.0F;
        }
        (void)population.WriteState(m_slot, SNN_FIELD_THRESHOLD, threshold.data(), neurons * sizeof(float));
    }

    if (m_IntegrateLevel.size() == neurons)
    {
        std::vector<float> level(neurons);
        for (uint32_t n = 0U; n < neurons; n++)
        {
            level[n] = std::isfinite(m_IntegrateLevel[n]) ? m_IntegrateLevel[n] : 0.0F;
        }
        (void)population.WriteState(m_slot, SNN_FIELD_LEVEL, level.data(), neurons * sizeof(float));
    }

    if (m_Output.size() == neurons)
    {
        (void)population.WriteState(m_slot, SNN_FIELD_SPIKE_HISTORY, thrust::raw_pointer_cast(m_Output.data()), neurons * sizeof(uint64_t));
    }
}

/*****************************************************************************/
/**
  * @brief Network moves to a slot of another shape (or gets its first one)
 **
******************************************************************************/
void SpikingNeuralNetwork::Rebind(const NeuralPopulation::Shape& shape, const std::vector<SnnPortDesc>& ports)
{
    NeuralPopulation& population = NeuralPopulation::Instance();

    PullFromCore();
    population.Release(m_slot);

    m_slot = population.Acquire(shape, ports);

    if (m_slot.IsValid())
    {
        // A reused slot keeps the parameters of its last owner, forces SyncParams
        m_params.structSize = 0U;

        if ((m_pendingBrainFile.empty() == true) || (LoadPendingBrain() == false))
        {
            PushToCore();
        }
    }
}

/*****************************************************************************/
/**
  * @brief Setter of the vector properties. Loading writes the property value,
  *        codeframe gives it to the setter: it becomes the host copy and
  *        replaces the core state on the next step
 **
******************************************************************************/
void SpikingNeuralNetwork::OnHostCopyLoaded(thrust::host_vector<float>& target, const thrust::host_vector<float>& value)
{
    // Empty: the brain is in a brain file
    if (value.empty())
    {
        return;
    }

    PullFromCore();
    target            = value;
    m_hostCopyCurrent = true;
    NeuralPopulation::Instance().Release(m_slot);
}

/*****************************************************************************/
/**
  * @brief Setter of BrainFile. The file is read when the network gets its slot,
  *        so it does not depend on the order the properties are loaded in
 **
******************************************************************************/
void SpikingNeuralNetwork::OnBrainFileLoaded(const std::string& fileName)
{
    if (m_savingBrainFile || fileName.empty())
    {
        return;
    }

    m_pendingBrainFile = fileName;
    NeuralPopulation::Instance().Release(m_slot);
}

/*****************************************************************************/
/**
  * @brief Brain file into the new slot. Same shape: exact state. Other shape
  *        (wiring changed): through the host copy, links outside are dropped
 **
******************************************************************************/
bool SpikingNeuralNetwork::LoadPendingBrain()
{
    NeuralPopulation& population = NeuralPopulation::Instance();
    const std::string path       = population.GetBrainDirectory() + "/" + m_pendingBrainFile;

    m_pendingBrainFile.clear();

    switch (population.ApplyBrainFile(m_slot, path))
    {
        case NeuralPopulation::ApplyResult::APPLIED:
        {
            m_hostCopyCurrent = false;
            return true;
        }
        case NeuralPopulation::ApplyResult::SHAPE_MISMATCH:
        {
            NeuralPopulation::HostBrain brain;
            if (population.LoadBrainToHost(path, brain) && (brain.neurons == population.GetShape(m_slot).width * population.GetShape(m_slot).height))
            {
                LOGGER( LOG_INFO << Identity().ObjectName() << ": brain file " << path << " has another shape, converted" );
                HostCopyFrom(brain);
                PushToCore();
                return true;
            }
            break;
        }
        default:
        {
            break;
        }
    }

    LOGGER( LOG_WARNING << Identity().ObjectName() << ": brain file " << path << " not used, brain from the configuration" );
    return false;
}

/*****************************************************************************/
/**
  * @brief Host copy from file arrays, links coded as in the configuration
 **
******************************************************************************/
void SpikingNeuralNetwork::HostCopyFrom(const NeuralPopulation::HostBrain& brain)
{
    const uint32_t perNeuron = m_Synapse.Size;
    const size_t   synapses  = static_cast<size_t>(brain.neurons) * perNeuron;

    m_Synapse.Link.assign(synapses, 0.0F);
    m_Synapse.Weight.assign(synapses, 0.0F);
    m_Synapse.Stability.assign(synapses, 0.0F);
    m_Synapse.Innate.assign(synapses, 0.0F);
    m_Synapse.Eligibility.assign(synapses, 0.0F);

    // Synapses per neuron may differ too, extra ones are cut
    const uint32_t copy = std::min(perNeuron, brain.synapses);

    for (uint32_t n = 0U; n < brain.neurons; n++)
    {
        for (uint32_t i = 0U; i < copy; i++)
        {
            const size_t from = static_cast<size_t>(n) * brain.synapses + i;
            const size_t to   = static_cast<size_t>(n) * perNeuron + i;

            m_Synapse.Link[to]      = EncodeLink(brain.source[from], brain.delay[from]);
            m_Synapse.Weight[to]    = brain.weight[from];
            m_Synapse.Stability[to] = brain.stability[from];
            m_Synapse.Innate[to]    = brain.innate[from];
        }
    }

    m_IntegrateThreshold.assign(brain.threshold.begin(), brain.threshold.end());
    m_IntegrateLevel.assign(brain.level.begin(), brain.level.end());
    m_Output.assign(brain.history.begin(), brain.history.end());
}

/*****************************************************************************/
/**
  * @brief Name is kept for the life of the creature, a child gets its own
 **
******************************************************************************/
bool SpikingNeuralNetwork::SaveBrainFile(std::string& fileName)
{
    NeuralPopulation& population = NeuralPopulation::Instance();

    if (m_slot.IsValid() == false)
    {
        fileName.clear();
        return false;
    }

    fileName = BrainFile.GetConstValue();

    if (fileName.empty())
    {
        static std::mt19937_64 generator(std::random_device{}());
        char name[40];
        std::snprintf(name, sizeof(name), "brain_%016llx.snnb", static_cast<unsigned long long>(generator()));
        fileName = name;
    }

    const NeuralPopulation::Provenance provenance =
    {
        { "kind"    , "sandbox checkpoint" },
        { "producer", "OpenFlatland" }
    };

    if (population.SaveBrainFile(m_slot, population.GetBrainDirectory() + "/" + fileName, true, provenance) == false)
    {
        // The configuration keeps the brain
        PullFromCore();
        fileName.clear();
        return false;
    }

    m_savingBrainFile = true;
    BrainFile         = fileName;
    m_savingBrainFile = false;

    // The vectors are not written to the configuration any more, the viewer refills them
    PullFromCore();
    m_Synapse.Link.clear();
    m_Synapse.Weight.clear();
    m_Synapse.Stability.clear();
    m_Synapse.Innate.clear();
    m_IntegrateThreshold.clear();
    m_IntegrateLevel.clear();
    m_hostCopyCurrent = false;
    return true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool SpikingNeuralNetwork::ExportBrain(const std::string& path, const NeuralPopulation::Provenance& provenance)
{
    if (m_slot.IsValid() == false)
    {
        return false;
    }
    return NeuralPopulation::Instance().SaveBrainFile(m_slot, path, false, provenance);
}

/*****************************************************************************/
/**
  * @brief Genome properties into the slot parameters when they changed
 **
******************************************************************************/
void SpikingNeuralNetwork::SyncParams()
{
    SnnModelParams params = SnnDefaultModelParams();
    params.stdpRate                 = (float)StdpRate;
    params.rewardRate               = (float)RewardRate;
    params.refractorySteps          = static_cast<uint32_t>(std::lround(std::max((float)RefractorySteps, 0.0F)));
    params.leak                     = (float)Leak;
    params.targetRate               = (float)TargetRate;
    params.thresholdAdaptRate       = (float)ThresholdAdaptRate;
    params.inhibitoryGain           = (float)InhibitoryGain;
    params.outputTargetRate         = (float)OutputTargetRate;
    params.outputThresholdAdaptRate = (float)OutputThresholdAdaptRate;

    // Forgetting per growth pass from the half-life: 0.5 = keep^(passes in the half-life)
    const float passes = std::max( (float)ForgetHalfLife, 1.0F ) * STEPS_PER_SECOND / (float)std::max( params.growthPeriod, 1U );
    params.stabilityDecay = 1.0F - std::pow( 0.5F, 1.0F / passes );

    // Sparse growth: gradient, activity, pruning, one synapse per source
    params.growthLengthScale  = std::max( (float)GrowthLengthScale, 0.0F );
    params.growthActivityGate = std::max( (float)GrowthActivityGate, 0.0F );
    params.growthActivityBias = std::clamp( (float)GrowthActivityBias, 0.0F, 1.0F );
    params.pruneWeight        = std::max( (float)PruneWeight, 0.0F );
    params.pruneChance        = std::clamp( (float)PruneChance, 0.0F, 1.0F );
    params.uniqueSources      = ((bool)UniqueSources == true) ? 1U : 0U;
    params.noiseLevel         = std::max( (float)NoiseLevel, 0.0F );
    params.growthWeightBudget = std::max( (float)GrowthWeightBudget, 0.0F );

    if (std::memcmp(&params, &m_params, sizeof(SnnModelParams)) != 0)
    {
        // Refused values are logged once, the slot keeps its last valid set
        (void)NeuralPopulation::Instance().SetParams(m_slot, params);
        m_params = params;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SpikingNeuralNetwork::Prepare(const thrust::host_vector<float>& dataInput, const uint32_t outputCount,
                                   const std::vector<SnnPortDesc>& ports)
{
    if ((m_CurrentSize.X() * m_CurrentSize.Y()) == 0U)
    {
        return;
    }

    NeuralPopulation& population = NeuralPopulation::Instance();

    NeuralPopulation::Shape shape;
    shape.width    = m_CurrentSize.X();
    shape.height   = m_CurrentSize.Y();
    shape.synapses = m_Synapse.Size;
    shape.inputs   = dataInput.size();
    shape.outputs  = outputCount;

    if ((m_slot.IsValid() == false) || ((population.GetShape(m_slot) == shape) == false))
    {
        Rebind(shape, ports);
    }

    if (m_slot.IsValid() == false)
    {
        return;
    }

    SyncParams();

    std::copy(dataInput.begin(), dataInput.end(), population.Inputs(m_slot));
    population.Reward(m_slot) = m_reward;
    population.MarkStepped(m_slot);

    m_hostCopyCurrent = false;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void SpikingNeuralNetwork::Finish(thrust::host_vector<float>& dataOutput)
{
    if (m_slot.IsValid() == false)
    {
        thrust::fill(dataOutput.begin(), dataOutput.end(), 0.0F);
        return;
    }

    NeuralPopulation& population = NeuralPopulation::Instance();
    const float*      outputs    = population.Outputs(m_slot);

    dataOutput.assign(outputs, outputs + population.GetShape(m_slot).outputs);
}

/*****************************************************************************/
/**
  * @brief Child brain: copy of the parent synapses, thresholds and parameters
  *        with mutations, done by the core in the parent population
 **
******************************************************************************/
void SpikingNeuralNetwork::CopyBrainFrom(SpikingNeuralNetwork& parent, const float weightNoise, const float clearChance,
                                         const float innateRetain, const float innateTransfer)
{
    // Same pool shape as the parent
    NeuronSynapseLimit       = (unsigned int)parent.NeuronSynapseLimit;
    CellPoolSize.GetValue()  = parent.CellPoolSize.GetConstValue();

    if ((m_CurrentSize.X() != parent.m_CurrentSize.X()) || (m_CurrentSize.Y() != parent.m_CurrentSize.Y()))
    {
        Initialize(parent.m_CurrentSize.X(), parent.m_CurrentSize.Y());
    }
    m_Synapse.Size = parent.m_Synapse.Size;

    NeuralPopulation& population = NeuralPopulation::Instance();

    if (parent.m_slot.IsValid())
    {
        population.Release(m_slot);
        m_slot = population.AcquireNear(parent.m_slot);

        if (m_slot.IsValid() && population.Inherit(m_slot, parent.m_slot, weightNoise, clearChance, innateRetain, innateTransfer))
        {
            m_params          = parent.m_params;
            m_hostCopyCurrent = false;
            return;
        }
        population.Release(m_slot);
    }

    // Parent never ran: its host copy, bonds as the core inherits them, the core takes it on the first step
    parent.SingleBondToInnate();
    m_Synapse.Link       = parent.m_Synapse.Link;
    m_Synapse.Weight     = parent.m_Synapse.Weight;
    m_Synapse.Stability.assign(parent.m_Synapse.Stability.size(), 0.0F);
    m_Synapse.Innate.assign(parent.m_Synapse.Stability.size(), 0.0F);
    for (size_t idx = 0U; (idx < parent.m_Synapse.Stability.size()) && (idx < parent.m_Synapse.Innate.size()); idx++)
    {
        m_Synapse.Innate[idx] = std::min(parent.m_Synapse.Innate[idx] * innateRetain + parent.m_Synapse.Stability[idx] * innateTransfer, 1.0F);
    }
    m_Synapse.Eligibility.assign(m_Synapse.Link.size(), 0.0f);
    m_IntegrateThreshold = parent.m_IntegrateThreshold;
    m_IntegrateLevel.assign(parent.m_IntegrateLevel.size(), 0.0f);
    m_Output.assign(parent.m_Output.size(), 0U);
    m_hostCopyCurrent    = true;
}
