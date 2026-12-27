#ifndef NEURON_CELL_POOL_HPP
#define NEURON_CELL_POOL_HPP

#include <sigslot.h>
#include <serializable_object_node.hpp>
#include <serializable_object.hpp>

#include <thrust/device_vector.h>

#include "neuron_column_model_s1.hpp"
#include "neural_population.hpp"

/*****************************************************************************/
/**
  * @brief Creature brain, computed by the SNN core
  *
  * The network lives in a slot of a NeuralPopulation. The vectors of this
  * class (synapses, thresholds, levels, spikes) are the host copy: filled
  * from the core when the configuration is saved or the viewer shows the
  * network, and given to the core when the network gets a new slot
  * (configuration loaded, pool size changed).
 **
******************************************************************************/
class SpikingNeuralNetwork : public NeuronModel::Column::Model_SNN
{
    CODEFRAME_META_CLASS_NAME( "SpikingNeuralNetwork" );
    CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        codeframe::Property< codeframe::Point2D<unsigned int> > CellPoolSize;
        codeframe::Property< unsigned int >                     NeuronSynapseLimit;
        codeframe::Property< unsigned int >                     NeuronOutputLimit;
        codeframe::Property< thrust::host_vector<float> >       SynapseLink;
        codeframe::Property< thrust::host_vector<float> >       SynapseWeight;
        codeframe::Property< thrust::host_vector<float> >       SynapseStability;
        codeframe::Property< thrust::host_vector<float> >       SynapseInnate;
        codeframe::Property< thrust::host_vector<float> >       IntegrateThreshold;
        codeframe::Property< thrust::host_vector<float> >       IntegrateLevel;
        codeframe::Property< float >                            StdpRate;
        codeframe::Property< float >                            RewardRate;
        codeframe::Property< float >                            RefractorySteps;
        codeframe::Property< float >                            Leak;
        codeframe::Property< float >                            TargetRate;
        codeframe::Property< float >                            ThresholdAdaptRate;
        codeframe::Property< float >                            InhibitoryGain;
        codeframe::Property< float >                            OutputTargetRate;
        codeframe::Property< float >                            OutputThresholdAdaptRate;
        codeframe::Property< float >                            ForgetHalfLife;   ///< Seconds until an unused learned bond is half gone
        codeframe::Property< float >                            GrowthLengthScale;  ///< Growth gradient: distance [cells] where a partner is half as likely, 0 = all alike
        codeframe::Property< float >                            GrowthActivityGate; ///< A neuron grows only below this share of its target rate, 0 = always
        codeframe::Property< float >                            GrowthActivityBias; ///< 0..1, a silent partner is this much less likely
        codeframe::Property< float >                            PruneWeight;        ///< Synapses lighter than this without a bond are removed, 0 = no pruning
        codeframe::Property< float >                            PruneChance;        ///< Chance per growth pass that one is removed
        codeframe::Property< bool >                             UniqueSources;      ///< At most one synapse per source
        codeframe::Property< float >                            NoiseLevel;         ///< Spontaneous activity: random current per neuron and step
        codeframe::Property< float >                            GrowthWeightBudget; ///< Growth stops at this sum of synapse weights, 0 = no budget
        codeframe::Property< std::string >                      BrainFile;   ///< .snnb in the brain folder, empty = brain in the vectors above

                 SpikingNeuralNetwork(const std::string& name, ObjectNode* parent);
        virtual ~SpikingNeuralNetwork();

        // Step phase 1: inputs and reward into the slot (a new slot when the shape changed)
        virtual void Prepare(const thrust::host_vector<float>& dataInput, const uint32_t outputCount,
                             const std::vector<SnnPortDesc>& ports);

        // Step phase 3, after NeuralPopulation::Step: firing rates of the output neurons
        virtual void Finish(thrust::host_vector<float>& dataOutput);

        // Reward of the current step, -1..1: energy gained (> 0), hazard pain (< 0), modulates learning
        void SetReward(const float reward) { m_reward = reward; }

        // Inheritance: synapses and adapted thresholds of the parent with mutations.
        // Child innate bond = parent innate * innateRetain + parent learned * innateTransfer, the
        // learned bond starts at 0. Weight noise is scaled by (1 - the stronger bond)
        void CopyBrainFrom(SpikingNeuralNetwork& parent, const float weightNoise, const float clearChance,
                           const float innateRetain, const float innateTransfer);

        // Host copy up to date with the core, before saving or drawing
        void PullFromCore();

        // Grid size set for all creatures, the learned network keeps the bottom right corner
        void EnsureSize(const codeframe::Point2D<unsigned int>& size);

        // Neuron grid side, 0 before the first size is set
        unsigned int GetSide() const { return m_CurrentSize.X(); }

        // Checkpoint with runtime state into the brain folder, the vectors above are emptied.
        // False when the network never ran, the vectors keep the brain then
        bool SaveBrainFile(std::string& fileName);

        // Clean brain (no runtime state) for use outside the sandbox
        bool ExportBrain(const std::string& path, const NeuralPopulation::Provenance& provenance);

    protected:
        SynapseVector m_Synapse;
        thrust::host_vector<uint64_t> m_Output;
        thrust::host_vector<float>    m_IntegrateLevel;
        thrust::host_vector<float>    m_IntegrateThreshold;
        codeframe::Point2D<unsigned int> m_CurrentSize = codeframe::Point2D<unsigned int>(0U,0U);

    private:
        void OnCellPoolSize(codeframe::PropertyNode* prop);

        void Initialize(unsigned int w, unsigned int h);
        void Rebind(const NeuralPopulation::Shape& shape, const std::vector<SnnPortDesc>& ports);
        void PushToCore();
        void SingleBondToInnate();
        void SyncParams();

        // A host copy vector was loaded from the configuration, the core takes it on the next step
        void OnHostCopyLoaded(thrust::host_vector<float>& target, const thrust::host_vector<float>& value);

        // Brain file named in the configuration, loaded when the network gets its slot
        void OnBrainFileLoaded(const std::string& fileName);
        bool LoadPendingBrain();
        void HostCopyFrom(const NeuralPopulation::HostBrain& brain);

        // Delay is coded in the fractional part of a link, the middle of the step keeps it exact
        static float EncodeLink(const int32_t source, const uint8_t delay);

        constexpr static uint8_t MAX_SYNAPSE_CNT = 100U;
        constexpr static float   STEPS_PER_SECOND = 60.0F;   ///< Simulation steps in one simulated second

        NeuralPopulation::Slot m_slot;
        SnnModelParams         m_params;
        float                  m_reward;
        bool                   m_hostCopyCurrent;   ///< Host copy holds the newest state
        std::string            m_pendingBrainFile;  ///< Loaded name, file not read yet
        bool                   m_savingBrainFile;   ///< BrainFile set by SaveBrainFile, not a load
};

#endif // NEURON_CELL_POOL_HPP
