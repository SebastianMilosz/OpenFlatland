#ifndef ARTIFICIAL_NEURON_ENGINE_HPP_INCLUDED
#define ARTIFICIAL_NEURON_ENGINE_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object_node.hpp>
#include <serializable_object.hpp>

#include "neuron_layer_container.hpp"
#include "drawable_spiking_neural_network.hpp"

class ArtificialNeuronEngine : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME( "ArtificialNeuronEngine" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 ArtificialNeuronEngine( const std::string& name, ObjectNode* parent );
        virtual ~ArtificialNeuronEngine() = default;

        codeframe::Property< thrust::host_vector<float> > Input;
        codeframe::Property< thrust::host_vector<float> > Output;

        // Step phases around NeuralPopulation::Step: senses into the network, network into muscles
        void Prepare();
        void Finish();
        void SetReward(const float reward) { m_NeuronCellPool.SetReward(reward); }

        // Ray length of the vision, the raw distance encoded as 1
        void SetVisionLength(const float length) { m_visionLength = length; }

        // Senses and muscles only, synapses in between are grown by the network
        bool HasWiring() const;
        void CreateDefaultWiring();

        // Adds a vector input layer linked to the property, when there is none yet
        void EnsureVectorInput(const std::string& link);

        // Same input and output layers in the same order as the parent (input synapses address inputs by position)
        void CopyWiringFrom(ArtificialNeuronEngine& parent);

        SpikingNeuralNetwork& GetNetwork() { return m_NeuronCellPool; }

        NeuronModel::Column::Model& GetPool() {return m_NeuronCellPool;}

    protected:
        NeuronLayerContainer m_InputsObjects;
        NeuronLayerContainer m_OutputsObjects;

        DrawableSpikingNeuralNetwork m_NeuronCellPool;

        virtual void CollectInputs();
        virtual void ProcesseOutputs();

        static std::string SegmentName(const std::string& link, const bool input);

        void InputRange(const std::string& link, float& rawMin, float& rawMax) const;

        // Named ports of the core population, one per sense and muscle layer
        void BuildPorts(const DrawableSpikingNeuralNetwork::Segments& inputs, uint32_t& outputCount);

    private:
        std::vector<SnnPortDesc>   m_ports;
        thrust::host_vector<float> m_vectInData;
        thrust::host_vector<float> m_vectOutData;
        float                      m_visionLength;
};

#endif // ARTIFICIAL_NEURON_ENGINE_HPP_INCLUDED
