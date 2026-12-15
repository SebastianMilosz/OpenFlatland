#ifndef NEURON_LAYER_VECTOR_HPP_INCLUDED
#define NEURON_LAYER_VECTOR_HPP_INCLUDED

#include <sigslot.h>

#include <thrust/device_vector.h>
#include <thrust/random.h>
#include <thrust/generate.h>
#include <thrust/sort.h>

#include "neuron_layer.hpp"

class NeuronLayerVector : public NeuronLayer
{
    CODEFRAME_META_CLASS_NAME( "NeuronLayerVector" );
    CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 NeuronLayerVector( const std::string& name, ObjectNode* parent, const std::string& link );
        virtual ~NeuronLayerVector() = default;

        codeframe::Property< thrust::host_vector<float> > Data;
        codeframe::Property<float> Max;
        codeframe::Property<float> Min;

        uint32_t size() const override;
        void GiveData(thrust::host_vector<float>& vectData) override;
        uint32_t TakeData(thrust::host_vector<float>& vectData, uint32_t vectPos) override;
        std::string GetLink() const override { return Data.ConstInfo().GetReferencePath(); }
};

#endif // NEURON_LAYER_VECTOR_HPP_INCLUDED
