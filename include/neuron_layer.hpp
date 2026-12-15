#ifndef NEURON_LAYER_HPP_INCLUDED
#define NEURON_LAYER_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object_node.hpp>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>

#include <thrust/device_vector.h>
#include <thrust/random.h>
#include <thrust/generate.h>
#include <thrust/sort.h>

#include "entity_vision_node.hpp"

class NeuronLayer : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME( "NeuronLayer" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 NeuronLayer( const std::string& name, ObjectNode* parent, const std::string& link );
        virtual ~NeuronLayer() = default;

        virtual uint32_t size() const = 0;
        virtual void GiveData(thrust::host_vector<float>& vectData) = 0;
        virtual uint32_t TakeData(thrust::host_vector<float>& vectData, uint32_t vectPos) = 0;

        // Property path the layer data is linked to, also valid for layers loaded from a configuration
        virtual std::string GetLink() const = 0;

        // Fixed physical range of the raw values, the same raw value always gives the same input
        void SetRange(const float rawMin, const float rawMax);

    protected:
        static float Encode(const float value, const float rawMin, const float rawMax);

        float m_rawMin;
        float m_rawMax;
};

#endif // NEURON_LAYER_HPP_INCLUDED
